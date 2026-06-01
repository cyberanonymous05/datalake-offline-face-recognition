#include "tinycbor_minimal.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace dlf::cbor {

namespace {

void EmitHead(std::vector<uint8_t>& out, uint8_t major, uint64_t v) {
  major <<= 5;
  if (v < 24) {
    out.push_back(major | static_cast<uint8_t>(v));
  } else if (v <= 0xff) {
    out.push_back(major | 24);
    out.push_back(static_cast<uint8_t>(v));
  } else if (v <= 0xffff) {
    out.push_back(major | 25);
    out.push_back(static_cast<uint8_t>(v >> 8));
    out.push_back(static_cast<uint8_t>(v));
  } else if (v <= 0xffffffffu) {
    out.push_back(major | 26);
    for (int i = 3; i >= 0; --i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
  } else {
    out.push_back(major | 27);
    for (int i = 7; i >= 0; --i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
  }
}

void EmitOne(std::vector<uint8_t>& out, const Value& v);

void EmitMap(std::vector<uint8_t>& out,
             const std::vector<std::pair<Value, Value>>& kv) {
  // Canonical: sort by encoded-key byte order.
  std::vector<std::pair<std::vector<uint8_t>, const Value*>> enc;
  enc.reserve(kv.size());
  for (const auto& [k, val] : kv) {
    std::vector<uint8_t> kb;
    EmitOne(kb, k);
    enc.emplace_back(std::move(kb), &val);
  }
  std::sort(enc.begin(), enc.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  EmitHead(out, 5, enc.size());
  for (const auto& [kb, val] : enc) {
    out.insert(out.end(), kb.begin(), kb.end());
    EmitOne(out, *val);
  }
}

void EmitOne(std::vector<uint8_t>& out, const Value& v) {
  switch (v.kind()) {
    case Value::Kind::kUInt:  EmitHead(out, 0, v.as_u()); break;
    case Value::Kind::kNInt:  EmitHead(out, 1, v.as_u()); break;
    case Value::Kind::kBytes:
      EmitHead(out, 2, v.as_bytes().size());
      out.insert(out.end(), v.as_bytes().begin(), v.as_bytes().end());
      break;
    case Value::Kind::kText:
      EmitHead(out, 3, v.as_text().size());
      out.insert(out.end(), v.as_text().begin(), v.as_text().end());
      break;
    case Value::Kind::kArray:
      EmitHead(out, 4, v.as_array().size());
      for (const auto& e : v.as_array()) EmitOne(out, e);
      break;
    case Value::Kind::kMap:
      EmitMap(out, v.as_map());
      break;
    case Value::Kind::kBool:
      out.push_back(v.as_bool() ? 0xf5 : 0xf4);
      break;
    case Value::Kind::kFloat: {
      // major 7, value 26 = float32
      out.push_back(0xfa);
      float f = v.as_float();
      uint32_t bits;
      std::memcpy(&bits, &f, sizeof(bits));
      for (int i = 3; i >= 0; --i) out.push_back(static_cast<uint8_t>(bits >> (8 * i)));
      break;
    }
  }
}

struct Reader {
  const uint8_t* p;
  const uint8_t* end;
  uint8_t Get() { if (p >= end) throw std::runtime_error("cbor: eof"); return *p++; }
  uint64_t GetN(int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; ++i) v = (v << 8) | Get();
    return v;
  }
};

uint64_t ReadHead(Reader& r, uint8_t& major) {
  uint8_t h = r.Get();
  major = h >> 5;
  uint8_t info = h & 0x1f;
  if (info < 24) return info;
  if (info == 24) return r.GetN(1);
  if (info == 25) return r.GetN(2);
  if (info == 26) return r.GetN(4);
  if (info == 27) return r.GetN(8);
  throw std::runtime_error("cbor: indefinite-length unsupported");
}

Value DecodeOne(Reader& r) {
  uint8_t major;
  // Peek for simple/float types (major 7).
  if (r.p < r.end && (*r.p >> 5) == 7) {
    uint8_t h = r.Get();
    uint8_t info = h & 0x1f;
    if (info == 20) return Value::Bool(false);
    if (info == 21) return Value::Bool(true);
    if (info == 26) {
      uint32_t bits = static_cast<uint32_t>(r.GetN(4));
      float f;
      std::memcpy(&f, &bits, sizeof(f));
      return Value::F(f);
    }
    if (info == 27) {
      // float64 → cast down
      uint64_t bits = r.GetN(8);
      double d;
      std::memcpy(&d, &bits, sizeof(d));
      return Value::F(static_cast<float>(d));
    }
    throw std::runtime_error("cbor: unsupported simple value");
  }
  uint64_t v = ReadHead(r, major);
  switch (major) {
    case 0: return Value::U(v);
    case 1: return Value::I(-static_cast<int64_t>(v) - 1);
    case 2: {
      if (r.p + v > r.end) throw std::runtime_error("cbor: bytes oob");
      std::vector<uint8_t> b(r.p, r.p + v);
      r.p += v;
      return Value::B(std::move(b));
    }
    case 3: {
      if (r.p + v > r.end) throw std::runtime_error("cbor: text oob");
      std::string s(reinterpret_cast<const char*>(r.p), v);
      r.p += v;
      return Value::T(std::move(s));
    }
    case 4: {
      std::vector<Value> arr;
      arr.reserve(v);
      for (uint64_t i = 0; i < v; ++i) arr.push_back(DecodeOne(r));
      return Value::A(std::move(arr));
    }
    case 5: {
      std::vector<std::pair<Value, Value>> kv;
      kv.reserve(v);
      for (uint64_t i = 0; i < v; ++i) {
        Value k = DecodeOne(r);
        Value vl = DecodeOne(r);
        kv.emplace_back(std::move(k), std::move(vl));
      }
      return Value::M(std::move(kv));
    }
  }
  throw std::runtime_error("cbor: unsupported major");
}

}  // namespace

std::vector<uint8_t> Encode(const Value& v) {
  std::vector<uint8_t> out;
  EmitOne(out, v);
  return out;
}

Value Decode(const std::vector<uint8_t>& buf) {
  return Decode(buf.data(), buf.size());
}

Value Decode(const uint8_t* data, size_t len) {
  Reader r{data, data + len};
  Value v = DecodeOne(r);
  if (r.p != r.end) throw std::runtime_error("cbor: trailing bytes");
  return v;
}

const Value* Value::lookup(const std::string& key) const {
  if (kind_ != Kind::kMap) return nullptr;
  for (const auto& [k, v] : map_) {
    if (k.kind() == Kind::kText && k.as_text() == key) return &v;
  }
  return nullptr;
}

}  // namespace dlf::cbor
