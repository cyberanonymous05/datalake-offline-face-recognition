// Minimal canonical CBOR encoder/decoder.
//
// Subset of RFC 8949 sufficient for the bundle wire format:
//   - unsigned int, negative int (only used in i64 fields)
//   - byte string, text string
//   - array, map (canonical: keys sorted by encoded byte order)
//   - bool, simple float (float32, used for the per-bundle scale)
//
// We deliberately do NOT depend on tinycbor proper because the
// production SDK is mobile and we want a hermetic build. ~250 LOC.

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace dlf::cbor {

class Value {
 public:
  enum class Kind { kUInt, kNInt, kBytes, kText, kArray, kMap, kBool, kFloat };

  Value() : kind_(Kind::kUInt), u_(0) {}
  static Value U(uint64_t v) { Value x; x.kind_=Kind::kUInt; x.u_=v; return x; }
  static Value I(int64_t v) {
    Value x;
    if (v < 0) { x.kind_=Kind::kNInt; x.u_ = static_cast<uint64_t>(-(v+1)); }
    else       { x.kind_=Kind::kUInt; x.u_ = static_cast<uint64_t>(v); }
    return x;
  }
  static Value B(std::vector<uint8_t> v) { Value x; x.kind_=Kind::kBytes; x.bytes_=std::move(v); return x; }
  static Value T(std::string v) { Value x; x.kind_=Kind::kText; x.text_=std::move(v); return x; }
  static Value Bool(bool v) { Value x; x.kind_=Kind::kBool; x.b_=v; return x; }
  static Value F(float v) { Value x; x.kind_=Kind::kFloat; x.f_=v; return x; }
  static Value A(std::vector<Value> v) { Value x; x.kind_=Kind::kArray; x.arr_=std::move(v); return x; }
  static Value M(std::vector<std::pair<Value,Value>> kv) {
    Value x; x.kind_=Kind::kMap; x.map_=std::move(kv); return x;
  }

  Kind kind() const { return kind_; }
  uint64_t as_u() const { return u_; }
  int64_t as_i() const {
    return kind_==Kind::kNInt ? -(static_cast<int64_t>(u_)+1) : static_cast<int64_t>(u_);
  }
  const std::vector<uint8_t>& as_bytes() const { return bytes_; }
  const std::string& as_text() const { return text_; }
  bool as_bool() const { return b_; }
  float as_float() const { return f_; }
  const std::vector<Value>& as_array() const { return arr_; }
  const std::vector<std::pair<Value,Value>>& as_map() const { return map_; }

  // Map lookup by text key (used by the bundle layer).
  const Value* lookup(const std::string& key) const;

 private:
  Kind kind_;
  uint64_t u_ = 0;
  std::vector<uint8_t> bytes_;
  std::string text_;
  bool b_ = false;
  float f_ = 0.0f;
  std::vector<Value> arr_;
  std::vector<std::pair<Value,Value>> map_;
};

// Canonical-encode a Value. For maps, this sorts keys by the byte order
// of their canonical encoding (RFC 8949 §4.2.3 deterministic encoding).
std::vector<uint8_t> Encode(const Value& v);

// Decode a single Value from a buffer. Throws std::runtime_error on
// malformed input.
Value Decode(const std::vector<uint8_t>& buf);
Value Decode(const uint8_t* data, size_t len);

}  // namespace dlf::cbor
