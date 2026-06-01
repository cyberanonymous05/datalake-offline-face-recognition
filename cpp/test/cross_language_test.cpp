// Cross-language interop test: load a bundle/keys produced by the Python
// reference and verify them with the C++ implementation. This is the test
// that proves the wire format is byte-compatible.
//
// Inputs (paths set via env vars, or default to /tmp/dlf_xtest):
//   $XTEST_DIR/bundle.bin
//   $XTEST_DIR/server.pub      (32 bytes raw Ed25519 pubkey)
//   $XTEST_DIR/device.priv     (32 bytes raw X25519 priv)
//   $XTEST_DIR/device.id       (32 bytes raw device id)
//   $XTEST_DIR/now.txt         (decimal seconds; optional, defaults to 0)

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "datalake_face/bundle.h"

using namespace datalake_face;
using namespace datalake_face::bundle;

static std::vector<uint8_t> ReadFile(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot read %s\n", p.c_str()); std::exit(2); }
  std::ostringstream s; s << f.rdbuf();
  const std::string& str = s.str();
  return std::vector<uint8_t>(str.begin(), str.end());
}

int main() {
  const char* dir_env = std::getenv("XTEST_DIR");
  std::string dir = dir_env ? dir_env : "/tmp/dlf_xtest";

  auto raw = ReadFile(dir + "/bundle.bin");
  auto pub = ReadFile(dir + "/server.pub");
  auto priv = ReadFile(dir + "/device.priv");
  auto did = ReadFile(dir + "/device.id");
  std::ifstream nf(dir + "/now.txt");
  int64_t now = 0;
  if (nf) { nf >> now; }

  if (pub.size() != kEd25519PubBytes || priv.size() != kX25519PrivBytes ||
      did.size() != kDeviceIdBytes) {
    std::fprintf(stderr, "key/id size mismatch\n");
    return 2;
  }

  VerifyParams vp{};
  std::copy(pub.begin(), pub.end(), vp.server_pubkey.begin());
  std::copy(priv.begin(), priv.end(), vp.device_privkey.begin());
  std::copy(did.begin(), did.end(), vp.device_id.begin());
  vp.now = now;

  try {
    auto out = VerifyAndOpen(raw, vp);
    std::printf("verified: site=%s subjects=%zu\n",
                out.header.site_id.c_str(), out.subjects.size());
    for (size_t i = 0; i < std::min<size_t>(3, out.subjects.size()); ++i) {
      std::printf("  [%zu] sid=%s emb[0]=%.4f emb[1]=%.4f\n",
                  i, out.subjects[i].subject_id.c_str(),
                  out.subjects[i].embedding[0],
                  out.subjects[i].embedding[1]);
    }
    return 0;
  } catch (const FaceError& e) {
    std::fprintf(stderr, "FaceError: %s\n", e.what());
    return 3;
  }
}
