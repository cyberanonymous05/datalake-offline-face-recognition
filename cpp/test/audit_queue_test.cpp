// Unit tests for the C++ AuditQueue. Mirrors tests/test_audit_sync.py.
//
// Each test creates a fresh temp directory and a fresh 32-byte db_key
// so tests don't bleed state.

#include "datalake_face/audit.h"

#include <sodium.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unistd.h>
#include <iostream>
#include <string>
#include <vector>

using namespace datalake_face::audit;
namespace fs = std::filesystem;

struct TempHome {
  fs::path path;
  TempHome() {
    char tmpl[] = "/tmp/dlf_audit_XXXXXX";
    path = mkdtemp(tmpl);
  }
  ~TempHome() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

std::vector<uint8_t> RandomKey() {
  std::vector<uint8_t> k(32);
  randombytes_buf(k.data(), 32);
  return k;
}

AuditEvent MakeEvent(const std::string& kind = "identify",
                     int64_t ts = 1748227200123LL,
                     const std::string& sid = "SITE-A") {
  AuditEvent e;
  e.event_id = NewEventId();
  e.kind = kind;
  e.timestamp_ms = ts;
  e.context_json = "{\"siteId\":\"" + sid + "\"}";
  e.outcome_json = "{\"match\":true,\"score_q\":0.55}";
  return e;
}

void test_enqueue_and_size() {
  TempHome home;
  auto q = AuditQueue::Open(home.path.string(), RandomKey());
  assert(q.Size() == 0);
  q.Enqueue(MakeEvent());
  q.Enqueue(MakeEvent());
  assert(q.Size() == 2);
  std::cout << "  enqueue_and_size OK\n";
}

void test_drain_returns_oldest_first() {
  TempHome home;
  auto q = AuditQueue::Open(home.path.string(), RandomKey());
  AuditEvent e1 = MakeEvent("verify", 1000);
  AuditEvent e2 = MakeEvent("verify", 2000);
  q.Enqueue(e2);
  q.Enqueue(e1);
  auto batch = q.Drain(10);
  assert(batch.size() == 2);
  assert(batch[0].event_id == e1.event_id);
  assert(batch[1].event_id == e2.event_id);
  std::cout << "  drain_returns_oldest_first OK\n";
}

void test_drain_does_not_remove() {
  TempHome home;
  auto q = AuditQueue::Open(home.path.string(), RandomKey());
  q.Enqueue(MakeEvent());
  q.Drain(10);
  assert(q.Size() == 1);
  std::cout << "  drain_does_not_remove OK\n";
}

void test_purge_removes_only_given_ids() {
  TempHome home;
  auto q = AuditQueue::Open(home.path.string(), RandomKey());
  auto e1 = MakeEvent(), e2 = MakeEvent();
  q.Enqueue(e1); q.Enqueue(e2);
  int removed = q.Purge({e1.event_id});
  assert(removed == 1);
  assert(q.Size() == 1);
  int again = q.Purge({e1.event_id});
  assert(again == 0);  // idempotent
  std::cout << "  purge_removes_only_given_ids OK\n";
}

void test_enqueue_is_idempotent_on_event_id() {
  TempHome home;
  auto q = AuditQueue::Open(home.path.string(), RandomKey());
  auto e = MakeEvent();
  q.Enqueue(e); q.Enqueue(e); q.Enqueue(e);
  assert(q.Size() == 1);
  std::cout << "  enqueue_is_idempotent_on_event_id OK\n";
}

void test_encryption_round_trip() {
  TempHome home;
  auto q = AuditQueue::Open(home.path.string(), RandomKey());
  auto e = MakeEvent("identify", 123456789LL, "SITE-B");
  q.Enqueue(e);
  auto batch = q.Drain(1);
  assert(batch.size() == 1);
  assert(batch[0].event_id == e.event_id);
  assert(batch[0].kind == "identify");
  assert(batch[0].timestamp_ms == 123456789LL);
  assert(batch[0].context_json.find("SITE-B") != std::string::npos);
  std::cout << "  encryption_round_trip OK\n";
}

void test_quantize_score_grid() {
  // Every output lands on the 0.05 grid.
  double inputs[] = {0.0, 0.123, 0.456, 0.523, 0.789, 0.999, 1.0};
  for (double x : inputs) {
    double q = QuantizeScore(x);
    double snapped = q / 0.05;
    assert(std::abs(snapped - std::round(snapped)) < 1e-6);
  }
  std::cout << "  quantize_score_grid OK\n";
}

int main() {
  if (sodium_init() < 0) {
    std::cerr << "sodium_init failed\n";
    return 1;
  }
  std::cout << "audit_queue_test:\n";
  test_enqueue_and_size();
  test_drain_returns_oldest_first();
  test_drain_does_not_remove();
  test_purge_removes_only_given_ids();
  test_enqueue_is_idempotent_on_event_id();
  test_encryption_round_trip();
  test_quantize_score_grid();
  std::cout << "all 7 tests passed\n";
  return 0;
}
