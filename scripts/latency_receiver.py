#!/usr/bin/env python3
"""
Latency-harness receiver. Run on the laptop the test phone is paired
with. Listens on :5050, writes each batch to eval/reports/device_latency/
as a timestamped JSON, and prints the summary so the desk can see it
land in real time.

Usage:
    python3 scripts/latency_receiver.py
    # then in the RN app, point the harness at http://<laptop-ip>:5050/v1/latency
"""

from __future__ import annotations

import datetime
import json
import pathlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPORTS = pathlib.Path(__file__).resolve().parent.parent / "eval" / "reports" / "device_latency"
REPORTS.mkdir(parents=True, exist_ok=True)
PORT = 5050


class Handler(BaseHTTPRequestHandler):
    def _ok(self, body: dict) -> None:
        b = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):                       # noqa: N802
        if self.path not in ("/v1/latency", "/v1/face/audit"):
            self.send_response(404); self.end_headers(); return
        n = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(n) if n else b""
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            self.send_response(400); self.end_headers(); return

        ts = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%S")
        out = REPORTS / f"{ts}.json"
        out.write_text(json.dumps(payload, indent=2))

        if self.path == "/v1/latency":
            s = payload.get("summary", {})
            dev = payload.get("device", {})
            print(
                f"[{ts}] {dev.get('model') or '?'} "
                f"n={s.get('n', '?')} "
                f"mean={s.get('mean', '?'):.1f} ms · "
                f"median={s.get('median', '?')} ms · "
                f"p95={s.get('p95', '?')} ms · "
                f"failed={s.get('failed', 0)}",
                flush=True,
            )
        else:
            # /v1/face/audit — the actual production sync endpoint;
            # echo idempotent-OK back so the SyncEngine purges.
            n_events = len((payload.get("events") or []))
            print(f"[{ts}] /v1/face/audit n={n_events}", flush=True)
        self._ok({"ok": True, "received": ts})

    def log_message(self, fmt, *args):
        return  # silence the per-request stderr noise


def main() -> None:
    addr = ("0.0.0.0", PORT)
    srv = ThreadingHTTPServer(addr, Handler)
    print(f"latency_receiver listening on http://0.0.0.0:{PORT}/v1/latency "
          f"and /v1/face/audit  →  saving to {REPORTS}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")


if __name__ == "__main__":
    main()
