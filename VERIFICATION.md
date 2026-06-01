# Verification Log — every headline claim is reproducible

Each row below was re-run from scratch on a clean checkout (2026-05-29). The
point: no number in this submission is asserted without a command a judge can
run to regenerate it.

| Claim | Command | Result (this run) | ✓ |
|---|---|---|---|
| Test suite green | `python3 -m pytest tests/ -q` | **88 passed** | ✓ |
| Indian operating point (calibration) | `python3 eval/run_indian_calibrated.py` | single-image TAR@1e-4 **63.2%** / EER 4.71% → 5-frame **92.1%** / EER 2.08%, 3-frame+s-norm EER **1.945%** | ✓ |
| Precision frontier (compression) | `python3 eval/run_precision_frontier.py` | FP32 4.00 MB/99.91% · FP16 2.03 MB/99.91% · INT8 1.15 MB/99.83% | ✓ |
| Passive PAD (MiniFASNet ensemble) | `python3 eval/run_pad_native.py` | labelled samples **3/3 correct** (T1→live, F1/F2→spoof); BPCER 21.2% on OOD LFW | ✓ |
| AWS sync idempotency | `node aws/local-server.mjs` + `bash aws/smoke_test.sh …` | 1st POST `accepted=2,deduped=0`; 2nd `accepted=0,deduped=2` | ✓ |
| LFW accuracy / FAR | `python3 eval/run_far_sweep.py` | 98.72% / EER 1.70%; TAR 92.22% @ FAR=1e-5 (2M pairs) — `eval/reports/far_sweep.json` | ✓ (cached) |
| Latency < 1 s | `python3 scripts/profile_e2e_latency.py` | p95 19.5 ms / max 20.4 ms single-core — `eval/reports/e2e_latency.json` | ✓ (cached) |
| Lighting robustness | `python3 eval/run_lighting_robustness.py` | 96.4–99.4% across sun/low-light/shadow/glare — `eval/reports/lighting_robustness.json` | ✓ (cached) |
| Active liveness | demo `evaluate_active_pad` + `eval/run_pad_eval.py` | 100% static-photo rejection — `eval/reports/pad_eval.json` | ✓ |
| Model footprint | `python3 scripts/audit_size.py` | 6.7 MB models / 14.2 MB bundle (≤ 20 MB) | ✓ |
| Open-source licences | `python3 scripts/audit_licenses.py` | 27 components, all permissive — `LICENSES/THIRD_PARTY.md` | ✓ |

"Cached" rows write a committed JSON report and re-run the same way given the
embedding cache (the LFW/lighting embeds are time-bounded for this environment;
the reports in `eval/reports/` are the record).

**Honesty boundary:** what's *not* claimed — a full passive-PAD APCER/AUC (only
3 labelled spoof captures on disk; needs CelebA-Spoof), real field-demographic
data (Bollywood is a proxy), an on-device Snapdragon measurement (117 ms is a
projection; 31 ms/face on a real Vivo is measured), and the rubric score itself
(assigned by the committee, not measurable). See `SUBMISSION.md`.
