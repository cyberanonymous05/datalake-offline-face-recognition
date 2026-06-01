#!/usr/bin/env python3
"""
Indian-demographic operating-point eval: measured before/after with
score normalization (symmetric s-norm) + multi-frame fusion.

Same Bollywood-celebrity dataset and the same pairing protocol as
``run_indian_eval.py`` (the baseline), but with two standard, no-retrain
calibration techniques layered on so a single global cosine threshold
behaves better on this demographic:

  * s-norm  -- adaptive score normalization against a held-out impostor
               cohort (per-template mean/std of cosine vs the cohort).
  * fusion  -- multi-frame enrolment: K probe images pooled into one
               L2-normalized template (the SDK's real enrolment mode).

Each variant reports TAR at FAR=1e-3/1e-4/1e-5 (each flagged `resolvable`
when >=10 distinct impostors sit above the threshold), eer, n_genuine,
n_impostor, and n_impostor_distinct. The fusion protocol enumerates ALL
distinct cross-id (template, probe) impostor pairs (~5e5 for ~80 templates),
so its 1e-5 is honestly flagged unresolvable rather than inflated by sampling
duplicates; single_image/snorm draw from ~1e6 distinct pairs and resolve 1e-5.

Variants:

  1. single_image    raw cosine, baseline pairing. Sanity: TAR@1e-5 ~= 0.0887,
                     which validates this script's pairing matches the baseline.
  2. snorm           same pairs, each raw cosine s-normalized vs a NON-LEAKING
                     held-out cohort (a fixed subset of identities reserved as
                     the cohort pool and excluded from the test pairs).
  3. fusion_k3 / k5  per-identity K-frame fused gallery template vs single
                     probes (template-vs-probe cosine), cohort ids excluded.
  4. fusion_k3_snorm fusion (K=3) AND s-norm on the template-vs-probe scores.
                     This is the headline operating point: "3-frame + s-norm"
                     is the SDK's real enrolment mode.

Honesty note: the cohort is held out with no leakage and the pairing is
not tuned per variant; whatever the numbers say is what gets reported.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from datalake_face.calibration import cohort_stats, fuse_template, snorm  # noqa: E402

CACHE = HERE / "datasets" / "bollywood_raw" / ".embeddings_cache.npz"
REPORT = HERE / "reports" / "indian_eval.json"

# Baseline pairing knobs (must match run_indian_eval.py exactly).
MAX_GENUINE_PER_ID = 200
N_IMPOSTOR_TARGET = 1_000_000
SEED = 11

# Cohort + fusion knobs.
N_COHORT_IDS = 20               # identities reserved as the held-out impostor cohort
FUSION_MAX_GENUINE_PER_ID = 200  # cap on template-vs-probe genuine pairs per id
FUSION_N_IMPOSTOR_TARGET = 1_000_000

LIMITATIONS = (
    "Bollywood celebrity images, research-only; not field personnel in "
    "harsh-sun/low-light -- that data gap remains."
)


# --------------------------------------------------------------------------- #
# Shared helpers (copied from run_far_sweep.py / run_indian_eval.py to keep
# the per-script, no-shared-module style of the eval/ dir).
# --------------------------------------------------------------------------- #

def cos(E, a, b):
    """Cosine for paired indices a,b. Rows of E are L2-normalized, so dot==cos."""
    return np.sum(E[a] * E[b], axis=1)


def cos2(A, ai, B, bi):
    """Cosine between A[ai] and B[bi] (both row-sets L2-normalized)."""
    return np.sum(A[ai] * B[bi], axis=1)


# FARs reported for every variant. 1e-5 is included but flagged unresolvable
# whenever the (distinct) impostor pool cannot place >=10 scores above the
# threshold (see _scores_summary / resolvable).
REPORT_FARS = (1e-3, 1e-4, 1e-5)


def tar_at_far(gen, imp_sorted_desc, far):
    """TAR at a target FAR via the impostor-descending-sort threshold.

    Returns (tar, thr, below_resolution). `below_resolution` is True only when
    the pool is too small for even one impostor above threshold (k<1); the
    >=10-impostor *resolvability* gate is applied separately in
    _scores_summary so the value is still returned when it can be computed."""
    n = len(imp_sorted_desc)
    k = int(round(far * n))
    if k < 1:
        return None, None, True
    thr = float(imp_sorted_desc[k - 1])
    tar = float(np.mean(gen >= thr))
    return tar, thr, False


def eer(gen, imp):
    """Equal error rate by scanning thresholds for FAR==FRR."""
    grid = np.linspace(min(gen.min(), imp.min()), max(gen.max(), imp.max()), 2000)
    best = None
    for t in grid:
        far_t = float(np.mean(imp >= t))
        frr_t = float(np.mean(gen < t))
        dd = abs(far_t - frr_t)
        if best is None or dd < best[0]:
            best = (dd, 0.5 * (far_t + frr_t))
    return best[1]


def _far_key(far):
    """Stable JSON key for a FAR, e.g. 1e-5 -> '1e-5'."""
    return f"{far:.0e}".replace("e-0", "e-")


def _scores_summary(gen, imp, n_impostor_distinct=None, fars=REPORT_FARS):
    """TAR at several FARs + EER + (honest) counts for a (genuine, impostor)
    score split.

    `n_impostor_distinct` is the number of DISTINCT impostor pairs behind
    `imp`. For the fusion protocol `imp` already contains only distinct pairs
    (so it equals len(imp)); for single_image/snorm it is the count of unique
    sampled index pairs and exposes the (~small) duplication rate. It drives
    `far_floor` and the per-FAR `resolvable` flag, where a FAR is considered
    resolvable only if >=10 distinct impostors sit above the threshold
    (round(far * n_distinct) >= 10) -- otherwise the TAR is a few-sample
    artifact and is flagged, even though the value is still reported."""
    if n_impostor_distinct is None:
        n_impostor_distinct = int(len(imp))
    n_impostor_distinct = int(n_impostor_distinct)
    imp_desc = np.sort(imp)[::-1]

    tar = {}
    for far in fars:
        val, thr, _below = tar_at_far(gen, imp_desc, far)
        resolvable = bool(round(far * n_impostor_distinct) >= 10)
        tar[_far_key(far)] = {"value": val, "thr": thr, "resolvable": resolvable}

    return {
        "tar": tar,
        # Back-compat convenience: the headline TAR@1e-5 value (may be a
        # non-resolvable artifact -- consult tar["1e-5"]["resolvable"]).
        "tar_at_far_1e-5": tar[_far_key(1e-5)]["value"],
        "eer": eer(gen, imp),
        "n_genuine": int(len(gen)),
        "n_impostor": int(len(imp)),
        "n_impostor_distinct": n_impostor_distinct,
        "far_floor": (1.0 / n_impostor_distinct) if n_impostor_distinct else None,
    }


def _n_distinct_pairs(a, b):
    """Number of unique (a[i], b[i]) index pairs (order-sensitive)."""
    if len(a) == 0:
        return 0
    pairs = np.stack([np.asarray(a, dtype=np.int64),
                      np.asarray(b, dtype=np.int64)], axis=1)
    return int(np.unique(pairs, axis=0).shape[0])


# --------------------------------------------------------------------------- #
# Pairing (baseline protocol, mirrors run_indian_eval.py).
# --------------------------------------------------------------------------- #

def _by_id(L, allowed=None):
    """label -> [row indices], optionally restricted to `allowed` labels."""
    by_id = defaultdict(list)
    for i, lab in enumerate(L):
        lab = int(lab)
        if allowed is not None and lab not in allowed:
            continue
        by_id[lab].append(i)
    return by_id


def build_baseline_pairs(L, rng, allowed=None,
                         max_genuine=MAX_GENUINE_PER_ID,
                         n_impostor=N_IMPOSTOR_TARGET):
    """Genuine (capped per id) + cross-identity impostor index pairs.

    Identical construction to run_indian_eval.py. When `allowed` is given,
    only rows whose label is in `allowed` are used for BOTH genuine and
    impostor pairs (this is how the cohort is held out with no leakage)."""
    by_id = _by_id(L, allowed=allowed)

    g_a, g_b = [], []
    for lab, idxs in by_id.items():
        if len(idxs) < 2:
            continue
        pairs = [(idxs[a], idxs[b])
                 for a in range(len(idxs)) for b in range(a + 1, len(idxs))]
        if len(pairs) > max_genuine:
            sel = rng.choice(len(pairs), max_genuine, replace=False)
            pairs = [pairs[k] for k in sel]
        for a, b in pairs:
            g_a.append(a); g_b.append(b)
    g_a, g_b = np.asarray(g_a), np.asarray(g_b)

    # Impostor pairs: sample over the rows that belong to allowed labels.
    pool = np.array(sorted(i for idxs in by_id.values() for i in idxs))
    over = int(n_impostor * 3)
    ia = pool[rng.integers(0, len(pool), size=over)]
    ib = pool[rng.integers(0, len(pool), size=over)]
    keep = L[ia] != L[ib]
    ia, ib = ia[keep][:n_impostor], ib[keep][:n_impostor]
    return (g_a, g_b), (ia, ib)


def select_cohort_ids(L, n_cohort=N_COHORT_IDS):
    """Reserve a fixed, SEED-stable subset of identities as the impostor
    cohort. Chosen by sorted label so it is deterministic and reproducible.
    Returns (cohort_id_set, test_id_set)."""
    uniq = sorted(int(x) for x in np.unique(L))
    if n_cohort >= len(uniq):
        raise ValueError("cohort would consume all identities")
    rng = np.random.default_rng(SEED)
    # SEED-stable choice over the sorted label list (no leakage: these ids
    # never appear in the test pairs).
    sel = rng.choice(len(uniq), size=n_cohort, replace=False)
    cohort_ids = {uniq[i] for i in sorted(sel)}
    test_ids = set(uniq) - cohort_ids
    return cohort_ids, test_ids


# --------------------------------------------------------------------------- #
# Variant computations (importable / unit-testable).
# --------------------------------------------------------------------------- #

def variant_single_image(E, L):
    """Raw cosine on the baseline genuine/impostor pairs. No cohort hold-out
    (this reproduces run_indian_eval.py)."""
    rng = np.random.default_rng(SEED)
    (g_a, g_b), (i_a, i_b) = build_baseline_pairs(L, rng, allowed=None)
    gen = cos(E, g_a, g_b)
    imp = cos(E, i_a, i_b)
    # WITH-replacement sampling here: report the distinct sampled-pair count so
    # the (~0.7%) duplication is transparent. The pool is huge (~tens of M
    # distinct pairs), so 1e-5 stays resolvable.
    return _scores_summary(gen, imp, n_impostor_distinct=_n_distinct_pairs(i_a, i_b))


def variant_snorm(E, L, cohort_ids=None, test_ids=None):
    """Same pairs as single_image but restricted to test ids (cohort held
    out), each raw cosine s-normalized against the held-out cohort."""
    if cohort_ids is None or test_ids is None:
        cohort_ids, test_ids = select_cohort_ids(L)
    E_cohort = E[np.isin(L, list(cohort_ids))]

    rng = np.random.default_rng(SEED)
    (g_a, g_b), (i_a, i_b) = build_baseline_pairs(L, rng, allowed=test_ids)

    # Per-row impostor-cohort mean/std for every test embedding, computed once.
    mu, sd = cohort_stats(E, E_cohort)  # shapes (N,), (N,)

    g_raw = cos(E, g_a, g_b)
    i_raw = cos(E, i_a, i_b)
    gen = np.array([snorm(s, mu[a], sd[a], mu[b], sd[b])
                    for s, a, b in zip(g_raw, g_a, g_b)], dtype=np.float64)
    imp = np.array([snorm(s, mu[a], sd[a], mu[b], sd[b])
                    for s, a, b in zip(i_raw, i_a, i_b)], dtype=np.float64)
    return _scores_summary(gen, imp, n_impostor_distinct=_n_distinct_pairs(i_a, i_b))


def build_fusion_protocol(E, L, k, rng, allowed=None,
                          max_genuine=FUSION_MAX_GENUINE_PER_ID,
                          n_impostor=FUSION_N_IMPOSTOR_TARGET):
    """Multi-frame enrolment protocol.

    For each (allowed) identity with > K images: K randomly-chosen images are
    pooled into a fused gallery template (fuse_template); the remaining same-id
    images are genuine probes (template-vs-probe). Impostor pairs are
    template-vs-other-id-probe.

    Returns:
      templates  (T, D) fused gallery templates,
      probes     (P, D) probe embeddings,
      probe_lab  (P,)   probe identity labels,
      tmpl_lab   (T,)   template identity labels,
      (g_t, g_p) genuine (template_idx, probe_idx) pairs,
      (i_t, i_p) impostor (template_idx, probe_idx) pairs.
    """
    by_id = _by_id(L, allowed=allowed)

    templates, tmpl_lab = [], []
    probes, probe_lab = [], []
    tmpl_idx_by_id = {}
    probe_idx_by_id = defaultdict(list)

    for lab, idxs in sorted(by_id.items()):
        if len(idxs) <= k:
            continue
        idxs = np.array(idxs)
        sel = rng.choice(len(idxs), size=k, replace=False)
        sel_mask = np.zeros(len(idxs), dtype=bool)
        sel_mask[sel] = True
        gallery = idxs[sel_mask]
        rest = idxs[~sel_mask]

        ti = len(templates)
        templates.append(fuse_template(E[gallery]))
        tmpl_lab.append(lab)
        tmpl_idx_by_id[lab] = ti

        for p in rest:
            probe_idx_by_id[lab].append(len(probes))
            probes.append(E[p])
            probe_lab.append(lab)

    templates = np.stack(templates).astype(np.float32)
    probes = np.stack(probes).astype(np.float32)
    tmpl_lab = np.asarray(tmpl_lab, dtype=np.int32)
    probe_lab = np.asarray(probe_lab, dtype=np.int32)

    # Genuine: each id's template vs its own probes, capped per id.
    g_t, g_p = [], []
    for lab, ti in tmpl_idx_by_id.items():
        own = probe_idx_by_id[lab]
        if len(own) > max_genuine:
            sel = rng.choice(len(own), max_genuine, replace=False)
            own = [own[k2] for k2 in sel]
        for p in own:
            g_t.append(ti); g_p.append(p)
    g_t, g_p = np.asarray(g_t), np.asarray(g_p)

    # Impostor: template vs probe of a DIFFERENT identity. With only ~80
    # templates the cross-identity (template, probe) space is small (~T*P,
    # ~5e5 pairs), so we enumerate EVERY distinct cross-id pair rather than
    # sampling 1M WITH replacement -- the latter is ~55% duplicates and makes
    # FAR=1e-5 (10th-highest score) a few-sample artifact. Vectorized: build
    # the (T,P) label-mismatch mask and take its nonzero (t,p) indices.
    mism = tmpl_lab[:, None] != probe_lab[None, :]   # (T, P) bool
    it, ip = np.nonzero(mism)                          # all distinct cross-id pairs
    it = it.astype(np.int64); ip = ip.astype(np.int64)
    # Cap only if the distinct count somehow exceeds the budget (it won't for
    # ~80 templates); a SEED-stable subsample keeps it deterministic.
    if len(it) > n_impostor:
        sel = rng.choice(len(it), size=n_impostor, replace=False)
        it, ip = it[sel], ip[sel]
    return templates, probes, probe_lab, tmpl_lab, (g_t, g_p), (it, ip)


def variant_fusion(E, L, k, test_ids=None):
    """K-frame fused template vs single probe, raw cosine."""
    if test_ids is None:
        _cohort, test_ids = select_cohort_ids(L)
    rng = np.random.default_rng(SEED)
    templates, probes, _pl, _tl, (g_t, g_p), (i_t, i_p) = build_fusion_protocol(
        E, L, k, rng, allowed=test_ids)
    gen = cos2(templates, g_t, probes, g_p)
    imp = cos2(templates, i_t, probes, i_p)
    # Fusion impostors are already distinct cross-id pairs (see
    # build_fusion_protocol), so the distinct count == len(imp).
    return _scores_summary(gen, imp, n_impostor_distinct=len(i_t))


def variant_fusion_snorm(E, L, k, cohort_ids=None, test_ids=None):
    """K-frame fused template vs probe, with s-norm on the
    template-vs-probe scores (cohort_stats of the template and the probe)."""
    if cohort_ids is None or test_ids is None:
        cohort_ids, test_ids = select_cohort_ids(L)
    E_cohort = E[np.isin(L, list(cohort_ids))]

    rng = np.random.default_rng(SEED)
    templates, probes, _pl, _tl, (g_t, g_p), (i_t, i_p) = build_fusion_protocol(
        E, L, k, rng, allowed=test_ids)

    # Cohort stats for templates (fused) and probes against the held-out cohort.
    mu_t, sd_t = cohort_stats(templates, E_cohort)  # (T,)
    mu_p, sd_p = cohort_stats(probes, E_cohort)      # (P,)

    g_raw = cos2(templates, g_t, probes, g_p)
    i_raw = cos2(templates, i_t, probes, i_p)
    gen = np.array([snorm(s, mu_t[t], sd_t[t], mu_p[p], sd_p[p])
                    for s, t, p in zip(g_raw, g_t, g_p)], dtype=np.float64)
    imp = np.array([snorm(s, mu_t[t], sd_t[t], mu_p[p], sd_p[p])
                    for s, t, p in zip(i_raw, i_t, i_p)], dtype=np.float64)
    return _scores_summary(gen, imp, n_impostor_distinct=len(i_t))


def compute_all_variants(E, L):
    """Run every variant and return the dict that goes under "variants"."""
    cohort_ids, test_ids = select_cohort_ids(L)
    return {
        "single_image": variant_single_image(E, L),
        "snorm": variant_snorm(E, L, cohort_ids, test_ids),
        "fusion_k3": variant_fusion(E, L, 3, test_ids),
        "fusion_k5": variant_fusion(E, L, 5, test_ids),
        "fusion_k3_snorm": variant_fusion_snorm(E, L, 3, cohort_ids, test_ids),
    }


# --------------------------------------------------------------------------- #
# Driver.
# --------------------------------------------------------------------------- #

def _fmt(v):
    return "n/a" if v is None else f"{v * 100:6.2f} %"


def _fmt_cell(entry):
    """Format one TAR cell as 'NN.NN %' with a trailing '*' when the FAR is
    not resolvable on this variant's distinct impostor pool."""
    v = entry["value"]
    s = "  n/a " if v is None else f"{v * 100:6.2f}"
    return f"{s}{'*' if not entry['resolvable'] else ' '}"


def main():
    if not CACHE.exists():
        raise SystemExit(f"cached embeddings not found at {CACHE}; "
                         f"run run_indian_eval.py first to build the cache.")
    d = np.load(CACHE, allow_pickle=True)
    E, L = d["E"].astype(np.float32), d["L"].astype(np.int32)
    print(f"loaded cached embeddings: {E.shape}", flush=True)

    cohort_ids, test_ids = select_cohort_ids(L)
    print(f"cohort: {len(cohort_ids)} held-out ids "
          f"({E[np.isin(L, list(cohort_ids))].shape[0]} imgs); "
          f"test: {len(test_ids)} ids", flush=True)

    t0 = time.time()
    variants = compute_all_variants(E, L)
    print(f"computed all variants in {time.time() - t0:.0f}s\n", flush=True)

    # Comparison table. A trailing '*' marks a FAR that is NOT resolvable on
    # that variant's distinct impostor pool (<10 impostors above threshold);
    # its TAR is a few-sample artifact, not a reliable measurement.
    print(f"{'variant':<18} | {'TAR@1e-3':>8} | {'TAR@1e-4':>8} | "
          f"{'TAR@1e-5':>8} | {'EER':>8} | {'n_imp_distinct':>14}", flush=True)
    print(f"{'-' * 18}-+-{'-' * 8}-+-{'-' * 8}-+-{'-' * 8}-+-{'-' * 8}-+-"
          f"{'-' * 14}", flush=True)
    for name, r in variants.items():
        eer_s = "n/a" if r["eer"] is None else f"{r['eer'] * 100:6.3f} %"
        t = r["tar"]
        print(f"{name:<18} | {_fmt_cell(t['1e-3']):>8} | "
              f"{_fmt_cell(t['1e-4']):>8} | {_fmt_cell(t['1e-5']):>8} | "
              f"{eer_s:>8} | {r['n_impostor_distinct']:>14,}", flush=True)
    print("  ('*' = FAR not resolvable on this variant's distinct impostor "
          "pool; TAR shown is a few-sample artifact)", flush=True)

    # Sanity check against the baseline (single_image must still reproduce it,
    # and at a FAR that is resolvable on its pool).
    si_entry = variants["single_image"]["tar"]["1e-5"]
    si = si_entry["value"]
    if si is not None:
        ok = abs(si - 0.0887) < 0.005 and si_entry["resolvable"]
        print(f"\nsingle_image TAR@1e-5 = {si:.4f} "
              f"(baseline ~0.0887, resolvable={si_entry['resolvable']}) -> "
              f"{'OK' if ok else 'MISMATCH'}", flush=True)

    # Honest resolution note (uses the ACTUAL distinct count of the fusion
    # protocol, which is governed by the ~80 templates).
    fusion_distinct = variants["fusion_k3"]["n_impostor_distinct"]
    fusion_note = (
        f"Fusion impostor space is ~{fusion_distinct:,} distinct "
        f"(template,probe) pairs (every cross-identity pair over "
        f"{len(test_ids)} test identities / ~80 fused templates, enumerated "
        f"in full -- not sampled with replacement). FAR=1e-5 is below reliable "
        f"resolution for the fusion protocol (it needs >=10 impostors above "
        f"the threshold but has <10, so its TAR@1e-5 is a few-sample "
        f"artifact); fusion is therefore reported at FAR=1e-3/1e-4 (both "
        f"resolvable) and EER. single_image/snorm pools (~1e6 distinct pairs) "
        f"resolve 1e-5."
    )
    print(f"\n{fusion_note}", flush=True)

    # Merge into the existing report, preserving suite/protocol/results.
    if REPORT.exists():
        report = json.loads(REPORT.read_text())
    else:
        report = {"suite": "indian-bollywood",
                  "protocol": "all-pairs verification", "results": {}}
    report["variants"] = variants
    report["fusion_resolution_note"] = fusion_note
    report["limitations"] = LIMITATIONS

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {REPORT}", flush=True)


if __name__ == "__main__":
    main()
