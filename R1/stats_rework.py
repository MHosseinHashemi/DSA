#!/usr/bin/env python3
"""
Statistics rework for the DSA manuscript (Reviewer 1.3, 7.1, 7.2, 7.3).

INPUT  an .npz file with one array per model, each of shape (S, N):
         S = number of seeds (10), N = number of test windows,
         entry [s, tau] = MSE of seed s on window tau, averaged over the H=12 horizons,
         on the ORIGINAL (inverse-scaled) target scale, windows in the same order for all models.
       Required keys: DSA, iTransformer, TaTS, GPT4MTS (rename with --models).
       Produce it from your evaluation code with e.g.
           loss[s] = ((pred_s - y_true) ** 2).mean(axis=1)      # (N,)
           np.savez("losses.npz", DSA=np.stack(dsa_list), iTransformer=..., ...)

OUTPUT (printed + CSV in --out):
  1. Diagnostic: which unit reproduces the published 54.95 / 37.29 / 67.23 % and d = 0.555 / 0.337 / 0.345.
  2. Seed-averaged-loss DM tests: Newey-West z, HLN-style t, and Monte-Carlo fixed-smoothing p.
  3. Per-seed DM p-values: number of rejections and the Cauchy combination (Liu & Xie 2020).
  4. Model Confidence Set (arch package) on the SAME seed-averaged series, 75/90/95 % levels.
  5. Rank probabilities from a two-level bootstrap (seeds AND blocks of windows).
Sign convention: d = loss(DSA) - loss(baseline); negative favours DSA (as in the paper).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------- DM machinery
def nw_var_of_mean(d, q):
    """Bartlett (Newey-West) long-run variance of the sample mean of d."""
    n = len(d)
    dc = d - d.mean()
    s = dc @ dc / n
    for k in range(1, q + 1):
        s += 2.0 * (1.0 - k / (q + 1.0)) * (dc[k:] @ dc[:-k]) / n
    return s / n


def dm_notebook(d, h=12):
    """Exact replica of dm_test() in the 'diebold-mariano-tests' notebook (cells 21-22):
    UNWEIGHTED (rectangular) autocovariance sum up to lag h-1, HLN factor, normal p-value.
    This is NOT Newey-West (no Bartlett weights) and the HLN factor is not mentioned in the paper."""
    n = len(d)
    dbar = d.mean()
    lrv = np.mean((d - dbar) ** 2)
    for k in range(1, h):
        lrv += 2 * np.mean((d[k:] - dbar) * (d[:-k] - dbar))
    z = dbar / (np.sqrt(max(lrv / n, 0.0)) + 1e-10)
    z *= np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 0.0))
    return z, 2 * stats.norm.sf(abs(z)), lrv


def dm_stat(d, q):
    return d.mean() / np.sqrt(nw_var_of_mean(d, q))


def dm_stat_batch(Z, q):
    """Same statistic for many series at once; Z has shape (M, N)."""
    n = Z.shape[1]
    Zc = Z - Z.mean(axis=1, keepdims=True)
    s = (Zc * Zc).sum(axis=1) / n
    for k in range(1, q + 1):
        s += 2.0 * (1.0 - k / (q + 1.0)) * (Zc[:, k:] * Zc[:, :-k]).sum(axis=1) / n
    return Z.mean(axis=1) / np.sqrt(s / n)


_FB_CACHE = {}


def fixed_b_reference(n, q, m=200_000, seed=12345, chunk=20_000):
    """Finite-sample reference distribution of the NW t-statistic under an iid null.
    Under fixed-smoothing asymptotics (b = (q+1)/N) the limit law does not depend on the
    serial-correlation nuisance parameters, so this approximates it (Coroneo & Iacone 2020)."""
    key = (n, q, m, seed)
    if key not in _FB_CACHE:
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(m // chunk):
            out.append(dm_stat_batch(rng.standard_normal((chunk, n)), q))
        _FB_CACHE[key] = np.abs(np.concatenate(out))
    return _FB_CACHE[key]


def p_normal(z):
    return 2 * stats.norm.sf(abs(z))


def p_hln(z, n, h):
    """Harvey-Leybourne-Newbold (1997) finite-sample factor with Student t(n-1).
    Derived for rectangular-kernel h-step errors; used here as an approximation."""
    factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return 2 * stats.t.sf(abs(z * factor), df=n - 1)


def p_fixed_b(z, n, q):
    ref = fixed_b_reference(n, q)
    return (1 + (ref >= abs(z)).sum()) / (1 + len(ref))


def cauchy_combination(p):
    p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    t = np.mean(np.tan((0.5 - p) * np.pi))
    return 0.5 - np.arctan(t) / np.pi


# ----------------------------------------------------------------- effect sizes
def cohen_d(d):
    return d.mean() / d.std(ddof=1)


def rel_reduction(l_base, l_dsa):
    ok = l_base > 0
    return 100.0 * np.mean((l_base[ok] - l_dsa[ok]) / l_base[ok])


# ----------------------------------------------------------------- bootstrap ranks
def two_level_rank_bootstrap(L, block, reps, seed=0, resample_windows=True):
    """L: dict model -> (S, N). Each draw: resample seeds (per model, with replacement) and
    circular blocks of windows (shared by all models); rank models by mean loss."""
    rng = np.random.default_rng(seed)
    names = list(L)
    S, N = next(iter(L.values())).shape
    nb = int(np.ceil(N / block))
    counts = np.zeros((len(names), len(names)))
    for _ in range(reps):
        if resample_windows:
            starts = rng.integers(0, N, size=nb)
            idx = ((starts[:, None] + np.arange(block)[None, :]) % N).reshape(-1)[:N]
        else:
            idx = np.arange(N)          # seeds-only bootstrap: the test windows are held fixed
        means = []
        for nm in names:
            si = rng.integers(0, S, size=S)
            means.append(L[nm][si][:, idx].mean())
        ranks = np.argsort(np.argsort(means))
        counts[np.arange(len(names)), ranks] += 1
    return pd.DataFrame(100 * counts / reps, index=names,
                        columns=[f"rank{i + 1}" for i in range(len(names))])


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--models", default="DSA,iTransformer,TaTS,GPT4MTS")
    ap.add_argument("--h", type=int, default=12)
    ap.add_argument("--mcs-reps", type=int, default=5000)
    ap.add_argument("--rank-reps", type=int, default=5000)
    ap.add_argument("--out", default="stats_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    names = a.models.split(",")
    raw = np.load(a.npz)
    L = {m: np.asarray(raw[m], float) for m in names}
    S, N = L[names[0]].shape
    for m in names:
        assert L[m].shape == (S, N), f"{m}: shape {L[m].shape} != {(S, N)} (windows must be aligned)"
    q = a.h - 1
    dsa, bases = names[0], names[1:]
    print(f"seeds S={S}, test windows N={N}, NW truncation q={q}  (report N in Sec. 4.1!)\n")

    # 1. unit diagnostic ----------------------------------------------------
    rows = []
    for b in bases:
        Lb, Ld = L[b], L[dsa]
        avg_b, avg_d = Lb.mean(0), Ld.mean(0)
        rows.append(dict(
            baseline=b,
            delta_mse_agg=Ld.mean() - Lb.mean(),
            agg_reduction_pct=100 * (1 - Ld.mean() / Lb.mean()),
            pct_per_window_of_seed_avg=rel_reduction(avg_b, avg_d),
            pct_pooled_seed_window=rel_reduction(Lb.ravel(), Ld.ravel()),
            pct_per_seed_aggregate=100 * np.mean(1 - Ld.mean(1) / Lb.mean(1)),
            d_window_seed_avg=cohen_d(avg_d - avg_b),
            d_pooled_seed_window=cohen_d((Ld - Lb).ravel()),
            d_seed_level=cohen_d(Ld.mean(1) - Lb.mean(1)),
        ))
    diag = pd.DataFrame(rows).set_index("baseline")
    diag.to_csv(os.path.join(a.out, "unit_diagnostic.csv"))
    print("1) UNIT DIAGNOSTIC - find the column that reproduces the published values "
          "(54.95/37.29/67.23 %, d=0.555/0.337/0.345)")
    print(diag.round(3).T.to_string(), "\n")

    # 2. seed-averaged DM ----------------------------------------------------
    rows = []
    for b in bases:
        d = L[dsa].mean(0) - L[b].mean(0)
        z = dm_stat(d, q)
        zn, pn, lrv_rect = dm_notebook(d, a.h)
        rows.append(dict(baseline=b, mean_diff=d.mean(), DM_z=z,
                         p_normal_NW=p_normal(z), p_HLN_t=p_hln(z, N, a.h),
                         p_fixed_b_MC=p_fixed_b(z, N, q),
                         NOTEBOOK_z=zn, NOTEBOOK_p=pn, rect_LRV_negative=bool(lrv_rect <= 0)))
    t2 = pd.DataFrame(rows).set_index("baseline")
    t2.to_csv(os.path.join(a.out, "dm_seed_averaged.csv"))
    print("2) DM ON SEED-AVERAGED PER-WINDOW LOSS (primary; use fixed-b or HLN column)")
    print("   NOTEBOOK_* columns replicate your current Table 12 estimator (rectangular LRV + HLN + normal); the others use Bartlett/Newey-West")
    print(t2.round(4).to_string(), "\n")

    # 3. per-seed DM + Cauchy combination -----------------------------------
    rows = []
    for b in bases:
        zs = np.array([dm_stat(L[dsa][s] - L[b][s], q) for s in range(S)])
        ps = np.array([p_fixed_b(z, N, q) for z in zs])
        rows.append(dict(baseline=b, seeds_p_lt_0_05=int((ps < 0.05).sum()),
                         seeds_favouring_DSA=int((zs < 0).sum()),
                         median_seed_p=float(np.median(ps)),
                         cauchy_combined_p=cauchy_combination(ps)))
    t3 = pd.DataFrame(rows).set_index("baseline")
    t3.to_csv(os.path.join(a.out, "dm_per_seed.csv"))
    print("3) PER-SEED DM (fixed-b p-values) AND CAUCHY COMBINATION ACROSS SEEDS")
    print(t3.round(4).to_string(), "\n")

    # 4. MCS on the same series ----------------------------------------------
    try:
        from arch.bootstrap import MCS
        losses = pd.DataFrame({m: L[m].mean(0) for m in names})
        rows = []
        for conf, size in ((75, 0.25), (90, 0.10), (95, 0.05)):
            mcs = MCS(losses, size=size, reps=a.mcs_reps, block_size=a.h, method="R", seed=0)
            mcs.compute()
            rows.append(dict(confidence=f"{conf}%", included=", ".join(sorted(mcs.included)),
                             excluded=", ".join(sorted(mcs.excluded))))
        pv = mcs.pvalues
        t4 = pd.DataFrame(rows).set_index("confidence")
        t4.to_csv(os.path.join(a.out, "mcs.csv"))
        pv.to_csv(os.path.join(a.out, "mcs_pvalues.csv"))
        print(f"4) MODEL CONFIDENCE SET (range statistic, stationary block bootstrap, "
              f"block={a.h}, reps={a.mcs_reps}) on seed-averaged losses")
        print(t4.to_string())
        print("MCS p-values (last run):\n" + pv.round(4).to_string(), "\n")
    except ImportError:
        print("4) skipped: pip install arch\n")

    # 5. rank probabilities ---------------------------------------------------
    rk = two_level_rank_bootstrap(L, block=a.h, reps=a.rank_reps)
    rk.to_csv(os.path.join(a.out, "rank_probabilities_two_level.csv"))
    print("5) RANK PROBABILITIES (%), resampling seeds AND window blocks")
    print(rk.round(1).to_string())
    rk0 = two_level_rank_bootstrap(L, block=a.h, reps=a.rank_reps, resample_windows=False)
    rk0.to_csv(os.path.join(a.out, "rank_probabilities_seeds_only.csv"))
    print("\n5b) RANK PROBABILITIES (%), resampling SEEDS ONLY (test windows held fixed)")
    print(rk0.round(1).to_string())


if __name__ == "__main__":
    main()
