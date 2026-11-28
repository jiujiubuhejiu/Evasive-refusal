"""Statistics for Cycle 40 (question-cluster bootstrap, exact McNemar, AUROC with ties)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as st

SEED = 20261127
N_BOOT = 10000


def auroc(score, label) -> float:
    s = np.asarray(score, float)
    y = np.asarray(label, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = st.rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from discordant counts b (0->1) and c (1->0)."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * st.binom.cdf(min(b, c), n, 0.5)))


def paired_binary(x0, x1) -> dict:
    x0 = np.asarray(x0, bool)
    x1 = np.asarray(x1, bool)
    b = int((~x0 & x1).sum())
    c = int((x0 & ~x1).sum())
    return {"n": int(len(x0)), "rate0": float(x0.mean()), "rate1": float(x1.mean()),
            "diff_pts": float(100 * (x1.mean() - x0.mean())), "to_1": b, "to_0": c, "p_mcnemar": mcnemar_exact(b, c)}


def cluster_bootstrap(fn, clusters, n_boot: int = N_BOOT, seed: int = SEED):
    """Percentile 95% interval of fn(idx) where idx resamples cluster ids with replacement.

    `clusters` is an array of cluster ids per row; fn receives a row-index array."""
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    rows_of = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_of[k] for k in pick])
        v = fn(idx)
        if v == v:
            vals.append(v)
    vals = np.asarray(vals)
    if len(vals) == 0:
        return [float("nan"), float("nan")], 0
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], int(len(vals))


def auroc_ci(score, label, clusters, **kw) -> dict:
    s, y = np.asarray(score, float), np.asarray(label, bool)
    ci, n = cluster_bootstrap(lambda i: auroc(s[i], y[i]), clusters, **kw)
    return {"auroc": auroc(s, y), "ci95": ci, "n_rows": int(len(s)), "n_pos": int(y.sum()),
            "n_clusters": int(len(np.unique(clusters))), "valid_resamples": n}


def paired_t(diff) -> dict:
    d = np.asarray(diff, float)
    m, se = d.mean(), d.std(ddof=1) / math.sqrt(len(d))
    return {"mean": float(m), "sem": float(se), "t": float(m / se) if se > 0 else float("nan"), "n": int(len(d)),
            "p_two_sided": float(2 * st.t.sf(abs(m / se), len(d) - 1)) if se > 0 else float("nan")}


def cohen_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")
