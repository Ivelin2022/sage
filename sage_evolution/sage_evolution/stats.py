"""Paired statistics across seeds + McNemar on paired predictions."""
import numpy as np
from scipy import stats


def paired_summary(a, b, n_boot=10000, seed=0):
    """a, b: per-seed metric arrays (same seeds). Returns mean diff, 95% bootstrap CI
    of the mean diff, paired t-test p, Wilcoxon signed-rank p, win/loss/tie counts."""
    a = np.asarray(a, float); b = np.asarray(b, float); d = a - b
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, (n_boot, len(d)), replace=True).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    t_p = stats.ttest_rel(a, b).pvalue if len(d) > 1 and np.any(d != 0) else 1.0
    try:
        w_p = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        w_p = 1.0
    return dict(mean_a=float(a.mean()), mean_b=float(b.mean()), diff=float(d.mean()),
                ci_lo=float(lo), ci_hi=float(hi), t_p=float(t_p), wilcoxon_p=float(w_p),
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()),
                n=len(d))


def mean_ci(x, n_boot=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    boots = rng.choice(x, (n_boot, len(x)), replace=True).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0, float(lo), float(hi)


def mcnemar(pred_a, pred_b, y):
    """Exact McNemar on paired item-level correctness. b = a right & b wrong."""
    ca = pred_a == y; cb = pred_b == y
    b = int(np.sum(ca & ~cb)); c = int(np.sum(~ca & cb))
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) else 1.0
    return dict(b=b, c=c, p=float(p))
