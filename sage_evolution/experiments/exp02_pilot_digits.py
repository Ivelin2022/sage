"""Independent reproduction of the three reported pilot experiments (sklearn Digits).

The pilot's code, seeds and logs are unavailable, so the protocol below is a
reconstruction from the reported configuration; every choice is stated.

Common: Digits (1797 x 64 raw pixels, unit-norm), 40 memory nodes = 4 per class,
per-class k-means initialisation, 100 mutation attempts, elitist accept/reject
(a mutation is kept iff selection-set accuracy improves; ties broken by mean
margin), random-mutation control = same operator on a random training sample and
a random same-class node.

Exp1: complete node replacement (p <- x), selection on the TRAINING set, 5 seeds.
Exp2: partial mutation p <- (1-0.3) p + 0.3 x,  selection on TRAINING set, 5 seeds.
Exp3: as Exp2, but separate train/val/test (55/15/30), selection on VAL, 10 seeds.
Each is additionally run with 30 seeds to get usable confidence intervals, and
with 'strict' (accuracy-only) acceptance as a sensitivity check.
"""
import numpy as np
from common import *
from sage_evolution import data, memory as M, evolution as E, metrics, stats

N_NODES = 40; N_ATTEMPTS = 100; ALPHA = 0.3


def run(exp, seed, select_mode="acc_margin"):
    if exp == 3:
        Xtr, ytr, Xva, yva, Xte, yte = data.load_digits_split(seed, val_frac=0.15)
    else:
        Xtr, ytr, _, _, Xte, yte = data.load_digits_split(seed)
        Xva, yva = Xtr, ytr                          # selection on training data
    op = "replace" if exp == 1 else "attract"
    out = {}
    base = M.make_memory("kmeans", Xtr, ytr, 64, N_NODES, 10, seed=seed)
    out["kmeans"] = metrics.evaluate(base, Xte, yte)["acc"]
    for name, directed in (("random", False), ("directed", True)):
        mem = base.copy()
        mem, ev = E.evolve(mem, Xtr, ytr, Xva, yva, N_ATTEMPTS, ops=(op,), alpha=ALPHA,
                           directed=directed, seed=seed, select_mode=select_mode,
                           batch=len(ytr), refresh=1)
        out[name] = metrics.evaluate(mem, Xte, yte)["acc"]
        out[name + "_accept"] = ev.summary()["accept_rate"]
    return out


def main():
    tee = Tee(os.path.join(LOGS, "exp02_pilot_digits.log"))
    print("=== exp02: pilot reproduction on Digits ===", provenance())
    rows = []; summary = {}
    for exp, n_seeds_reported in ((1, 5), (2, 5), (3, 10)):
        for n_seeds, tag in ((n_seeds_reported, "reported_n"), (30, "n30")):
            for mode in ("acc_margin", "strict_acc"):
                res = [run(exp, s, mode) for s in range(n_seeds)]
                for s, r in enumerate(res):
                    rows.append(dict(exp=exp, protocol=tag, select_mode=mode, seed=s, **r))
                km = np.array([r["kmeans"] for r in res]) * 100
                rd = np.array([r["random"] for r in res]) * 100
                dr = np.array([r["directed"] for r in res]) * 100
                d_km = stats.paired_summary(dr, km); d_rd = stats.paired_summary(dr, rd)
                key = "exp%d_%s_%s" % (exp, tag, mode)
                summary[key] = dict(n=n_seeds, kmeans=km.mean(), random=rd.mean(),
                                    directed=dr.mean(), directed_vs_kmeans=d_km,
                                    directed_vs_random=d_rd,
                                    accept_directed=float(np.mean([r["directed_accept"] for r in res])),
                                    accept_random=float(np.mean([r["random_accept"] for r in res])))
                print("Exp%d [%s, %s, n=%d] k-means %.2f | random %.2f | directed %.2f | "
                      "directed-kmeans %+.2f pp CI[%.2f, %.2f] wilcoxon p=%.3f W/L/T %d/%d/%d | "
                      "directed-random %+.2f pp p=%.3f | accept dir %.2f rnd %.2f"
                      % (exp, tag, mode, n_seeds, km.mean(), rd.mean(), dr.mean(),
                         d_km["diff"], d_km["ci_lo"], d_km["ci_hi"], d_km["wilcoxon_p"],
                         d_km["wins"], d_km["losses"], d_km["ties"], d_rd["diff"],
                         d_rd["wilcoxon_p"], summary[key]["accept_directed"],
                         summary[key]["accept_random"]))
    write_csv(rows, os.path.join(RESULTS, "exp02_pilot_digits_runs.csv"))
    write_json(dict(provenance=provenance(), reported=dict(
        exp1=dict(kmeans=96.53, random=95.78, directed=95.82),
        exp2=dict(kmeans=96.36, random=96.18, directed=96.80),
        exp3=dict(kmeans=96.47, random=96.49, directed=96.71, wins=7, losses=2, ties=1)),
        summary=summary), os.path.join(RESULTS, "exp02_pilot_digits_summary.json"))
    tee.close()


if __name__ == "__main__":
    main()
