"""Confirmation of the best configuration found in the ablations (exp05), on fresh
seeds, against the strongest classical baselines.

  KMeans                     per-class batch k-means
  GLVQ-20 (from SAGE)        20 epochs, rate picked on validation
  KMeans+GLVQ-20             same from the k-means memory
  SAGE+Evo                   SAGE init, all 7 operators, 4 candidates, selection on the
                             full training set, 2000 attempts
  SAGE+Evo-random            same with random (undirected) proposals -- the control
  KMeans+Evo                 same evolution from the k-means memory
Seeds start at 100 so none coincides with the development seeds 0-29.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import *
from sage_evolution import data, memory as M, evolution as E, metrics, stats

N_ATTEMPTS = 2000


def run_seed(args):
    seed, cap, dataset = args
    D = data.load_split(dataset, dim=64, n_val=10000, seed=seed)
    Xtr, ytr, Xva, yva, Xte, yte = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    rng = np.random.default_rng(seed); p = rng.permutation(len(ytr)); Xtr, ytr = Xtr[p], ytr[p]
    rows = []; preds = {}

    def rec(name, mem, wall, extra=None):
        r = metrics.evaluate(mem, Xte, yte); v = metrics.evaluate(mem, Xva, yva)
        row = dict(seed=seed, capacity=cap, method=name, test_acc=r["acc"], test_f1=r["macro_f1"],
                   val_acc=v["acc"], wall=wall, bytes=mem.bytes())
        for c, a in enumerate(r["per_class"]): row["acc_c%d" % c] = a
        if extra: row.update(extra)
        rows.append(row); preds[name] = r["pred"].astype(np.int8)

    sage = M.make_memory("sage", Xtr, ytr, 64, cap, D["n_classes"], seed=seed)
    t = time.time(); km = M.make_memory("kmeans", Xtr, ytr, 64, cap, D["n_classes"], seed=seed); rec("KMeans", km, time.time() - t)
    rec("SAGE", sage, 0.0)
    for name, base in (("GLVQ-20", sage), ("KMeans+GLVQ-20", km)):
        best = None; t = time.time()
        for lr in (0.01, 0.03, 0.1):
            m = base.copy(); M.glvq_train(m, Xtr, ytr, epochs=20, lr0=lr, seed=seed)
            va = metrics.evaluate(m, Xva, yva)["acc"]
            if best is None or va > best[0]: best = (va, m, lr)
        rec(name, best[1], time.time() - t, dict(lr0=best[2]))
    for name, base, directed in (("SAGE+Evo", sage, True), ("SAGE+Evo-random", sage, False), ("KMeans+Evo", km, True)):
        m = base.copy(); t = time.time()
        m, ev = E.evolve(m, Xtr, ytr, Xtr, ytr, N_ATTEMPTS, ops=E.ALL_OPS, alpha=0.3, n_candidates=4,
                         directed=directed, seed=seed)
        s = ev.summary()
        rec(name, m, time.time() - t, dict(accept_rate=s["accept_rate"], dots=s["dots"],
                                            alloc=" ".join(map(str, s["alloc"]))))
    return rows, preds, yte.astype(np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30); ap.add_argument("--seed_start", type=int, default=100)
    ap.add_argument("--cap", type=int, default=100); ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    name = "exp06_confirm_%s_cap%d" % (a.dataset, a.cap)
    tee = Tee(os.path.join(LOGS, name + ".log")); print("=== %s ===" % name, provenance(), vars(a))
    jobs = [(s, a.cap, a.dataset) for s in range(a.seed_start, a.seed_start + a.seeds)]
    rows = []; preds = {}; ytes = []; t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for r, p, yte in ex.map(run_seed, jobs):
            rows += r; ytes.append(yte)
            for k, v in p.items(): preds.setdefault(k, []).append(v)
            print("  seed %d done (%.0fs): " % (r[0]["seed"], time.time() - t0) +
                  " | ".join("%s %.4f" % (x["method"], x["test_acc"]) for x in r), flush=True)
            write_csv(rows, os.path.join(RESULTS, name + "_runs.csv"))          # partial save after every seed
    write_csv(rows, os.path.join(RESULTS, name + "_runs.csv"))
    np.savez_compressed(os.path.join(RESULTS, name + "_preds.npz"), yte=np.array(ytes), **{k: np.array(v) for k, v in preds.items()})
    methods = list(dict.fromkeys(r["method"] for r in rows))
    get = lambda m, k: np.array([r[k] for r in rows if r["method"] == m], float)
    km = get("KMeans", "test_acc") * 100
    print("\n%-16s %7s %6s %15s %9s %9s %7s %7s %6s" % ("method", "test%", "sd", "95% CI", "vsKM pp", "p(wilc)", "W/L/T", "val%", "wall"))
    summary = {}
    for m in methods:
        te = get(m, "test_acc") * 100; mean, sd, lo, hi = stats.mean_ci(te); ps = stats.paired_summary(te, km)
        mc = None
        z = dict(yte=np.array(ytes), **{k: np.array(v) for k, v in preds.items()})
        res = [stats.mcnemar(z[m][i], z["KMeans"][i], z["yte"][i]) for i in range(len(ytes))]
        B = sum(r["b"] for r in res); Cc = sum(r["c"] for r in res)
        from scipy.stats import binomtest
        pooled = binomtest(min(B, Cc), B + Cc, 0.5).pvalue if B + Cc else 1.0
        summary[m] = dict(test_mean=mean, test_sd=sd, ci=[lo, hi], val_mean=float(get(m, "val_acc").mean() * 100),
                          vs_kmeans=ps, mcnemar_pooled=dict(b=B, c=Cc, p=pooled), wall=float(get(m, "wall").mean()))
        print("%-16s %7.2f %6.2f [%6.2f, %6.2f] %+9.2f %9.3g %2d/%2d/%2d %7.2f %6.0f   McNemar pooled b=%d c=%d p=%.2g" % (
            m, mean, sd, lo, hi, ps["diff"], ps["wilcoxon_p"], ps["wins"], ps["losses"], ps["ties"],
            get(m, "val_acc").mean() * 100, get(m, "wall").mean(), B, Cc, pooled))
    write_json(dict(provenance=provenance(), args=vars(a), summary=summary), os.path.join(RESULTS, name + "_summary.json"))
    print("total %.0fs" % (time.time() - t0)); tee.close()


if __name__ == "__main__":
    main()
