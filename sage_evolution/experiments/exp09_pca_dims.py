"""PCA x evolution: does the value of the evolutionary post-processor depend on the
frozen feature dimensionality, and is PCA itself useful for it?

For each PCA dimension (16, 32, 64, 128, 256, none = 784 raw unit-norm pixels), at 100
slots, fresh seeds 100+:
  KMeans | GLVQ-20 | KMeans+GLVQ-20 | SAGE | Evo-v2 (from SAGE) | Evo-v2-random | KMeans+Evo-v2
Evo-v2 = all 7 operators + adaptive pair step + batch pair step, 4 candidates,
selection on the training set, 2000 attempts (the exp10 recipe). Fitness evaluation
cost grows linearly with the dimension, so the wall column is part of the answer.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import *
from sage_evolution import data, memory as M, evolution as E, metrics, stats

V2_OPS = E.ALL_OPS + ("attract_repel_adaptive", "batch_pair")


def glvq_best(base, Xtr, ytr, Xva, yva, epochs, seed):
    best = None
    for lr in (0.01, 0.03, 0.1):
        m = base.copy(); M.glvq_train(m, Xtr, ytr, epochs=epochs, lr0=lr, seed=seed)
        va = metrics.evaluate(m, Xva, yva)["acc"]
        if best is None or va > best[0]: best = (va, m, lr)
    return best[1], best[2]


def run_job(args):
    seed, dim, cap, dataset, attempts = args
    D = data.load_split(dataset, dim=dim, n_val=10000, seed=seed); K = D["n_classes"]; d = D["Xtr"].shape[1]
    Xtr, ytr, Xva, yva, Xte, yte = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    rng = np.random.default_rng(seed); p = rng.permutation(len(ytr)); Xtr, ytr = Xtr[p], ytr[p]
    rows = []

    def rec(name, mem, wall, extra=None):
        r = metrics.evaluate(mem, Xte, yte); v = metrics.evaluate(mem, Xva, yva)
        row = dict(seed=seed, dim=d, capacity=cap, dataset=dataset, method=name, test_acc=r["acc"], test_f1=r["macro_f1"],
                   val_acc=v["acc"], wall=wall, bytes=mem.bytes(), latency_us=r["latency_us"])
        if extra: row.update(extra)
        rows.append(row)

    sage = M.make_memory("sage", Xtr, ytr, d, cap, K, seed=seed)
    t = time.time(); km = M.make_memory("kmeans", Xtr, ytr, d, cap, K, seed=seed); rec("KMeans", km, time.time() - t)
    rec("SAGE", sage, 0.0)
    t = time.time(); g, lr = glvq_best(sage, Xtr, ytr, Xva, yva, 20, seed); rec("GLVQ-20", g, time.time() - t, dict(lr0=lr))
    t = time.time(); gk, lr = glvq_best(km, Xtr, ytr, Xva, yva, 20, seed); rec("KMeans+GLVQ-20", gk, time.time() - t, dict(lr0=lr))
    for name, base, directed in (("Evo-v2", sage, True), ("Evo-v2-random", sage, False), ("KMeans+Evo-v2", km, True)):
        mem = base.copy(); t0 = time.time()
        ev = E.Evolver(mem, Xtr, ytr, Xtr, ytr, ops=V2_OPS, alpha=0.3, n_candidates=4, directed=directed, seed=seed)
        ev.run(attempts); s = ev.summary()
        rec(name, mem, time.time() - t0, dict(accept_rate=s["accept_rate"], dots=s["dots"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--seed_start", type=int, default=100)
    ap.add_argument("--dims", default="16,32,64,128,256,0"); ap.add_argument("--cap", type=int, default=100)
    ap.add_argument("--dataset", default="mnist"); ap.add_argument("--attempts", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    name = "exp09_pca_%s_cap%d" % (a.dataset, a.cap)
    tee = Tee(os.path.join(LOGS, name + ".log")); print("=== %s ===" % name, provenance(), vars(a))
    dims = [int(x) or None for x in a.dims.split(",")]
    jobs = [(s, dm, a.cap, a.dataset, a.attempts) for dm in dims for s in range(a.seed_start, a.seed_start + a.seeds)]
    rows = []; t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_job, jobs):
            rows += r
            print("  dim %d seed %d done (%.0fs): " % (r[0]["dim"], r[0]["seed"], time.time() - t0) +
                  " | ".join("%s %.4f" % (x["method"], x["test_acc"]) for x in r), flush=True)
            write_csv(rows, os.path.join(RESULTS, name + "_runs.csv"))          # partial save after every job
    write_csv(rows, os.path.join(RESULTS, name + "_runs.csv"))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    print("\n--- test accuracy % (mean over seeds) by PCA dimension ---")
    print("%-16s" % "method" + "".join("%9s" % ("d=%d" % dm) for dm in sorted(set(r["dim"] for r in rows))))
    summary = {}
    for m in methods:
        line = "%-16s" % m
        for dm in sorted(set(r["dim"] for r in rows)):
            v = [r["test_acc"] for r in rows if r["method"] == m and r["dim"] == dm]
            summary.setdefault(m, {})[str(dm)] = dict(mean=float(np.mean(v)) * 100, sd=float(np.std(v, ddof=1)) * 100 if len(v) > 1 else 0.0,
                                                      wall=float(np.mean([r["wall"] for r in rows if r["method"] == m and r["dim"] == dm])))
            line += "%9.2f" % (np.mean(v) * 100)
        print(line)
    print("\nwall s per model by dimension:")
    for m in ("GLVQ-20", "Evo-v2"):
        print("%-16s" % m + "".join("%9.0f" % summary[m][str(dm)]["wall"] for dm in sorted(set(r["dim"] for r in rows))))
    write_json(dict(provenance=provenance(), args=vars(a), summary=summary), os.path.join(RESULTS, name + "_summary.json"))
    print("total %.0fs" % (time.time() - t0)); tee.close()


if __name__ == "__main__":
    main()
