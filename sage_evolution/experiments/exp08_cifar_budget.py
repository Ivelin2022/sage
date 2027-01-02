"""CIFAR budget study: does the evolutionary post-processor approach GLVQ given more
attempts, and does it add anything on top of a GLVQ-trained memory?

For each seed (fresh seeds 100+) and feature type, at 100 slots:
  GLVQ-20 / GLVQ-50 from the SAGE memory and from the k-means memory (lr on validation)
  Evolution (all 7 operators, 4 candidates, selection on the training set) from
     SAGE, from k-means and from the GLVQ-20 memory, monitored every `every` attempts
     up to `attempts` (val / test / selection accuracy, accepted count, wall).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import *
from sage_evolution import data, memory as M, evolution as E, metrics


def glvq_best(base, Xtr, ytr, Xva, yva, epochs, seed):
    best = None
    for lr in (0.01, 0.03, 0.1):
        m = base.copy(); M.glvq_train(m, Xtr, ytr, epochs=epochs, lr0=lr, seed=seed)
        va = metrics.evaluate(m, Xva, yva)["acc"]
        if best is None or va > best[0]: best = (va, m, lr)
    return best[1], best[2]


def run_job(args):
    seed, dataset, cap, attempts, every = args
    D = data.load_split(dataset, dim=64, n_val=10000, seed=seed); K = D["n_classes"]
    Xtr, ytr, Xva, yva, Xte, yte = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    rng = np.random.default_rng(seed); p = rng.permutation(len(ytr)); Xtr, ytr = Xtr[p], ytr[p]
    rows, curves = [], []
    sage = M.make_memory("sage", Xtr, ytr, 64, cap, K, seed=seed)
    km = M.make_memory("kmeans", Xtr, ytr, 64, cap, K, seed=seed)

    def rec(name, mem, wall, **kw):
        rows.append(dict(seed=seed, dataset=dataset, capacity=cap, method=name, wall=wall,
                         test_acc=metrics.evaluate(mem, Xte, yte)["acc"], val_acc=metrics.evaluate(mem, Xva, yva)["acc"],
                         train_acc=metrics.evaluate(mem, Xtr, ytr)["acc"], **kw))
    rec("SAGE", sage, 0.0); rec("KMeans", km, 0.0)
    refs = {}
    for init, base in (("SAGE", sage), ("KMeans", km)):
        for ep in (20, 50):
            t = time.time(); m, lr = glvq_best(base, Xtr, ytr, Xva, yva, ep, seed)
            rec("%s+GLVQ-%d" % (init, ep), m, time.time() - t, lr0=lr); refs[(init, ep)] = m
    for init, base in (("SAGE", sage), ("KMeans", km), ("SAGE+GLVQ-20", refs[("SAGE", 20)])):
        mem = base.copy(); t0 = time.time()
        ev = E.Evolver(mem, Xtr, ytr, Xtr, ytr, ops=E.ALL_OPS, alpha=0.3, n_candidates=4, directed=True, seed=seed)

        def mon(ev, i, init=init, t0=t0):
            curves.append(dict(seed=seed, dataset=dataset, init=init, attempt=i, sel_acc=float(ev.fit[0]),
                               val_acc=metrics.evaluate(ev.mem, Xva, yva)["acc"],
                               test_acc=metrics.evaluate(ev.mem, Xte, yte)["acc"],
                               accepted=ev.n_accept, wall=time.time() - t0))
        ev.run(attempts, monitor=mon, monitor_every=every)
        rec("%s+Evo-%d" % (init, attempts), ev.mem, time.time() - t0, accept_rate=ev.summary()["accept_rate"])
    return rows, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--seed_start", type=int, default=100)
    ap.add_argument("--datasets", default="cifar10,cifar10_rc"); ap.add_argument("--cap", type=int, default=100)
    ap.add_argument("--attempts", type=int, default=8000); ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    name = "exp08_cifar_budget" + a.tag
    tee = Tee(os.path.join(LOGS, name + ".log")); print("=== %s ===" % name, provenance(), vars(a))
    jobs = [(s, d, a.cap, a.attempts, a.every) for d in a.datasets.split(",") for s in range(a.seed_start, a.seed_start + a.seeds)]
    rows, curves = [], []; t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for r, c in ex.map(run_job, jobs):
            rows += r; curves += c
            print("  %s seed %d done (%.0fs): " % (r[0]["dataset"], r[0]["seed"], time.time() - t0) +
                  " | ".join("%s %.4f" % (x["method"], x["test_acc"]) for x in r), flush=True)
            write_csv(rows, os.path.join(RESULTS, name + "_runs.csv"))          # partial save after every seed
            write_csv(curves, os.path.join(RESULTS, name + "_curves.csv"))
    write_csv(rows, os.path.join(RESULTS, name + "_runs.csv")); write_csv(curves, os.path.join(RESULTS, name + "_curves.csv"))
    print("\n--- test accuracy (mean over seeds) ---")
    for d in a.datasets.split(","):
        print(d)
        for m in dict.fromkeys(r["method"] for r in rows):
            v = [r["test_acc"] for r in rows if r["method"] == m and r["dataset"] == d]
            print("  %-22s %.4f  (val %.4f, wall %.0fs)" % (m, np.mean(v), np.mean([r["val_acc"] for r in rows if r["method"] == m and r["dataset"] == d]),
                                                           np.mean([r["wall"] for r in rows if r["method"] == m and r["dataset"] == d])))
        print("  budget curve (init: attempt -> test/val):")
        for init in ("SAGE", "KMeans", "SAGE+GLVQ-20"):
            line = []
            for i in sorted(set(c["attempt"] for c in curves)):
                cs = [c for c in curves if c["attempt"] == i and c["init"] == init and c["dataset"] == d]
                if cs: line.append("%d:%.3f/%.3f" % (i, np.mean([c["test_acc"] for c in cs]), np.mean([c["val_acc"] for c in cs])))
            print("   ", init, " ".join(line))
    print("total %.0fs" % (time.time() - t0)); tee.close()


if __name__ == "__main__":
    main()
