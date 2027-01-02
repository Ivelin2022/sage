"""Second-generation operators (developed after the CIFAR-10 negative result):

  attract_repel_adaptive : LVQ2.1 pair step with a log-uniform step size in [0.05, 1];
                           selection among candidates chooses the step (ES-style).
  batch_pair             : ALL errors of the current pool move their nearest-correct
                           prototype and wrong winner at once (mean direction per
                           prototype, step alpha * 2^U(-2,1)); one mutation = one batch
                           error-directed LVQ2.1 step, accepted or rejected as a whole.

Compared on fresh seeds (100+) at equal budget against the first-generation recipe
(all 7 operators, 4 candidates, training-set selection) and GLVQ-20:
  KMeans | GLVQ-20 | KMeans+GLVQ-20 | Evo-v1 | Evo-v2 | Evo-v2-random | KMeans+Evo-v2 |
  GLVQ-20+Evo-v2 | Evo-v2 (500 attempts)
Budget curves (sel/val/test every 100 attempts) are stored for Evo-v1 and Evo-v2.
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


def run_seed(args):
    seed, cap, dataset, attempts = args
    D = data.load_split(dataset, dim=64, n_val=10000, seed=seed); K = D["n_classes"]
    Xtr, ytr, Xva, yva, Xte, yte = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    rng = np.random.default_rng(seed); p = rng.permutation(len(ytr)); Xtr, ytr = Xtr[p], ytr[p]
    rows, preds, curves = [], {}, []

    def rec(name, mem, wall, extra=None):
        r = metrics.evaluate(mem, Xte, yte); v = metrics.evaluate(mem, Xva, yva)
        row = dict(seed=seed, capacity=cap, dataset=dataset, method=name, test_acc=r["acc"], test_f1=r["macro_f1"],
                   val_acc=v["acc"], wall=wall, bytes=mem.bytes())
        for c, a in enumerate(r["per_class"]): row["acc_c%d" % c] = a
        if extra: row.update(extra)
        rows.append(row); preds[name] = r["pred"].astype(np.int8)

    sage = M.make_memory("sage", Xtr, ytr, 64, cap, K, seed=seed)
    t = time.time(); km = M.make_memory("kmeans", Xtr, ytr, 64, cap, K, seed=seed); rec("KMeans", km, time.time() - t)
    rec("SAGE", sage, 0.0)
    t = time.time(); g, lr = glvq_best(sage, Xtr, ytr, Xva, yva, 20, seed); rec("GLVQ-20", g, time.time() - t, dict(lr0=lr))
    t = time.time(); gk, lr = glvq_best(km, Xtr, ytr, Xva, yva, 20, seed); rec("KMeans+GLVQ-20", gk, time.time() - t, dict(lr0=lr))

    def evo(name, base, ops, directed=True, n=attempts, curve=False):
        mem = base.copy(); t0 = time.time()
        ev = E.Evolver(mem, Xtr, ytr, Xtr, ytr, ops=ops, alpha=0.3, n_candidates=4, directed=directed, seed=seed)
        mon = None
        if curve:
            def mon(ev, i, name=name, t0=t0):
                curves.append(dict(seed=seed, dataset=dataset, capacity=cap, method=name, attempt=i, sel_acc=float(ev.fit[0]),
                                   val_acc=metrics.evaluate(ev.mem, Xva, yva)["acc"],
                                   test_acc=metrics.evaluate(ev.mem, Xte, yte)["acc"], accepted=ev.n_accept, wall=time.time() - t0))
        ev.run(n, monitor=mon, monitor_every=100)
        s = ev.summary()
        rec(name, mem, time.time() - t0, dict(accept_rate=s["accept_rate"], dots=s["dots"],
                                              accepted_ops=" ".join("%s:%d" % kv for kv in s["accepted_ops"].items())))
    evo("Evo-v1", sage, E.ALL_OPS, curve=True)
    evo("Evo-v2", sage, V2_OPS, curve=True)
    evo("Evo-v2-random", sage, V2_OPS, directed=False)
    evo("Evo-v2-500", sage, V2_OPS, n=500)
    evo("KMeans+Evo-v2", km, V2_OPS)
    evo("GLVQ-20+Evo-v2", g, V2_OPS)
    return rows, preds, yte.astype(np.int8), curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--seed_start", type=int, default=100)
    ap.add_argument("--cap", type=int, default=100); ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--attempts", type=int, default=2000); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    name = "exp10_opsv2_%s_cap%d" % (a.dataset, a.cap)
    tee = Tee(os.path.join(LOGS, name + ".log")); print("=== %s ===" % name, provenance(), vars(a))
    jobs = [(s, a.cap, a.dataset, a.attempts) for s in range(a.seed_start, a.seed_start + a.seeds)]
    rows, preds, ytes, curves = [], {}, [], []; t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for r, p, yte, c in ex.map(run_seed, jobs):
            rows += r; ytes.append(yte); curves += c
            for k, v in p.items(): preds.setdefault(k, []).append(v)
            print("  seed %d done (%.0fs): " % (r[0]["seed"], time.time() - t0) +
                  " | ".join("%s %.4f" % (x["method"], x["test_acc"]) for x in r), flush=True)
            write_csv(rows, os.path.join(RESULTS, name + "_runs.csv"))          # partial save after every seed
            write_csv(curves, os.path.join(RESULTS, name + "_curves.csv"))
    write_csv(rows, os.path.join(RESULTS, name + "_runs.csv")); write_csv(curves, os.path.join(RESULTS, name + "_curves.csv"))
    np.savez_compressed(os.path.join(RESULTS, name + "_preds.npz"), yte=np.array(ytes), **{k: np.array(v) for k, v in preds.items()})
    methods = list(dict.fromkeys(r["method"] for r in rows))
    get = lambda m, k: np.array([r[k] for r in rows if r["method"] == m], float)
    km = get("KMeans", "test_acc") * 100; g = get("GLVQ-20", "test_acc") * 100
    from scipy.stats import binomtest
    z = dict(yte=np.array(ytes), **{k: np.array(v) for k, v in preds.items()})
    print("\n%-16s %7s %6s %9s %7s %9s %7s %7s %6s" % ("method", "test%", "sd", "vsKM pp", "W/L", "vsGLVQ pp", "W/L", "val%", "wall"))
    summary = {}
    for m in methods:
        te = get(m, "test_acc") * 100; mean, sd, lo, hi = stats.mean_ci(te)
        pk = stats.paired_summary(te, km); pg = stats.paired_summary(te, g)
        res = [stats.mcnemar(z[m][i], z["GLVQ-20"][i], z["yte"][i]) for i in range(len(ytes))]
        B = sum(r["b"] for r in res); Cc = sum(r["c"] for r in res)
        pooled = binomtest(min(B, Cc), B + Cc, 0.5).pvalue if B + Cc else 1.0
        summary[m] = dict(test_mean=mean, test_sd=sd, ci=[lo, hi], val_mean=float(get(m, "val_acc").mean() * 100),
                          vs_kmeans=pk, vs_glvq=pg, mcnemar_vs_glvq_pooled=dict(b=B, c=Cc, p=pooled), wall=float(get(m, "wall").mean()))
        print("%-16s %7.2f %6.2f %+9.2f %3d/%-3d %+9.2f %3d/%-3d %7.2f %6.0f   McNemar vs GLVQ b=%d c=%d p=%.2g" % (
            m, mean, sd, pk["diff"], pk["wins"], pk["losses"], pg["diff"], pg["wins"], pg["losses"],
            get(m, "val_acc").mean() * 100, get(m, "wall").mean(), B, Cc, pooled))
    if curves:
        print("\n--- budget curves (mean test acc %): attempt -> Evo-v1 / Evo-v2 ---")
        for i in sorted(set(c["attempt"] for c in curves)):
            v1 = [c["test_acc"] for c in curves if c["attempt"] == i and c["method"] == "Evo-v1"]
            v2 = [c["test_acc"] for c in curves if c["attempt"] == i and c["method"] == "Evo-v2"]
            print("  %5d  %.2f / %.2f" % (i, np.mean(v1) * 100, np.mean(v2) * 100))
    write_json(dict(provenance=provenance(), args=vars(a), summary=summary), os.path.join(RESULTS, name + "_summary.json"))
    print("total %.0fs" % (time.time() - t0)); tee.close()


if __name__ == "__main__":
    main()
