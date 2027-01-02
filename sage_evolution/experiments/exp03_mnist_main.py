"""MNIST main comparison (offline / i.i.d. protocol).

Data: official 60k/10k split; 10k validation carved out of the 60k training
images (stratified, per seed); PCA-64 fit on the remaining 50k training images
only. The test set is used once per trained model, never for selection.

Methods (all bounded to the same number of prototype slots):
  SAGE            SAGE-pc online write, theta=0.6, eta=0.3 (original mechanism)
  NCM-multi       online per-class k-means (the repo's storage-matched baseline)
  KMeans          per-class batch k-means
  LVQ1 / GLVQ     from the SAGE init; epochs=3, lr0 picked on VAL from a grid
  SAGE+Rand       random-mutation control (attract, alpha=0.3, val selection)
  SAGE+EDDN(a)    error-driven attract mutations, alpha in the sweep
  SAGE+EDDN-nosel accept every error-driven mutation (no rollback)
  SAGE+Struct     all 7 operators incl. split / merge / redistribute, 1 candidate
  SAGE+Full       all operators, 4 competing candidates, per-class no-regression
                  constraint (delta=0) on the selection set
  KMeans+Full     same evolution started from the k-means memory (init ablation)
Evolution budget: N_ATTEMPTS attempts for every evolutionary variant.

Outputs: results/exp03_mnist_main_runs.csv (one row per seed x capacity x method),
results/exp03_mnist_main_preds_<cap>.npz (test predictions for McNemar),
results/exp03_mnist_main_summary.json.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, time, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import *
from sage_evolution import data, memory as M, evolution as E, metrics, stats

ALPHAS = (0.05, 0.10, 0.20, 0.30, 0.50)
LR_GRID = (0.01, 0.03, 0.1)
EPOCHS = 3
N_ATTEMPTS = 2000


def fit_lvq(kind, base, Xtr, ytr, Xva, yva, seed):
    """Pick lr0 on the validation set (never test)."""
    best = None
    for lr in LR_GRID:
        mem = base.copy(); t = time.time()
        (M.lvq1_train if kind == "LVQ1" else M.glvq_train)(mem, Xtr, ytr, epochs=EPOCHS,
                                                            lr0=lr, seed=seed)
        wall = time.time() - t
        va = metrics.evaluate(mem, Xva, yva)["acc"]
        if best is None or va > best[0]:
            best = (va, mem, lr, wall)
    return best[1], dict(lr0=best[2], wall=best[3] * len(LR_GRID),
                         dots=EPOCHS * len(ytr) * base.capacity * len(LR_GRID))


def run_seed(args):
    seed, cap, dataset, n_attempts = args
    D = data.load_split(dataset, dim=64, n_val=10000, seed=seed)
    K = D["n_classes"]
    Xtr, ytr, Xva, yva, Xte, yte = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    rng = np.random.default_rng(seed); p = rng.permutation(len(ytr))
    Xtr, ytr = Xtr[p], ytr[p]                        # online writers see this order
    rows = []; preds = {}

    def record(name, mem, extra=None, wall=None, dots=None):
        r = metrics.evaluate(mem, Xte, yte); v = metrics.evaluate(mem, Xva, yva)
        row = dict(seed=seed, capacity=cap, method=name, test_acc=r["acc"],
                   test_f1=r["macro_f1"], val_acc=v["acc"], latency_us=r["latency_us"],
                   bytes=mem.bytes(), used=mem.n_used(), wall=wall, dots=dots)
        for c, a in enumerate(r["per_class"]):
            row["acc_c%d" % c] = a
        if extra:
            row.update({k: v for k, v in extra.items() if not isinstance(v, (dict, list))})
            if "alloc" in extra: row["alloc"] = " ".join(map(str, extra["alloc"]))
        rows.append(row); preds[name] = r["pred"].astype(np.int8)

    t = time.time(); sage = M.make_memory("sage", Xtr, ytr, 64, cap, K, seed=seed)
    record("SAGE", sage, wall=time.time() - t, dots=len(ytr) * cap // 10)
    t = time.time(); m = M.make_memory("ncm_multi", Xtr, ytr, 64, cap, K, seed=seed)
    record("NCM-multi", m, wall=time.time() - t, dots=len(ytr) * cap // 10)
    t = time.time(); km = M.make_memory("kmeans", Xtr, ytr, 64, cap, K, seed=seed)
    record("KMeans", km, wall=time.time() - t)
    for kind in ("LVQ1", "GLVQ"):
        m, info = fit_lvq(kind, sage, Xtr, ytr, Xva, yva, seed)
        record(kind, m, extra=dict(lr0=info["lr0"]), wall=info["wall"], dots=info["dots"])

    def evo(name, base, **kw):
        mem = base.copy(); t = time.time()
        mem, ev = E.evolve(mem, Xtr, ytr, Xva, yva, n_attempts, seed=seed, **kw)
        s = ev.summary()
        record(name, mem, extra=dict(accept_rate=s["accept_rate"], alloc=s["alloc"]),
               wall=time.time() - t, dots=s["dots"])

    evo("SAGE+Rand", sage, ops=("attract",), alpha=0.3, directed=False)
    for a in ALPHAS:
        evo("SAGE+EDDN(a=%.2f)" % a, sage, ops=("attract",), alpha=a)
    evo("SAGE+EDDN-nosel", sage, ops=("attract",), alpha=0.3, select_mode="neutral")
    evo("SAGE+Struct", sage, ops=E.ALL_OPS, alpha=0.3)
    evo("SAGE+Full", sage, ops=E.ALL_OPS, alpha=0.3, n_candidates=4,
        protect=range(K), delta=0.0)
    evo("KMeans+Full", km, ops=E.ALL_OPS, alpha=0.3, n_candidates=4,
        protect=range(K), delta=0.0)
    return rows, preds, yte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--caps", type=str, default="100,200,500")
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--attempts", type=int, default=N_ATTEMPTS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    name = "exp03_%s_main%s" % (a.dataset, a.tag)
    tee = Tee(os.path.join(LOGS, name + ".log"))
    print("=== %s ===" % name, provenance(), vars(a))
    caps = [int(c) for c in a.caps.split(",")]
    jobs = [(s, c, a.dataset, a.attempts) for c in caps for s in range(a.seeds)]
    rows = []; preds_by_cap = {c: {} for c in caps}; ytes = {}
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for (s, c, _, _), (r, p, yte) in zip(jobs, ex.map(run_seed, jobs)):
            rows += r
            for k, v in p.items():
                preds_by_cap[c].setdefault(k, []).append(v)
            ytes.setdefault(c, []).append(yte.astype(np.int8))
            print("  done seed %d cap %d (%.0fs elapsed): " % (s, c, time.time() - t0) +
                  " | ".join("%s %.4f" % (x["method"], x["test_acc"]) for x in r
                             if x["method"] in ("SAGE", "KMeans", "LVQ1", "SAGE+EDDN(a=0.30)", "SAGE+Full")),
                  flush=True)
    write_csv(rows, os.path.join(RESULTS, name + "_runs.csv"))
    for c in caps:
        np.savez_compressed(os.path.join(RESULTS, "%s_preds_%d.npz" % (name, c)),
                            yte=np.array(ytes[c]), **{k: np.array(v) for k, v in preds_by_cap[c].items()})
    # ---- summary: mean / CI per method, paired tests vs KMeans and vs SAGE --------
    summary = {}
    methods = []
    for r in rows:
        if r["method"] not in methods: methods.append(r["method"])
    for c in caps:
        summary[c] = {}
        get = lambda m, k: np.array([r[k] for r in rows if r["capacity"] == c and r["method"] == m])
        print("\n--- capacity %d (n=%d seeds) ---" % (c, a.seeds))
        print("%-20s %8s %8s %8s %8s %9s %9s %8s %8s" % ("method", "test%", "sd", "ci_lo", "ci_hi", "vsKM pp", "p(wilc)", "val%", "acc_rt"))
        for m in methods:
            acc = get(m, "test_acc") * 100; va = get(m, "val_acc") * 100
            mean, sd, lo, hi = stats.mean_ci(acc)
            vs_km = stats.paired_summary(acc, get("KMeans", "test_acc") * 100)
            vs_sage = stats.paired_summary(acc, get("SAGE", "test_acc") * 100)
            ar = [r.get("accept_rate") for r in rows if r["capacity"] == c and r["method"] == m]
            ar = float(np.mean([x for x in ar if x is not None])) if any(x is not None for x in ar) else None
            summary[c][m] = dict(test_mean=mean, test_sd=sd, ci=[lo, hi], val_mean=float(va.mean()),
                                 f1_mean=float(get(m, "test_f1").mean() * 100),
                                 wall=float(np.mean([r["wall"] or 0 for r in rows if r["capacity"] == c and r["method"] == m])),
                                 dots=float(np.mean([r["dots"] or 0 for r in rows if r["capacity"] == c and r["method"] == m])),
                                 accept_rate=ar, vs_kmeans=vs_km, vs_sage=vs_sage)
            print("%-20s %8.2f %8.2f %8.2f %8.2f %+9.2f %9.3f %8.2f %8s" % (
                m, mean, sd, lo, hi, vs_km["diff"], vs_km["wilcoxon_p"], va.mean(),
                "%.2f" % ar if ar is not None else "-"))
    write_json(dict(provenance=provenance(), args=vars(a), summary=summary),
               os.path.join(RESULTS, name + "_summary.json"))
    print("total %.0fs" % (time.time() - t0))
    tee.close()


if __name__ == "__main__":
    main()
