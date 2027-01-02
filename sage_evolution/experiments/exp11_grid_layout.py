"""Can an EVOLVED address layout rescue SAGE-grid (the 3-D Fibonacci-addressed
variant that collapses in the repository benchmark)?

Protocol: the repository's MNIST protocol (2000 train + 400 test per class, PCA-64
fitted on train, seed-dependent split), 100 slots, 10 classes. Arms (layout -> how the
grid is addressed; the write rule is the repository's, unchanged):
  random proj        : Gaussian P (the repository's SAGE-grid)
  PCA-3 proj         : the top-3 principal directions as P (no labels)
  evolved proj       : (1+4)-ES over P, fitness = training accuracy of the rewritten grid
  evolved positions  : same over the 100 slot positions on the sphere (P random)
  evolved both       : P and positions
Each layout is evaluated (a) offline (whole shuffled training stream) and (b)
class-incrementally (5 tasks x 2 classes, fixed layout designed on the offline stream
= an oracle-designed layout, the most favourable case), plus (c) a per-task evolved
layout that only ever sees the current task's data (honest incremental). Reference
rows: SAGE-pc (embedding-addressed) and per-class k-means on the same data. Cell
purity (fraction of a slot's writes that carry its final label) is reported as the
diagnostic of collisions.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.decomposition import PCA
from common import *
from sage_evolution import data, grid as G, memory as M, metrics, stats

N_SLOTS = 100; K = 10; PER_TASK = 2


def purity(g, X, y):
    J = g.address(X); pur = []
    for j in np.where(g.used)[0]:
        yy = y[J == j]
        if len(yy): pur.append(np.mean(yy == g.label[j]))
    return float(np.mean(pur)) if pur else float("nan")


def run_seed(args):
    seed, gens = args
    Xtr, Xte, ytr, yte, dim = data.load_sage_original("mnist", seed=seed)
    rng = np.random.default_rng(seed); p = rng.permutation(len(ytr)); Xtr, ytr = Xtr[p], ytr[p]
    order = list(rng.permutation(K)); tasks = [order[i:i + PER_TASK] for i in range(0, K, PER_TASK)]
    rows = []; curves = []

    def rec(name, protocol, g, wall, extra=None):
        pred = g.predict(Xte)
        row = dict(seed=seed, method=name, protocol=protocol, test_acc=float(np.mean(pred == yte)),
                   train_acc=float(np.mean(g.predict(Xtr) == ytr)), used=int(g.used.sum()), wall=wall,
                   purity=purity(g, Xtr, ytr) if isinstance(g, G.GridMemory) else float("nan"))
        if protocol == "incremental":
            m0 = np.isin(yte, tasks[0]); row["first_task_acc"] = float(np.mean(pred[m0] == yte[m0]))
        if extra: row.update(extra)
        rows.append(row)

    def incremental(make):
        g = make()
        for task in tasks:
            m = np.isin(ytr, task); g.write_fast(Xtr[m], ytr[m])
        return g

    # references
    t = time.time(); sage = M.make_memory("sage", Xtr, ytr, dim, N_SLOTS, K, seed=seed); rec("SAGE-pc", "offline", sage, time.time() - t)
    t = time.time(); km = M.make_memory("kmeans", Xtr, ytr, dim, N_SLOTS, K, seed=seed); rec("KMeans", "offline", km, time.time() - t)
    spc = M.PrototypeMemory(dim, N_SLOTS, K)
    for task in tasks:
        m = np.isin(ytr, task); M.sage_pc_write(spc, Xtr[m], ytr[m])
    rec("SAGE-pc", "incremental", spc, 0.0)
    # layouts
    P_rand = np.random.default_rng(seed).standard_normal((dim, 3))
    P_pca = PCA(3, random_state=seed).fit(Xtr).components_.T
    layouts = {"grid random proj": (P_rand, None, 0.0), "grid PCA-3 proj": (P_pca, None, 0.0)}
    for what in ("proj", "pos", "both"):
        t = time.time()
        def mon(gen, fit, P, pos, what=what):
            curves.append(dict(seed=seed, what=what, gen=gen, train_acc=fit,
                               test_acc=float(np.mean(G.GridMemory(dim, N_SLOTS, P, pos).write_fast(Xtr, ytr).predict(Xte) == yte))))
        P, pos, fit, hist, n_acc = G.evolve_layout(Xtr, ytr, dim, N_SLOTS, K, seed=seed, generations=gens, what=what, monitor=mon)
        layouts["grid evolved %s" % what] = (P, pos, time.time() - t)
    for name, (P, pos, wall) in layouts.items():
        rec(name, "offline", G.GridMemory(dim, N_SLOTS, P, pos).write_fast(Xtr, ytr), wall)
        rec(name, "incremental", incremental(lambda: G.GridMemory(dim, N_SLOTS, P, pos)), wall)
    # honest incremental: layout evolved per task on the current task only, memory kept
    t = time.time(); g = G.GridMemory(dim, N_SLOTS, P_rand.copy()); P = P_rand.copy()
    for task in tasks:
        m = np.isin(ytr, task)
        P, pos, fit, hist, n_acc = G.evolve_layout(Xtr[m], ytr[m], dim, N_SLOTS, K, seed=seed, generations=gens // 5, what="proj", init_proj=P)
        g.proj = P; g.write_fast(Xtr[m], ytr[m])
    rec("grid evolved proj (per task)", "incremental", g, time.time() - t)
    return rows, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--seed_start", type=int, default=100)
    ap.add_argument("--gens", type=int, default=500); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    name = "exp11_grid_layout"
    tee = Tee(os.path.join(LOGS, name + ".log")); print("=== %s ===" % name, provenance(), vars(a))
    jobs = [(s, a.gens) for s in range(a.seed_start, a.seed_start + a.seeds)]
    rows, curves = [], []; t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for r, c in ex.map(run_seed, jobs):
            rows += r; curves += c; print("  seed %d done (%.0fs)" % (r[0]["seed"], time.time() - t0), flush=True)
    write_csv(rows, os.path.join(RESULTS, name + "_runs.csv")); write_csv(curves, os.path.join(RESULTS, name + "_curves.csv"))
    summary = {}
    for proto in ("offline", "incremental"):
        print("\n--- %s (n=%d seeds): test %% mean (sd) | train %% | purity | first-task %% ---" % (proto, a.seeds))
        for m in dict.fromkeys(r["method"] for r in rows if r["protocol"] == proto):
            rr = [r for r in rows if r["method"] == m and r["protocol"] == proto]
            te = np.array([r["test_acc"] for r in rr]) * 100
            ft = [r.get("first_task_acc") for r in rr if r.get("first_task_acc") is not None]
            summary["%s|%s" % (proto, m)] = dict(test_mean=float(te.mean()), test_sd=float(te.std(ddof=1)) if len(te) > 1 else 0.0,
                                               train=float(np.mean([r["train_acc"] for r in rr])) * 100,
                                               purity=float(np.nanmean([r["purity"] for r in rr])) * 100,
                                               first_task=float(np.mean(ft)) * 100 if ft else None,
                                               wall=float(np.mean([r["wall"] for r in rr])))
            s = summary["%s|%s" % (proto, m)]
            print("  %-30s %6.2f (%.2f) | %6.2f | %6.1f | %s | %.0fs" % (m, s["test_mean"], s["test_sd"], s["train"], s["purity"],
                  "%6.2f" % s["first_task"] if s["first_task"] is not None else "   -  ", s["wall"]))
    if curves:
        print("\n--- layout evolution curves (mean train / test %%): generation -> proj | pos | both ---")
        for gen in sorted(set(c["gen"] for c in curves)):
            line = "  %4d " % gen
            for what in ("proj", "pos", "both"):
                cs = [c for c in curves if c["gen"] == gen and c["what"] == what]
                line += " %.1f/%.1f" % (np.mean([c["train_acc"] for c in cs]) * 100, np.mean([c["test_acc"] for c in cs]) * 100)
            print(line)
    write_json(dict(provenance=provenance(), args=vars(a), summary=summary), os.path.join(RESULTS, name + "_summary.json"))
    print("total %.0fs" % (time.time() - t0)); tee.close()


if __name__ == "__main__":
    main()
