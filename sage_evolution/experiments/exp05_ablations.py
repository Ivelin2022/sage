"""Ablations and mechanism development (MNIST, capacity 100, offline protocol).

Each variant is one change from the reference configuration
  REF = SAGE init, error-directed 'attract' (alpha 0.3), 1 candidate, selection
        on the 10k validation split, accept iff val accuracy improves (ties by
        margin), 2000 attempts.
Groups:
  selection set   : val10k (REF) | train50k | train50k + confirm on val | val + min_gain
  directedness    : directed (REF) | random sample+slot | accept-all (no rollback)
  fitness         : acc+margin (REF) | strict acc | GLVQ surrogate | balanced
  operators       : attract (REF) | attract_centroid | all 7 | all but redistribute |
                    attract+repel only | struct only
  candidates      : 1 (REF) | 4 | 8           (all operators)
  utility         : batch (REF) | lifetime    (all operators)
  initialisation  : SAGE (REF) | NCM-multi | KMeans   (attract, and all-ops x4)
  alpha           : 0.05 .. 0.5 for the centroid operator
  budget curve    : val and test accuracy every 250 attempts up to 8000 (REF and
                    train-selection), to measure the selection-set overfit.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import *
from sage_evolution import data, memory as M, evolution as E, metrics, stats

CAP = 100; N_ATTEMPTS = 2000

VARIANTS = {
    # name: (init, sel, kwargs)
    "REF (sage, attract, val-sel)": ("sage", "val", dict(ops=("attract",))),
    "sel=train50k": ("sage", "train", dict(ops=("attract",))),
    "sel=train50k+confirm(val)": ("sage", "train+confirm", dict(ops=("attract",))),
    "sel=val, min_gain=0.1pp": ("sage", "val", dict(ops=("attract",), min_gain=0.001)),
    "random sample+slot": ("sage", "val", dict(ops=("attract",), directed=False)),
    "accept-all (no rollback)": ("sage", "val", dict(ops=("attract",), select_mode="neutral")),
    "fitness=strict acc": ("sage", "val", dict(ops=("attract",), select_mode="strict_acc")),
    "fitness=GLVQ surrogate": ("sage", "val", dict(ops=("attract",), fitness="glvq")),
    "fitness=balanced acc": ("sage", "val", dict(ops=("attract",), fitness="balanced")),
    "op=attract_centroid": ("sage", "val", dict(ops=("attract_centroid",))),
    "op=attract+repel": ("sage", "val", dict(ops=("attract", "repel"))),
    "op=struct only": ("sage", "val", dict(ops=E.STRUCT_OPS)),
    "op=all 7": ("sage", "val", dict(ops=E.ALL_OPS)),
    "op=all but redistribute": ("sage", "val", dict(ops=tuple(o for o in E.ALL_OPS if o != "redistribute"))),
    "op=all 7, 4 candidates": ("sage", "val", dict(ops=E.ALL_OPS, n_candidates=4)),
    "op=all 7, 8 candidates": ("sage", "val", dict(ops=E.ALL_OPS, n_candidates=8)),
    "op=all 7, util=lifetime": ("sage", "val", dict(ops=E.ALL_OPS, util_mode="lifetime")),
    "init=ncm_multi, attract": ("ncm_multi", "val", dict(ops=("attract",))),
    "init=kmeans, attract": ("kmeans", "val", dict(ops=("attract",))),
    "init=kmeans, all 7 x4": ("kmeans", "val", dict(ops=E.ALL_OPS, n_candidates=4)),
    "init=kmeans, all 7 x4, sel=train": ("kmeans", "train", dict(ops=E.ALL_OPS, n_candidates=4)),
    "init=kmeans, centroid, sel=train": ("kmeans", "train", dict(ops=("attract_centroid",))),
    "op=all 7 x4, sel=train": ("sage", "train", dict(ops=E.ALL_OPS, n_candidates=4)),
    "op=all 7 x4, sel=train+confirm(val)": ("sage", "train+confirm", dict(ops=E.ALL_OPS, n_candidates=4)),
    "op=all but redistribute x4, sel=train": ("sage", "train", dict(ops=tuple(o for o in E.ALL_OPS if o != "redistribute"), n_candidates=4)),
    "op=all 7 x4, sel=train, util=lifetime": ("sage", "train", dict(ops=E.ALL_OPS, n_candidates=4, util_mode="lifetime")),
    "op=all 7 x4, sel=train, random": ("sage", "train", dict(ops=E.ALL_OPS, n_candidates=4, directed=False)),
}
LVQ_EXTRA = {"LVQ1 20 epochs": ("sage", M.lvq1_train), "GLVQ 20 epochs": ("sage", M.glvq_train),
             "KMeans+LVQ1 20 epochs": ("kmeans", M.lvq1_train), "KMeans+GLVQ 20 epochs": ("kmeans", M.glvq_train)}
for a in (0.05, 0.1, 0.2, 0.5):
    VARIANTS["op=attract_centroid a=%.2f" % a] = ("sage", "val", dict(ops=("attract_centroid",), alpha=a))


def run_seed(args):
    seed, n_attempts, curve = args
    D = data.load_split("mnist", seed=seed)
    Xtr, ytr, Xva, yva, Xte, yte = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    rng = np.random.default_rng(seed); p = rng.permutation(len(ytr)); Xtr, ytr = Xtr[p], ytr[p]
    inits = {k: M.make_memory(k, Xtr, ytr, 64, CAP, 10, seed=seed) for k in ("sage", "ncm_multi", "kmeans")}
    rows = []
    for k, m in inits.items():
        rows.append(dict(seed=seed, variant="init only: " + k, test_acc=metrics.evaluate(m, Xte, yte)["acc"],
                         val_acc=metrics.evaluate(m, Xva, yva)["acc"]))
    for name, (init, fn) in LVQ_EXTRA.items():          # budget-matched LVQ baselines, lr picked on val
        best = None
        for lr in (0.01, 0.03, 0.1):
            m = inits[init].copy(); t = time.time(); fn(m, Xtr, ytr, epochs=20, lr0=lr, seed=seed); w = time.time() - t
            va = metrics.evaluate(m, Xva, yva)["acc"]
            if best is None or va > best[0]: best = (va, m, lr, w)
        rows.append(dict(seed=seed, variant=name, test_acc=metrics.evaluate(best[1], Xte, yte)["acc"], val_acc=best[0],
                         wall=best[3] * 3, dots=20 * len(ytr) * CAP * 3, lr0=best[2]))
    for name, (init, sel, kw) in VARIANTS.items():
        kw = dict(alpha=0.3, **kw) if "alpha" not in kw else dict(kw)
        if sel == "val":
            Xs, ys, extra = Xva, yva, {}
        elif sel == "train":
            Xs, ys, extra = Xtr, ytr, {}
        else:
            Xs, ys, extra = Xtr, ytr, dict(Xconf=Xva, yconf=yva)
        mem = inits[init].copy(); t = time.time()
        mem, ev = E.evolve(mem, Xtr, ytr, Xs, ys, n_attempts, seed=seed, **kw, **extra)
        s = ev.summary()
        rows.append(dict(seed=seed, variant=name, test_acc=metrics.evaluate(mem, Xte, yte)["acc"],
                         val_acc=metrics.evaluate(mem, Xva, yva)["acc"], sel_acc=s["sel_acc"],
                         accept_rate=s["accept_rate"], wall=time.time() - t, dots=s["dots"],
                         alloc=" ".join(map(str, s["alloc"]))))
    curves = []
    if curve:
        for sel in ("val", "train"):
            Xs, ys = (Xva, yva) if sel == "val" else (Xtr, ytr)
            mem = inits["sage"].copy()
            ev = E.Evolver(mem, Xtr, ytr, Xs, ys, ops=("attract",), alpha=0.3, seed=seed)
            def mon(ev, i, sel=sel):
                curves.append(dict(seed=seed, sel=sel, attempt=i, sel_acc=float(ev.fit[0]),
                                   val_acc=metrics.evaluate(ev.mem, Xva, yva)["acc"],
                                   test_acc=metrics.evaluate(ev.mem, Xte, yte)["acc"],
                                   accepted=ev.n_accept))
            ev.run(8000, monitor=mon, monitor_every=250)
    return rows, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--attempts", type=int, default=N_ATTEMPTS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--curve_seeds", type=int, default=3)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    name = "exp05_ablations" + a.tag
    tee = Tee(os.path.join(LOGS, name + ".log")); print("=== %s ===" % name, provenance(), vars(a))
    rows = []; curves = []; t0 = time.time()
    jobs = [(s, a.attempts, s < a.curve_seeds) for s in range(a.seed_start, a.seed_start + a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        for r, c in ex.map(run_seed, jobs):
            rows += r; curves += c; print("  seed done (%.0fs)" % (time.time() - t0), flush=True)
    write_csv(rows, os.path.join(RESULTS, name + "_runs.csv"))
    write_csv(curves, os.path.join(RESULTS, name + "_curves.csv"))
    variants = []
    for r in rows:
        if r["variant"] not in variants: variants.append(r["variant"])
    get = lambda v, k: np.array([r[k] for r in rows if r["variant"] == v and r.get(k) is not None], float)
    ref = get("REF (sage, attract, val-sel)", "test_acc") * 100
    km = get("init only: kmeans", "test_acc") * 100
    print("\n%-36s %7s %6s %7s %8s %8s %8s %6s %6s" % ("variant", "test%", "sd", "val%", "vsREF", "p", "vsKM", "accpt", "wall"))
    summary = {}
    for v in variants:
        te = get(v, "test_acc") * 100; va = get(v, "val_acc") * 100
        ps = stats.paired_summary(te, ref) if len(te) == len(ref) else None
        pk = stats.paired_summary(te, km) if len(te) == len(km) else None
        ar = get(v, "accept_rate"); wl = get(v, "wall")
        summary[v] = dict(test_mean=float(te.mean()), test_sd=float(te.std(ddof=1)) if len(te) > 1 else 0,
                          val_mean=float(va.mean()), vs_ref=ps, vs_kmeans=pk,
                          accept_rate=float(ar.mean()) if ar.size else None, wall=float(wl.mean()) if wl.size else None)
        print("%-36s %7.2f %6.2f %7.2f %+8.2f %8.3f %+8.2f %6s %6s" % (
            v, te.mean(), summary[v]["test_sd"], va.mean(), ps["diff"] if ps else 0, ps["wilcoxon_p"] if ps else 1,
            pk["diff"] if pk else 0, "%.2f" % ar.mean() if ar.size else "-", "%.0f" % wl.mean() if wl.size else "-"))
    if curves:
        print("\n--- budget curve (mean over %d seeds): attempt, sel=val: val/test ; sel=train: val/test ---" % a.curve_seeds)
        for i in sorted(set(c["attempt"] for c in curves)):
            line = "%6d" % i
            for sel in ("val", "train"):
                cs = [c for c in curves if c["attempt"] == i and c["sel"] == sel]
                line += "   %s: val %.2f test %.2f" % (sel, np.mean([c["val_acc"] for c in cs]) * 100,
                                                        np.mean([c["test_acc"] for c in cs]) * 100)
            print(line)
    write_json(dict(provenance=provenance(), args=vars(a), summary=summary), os.path.join(RESULTS, name + "_summary.json"))
    print("total %.0fs" % (time.time() - t0)); tee.close()


if __name__ == "__main__":
    main()
