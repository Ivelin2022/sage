"""Class-incremental MNIST, the SAGE repository protocol extended.

Protocol (identical to experiments/forgetting_benchmark.py in the SAGE repo):
2000 train / 400 test images per class, PCA-64 fit on the 20k training subset,
100 memory slots, 5 tasks x 2 classes, single pass per task; after each task the
model is evaluated on all classes seen so far. We run many random orderings /
data subsamples (one per seed) plus the adversarial ordering 0..9.

Evolution methods get, per task: the task's training data split 90/10 into a
write/error slice and a held-out selection slice. A small buffer of held-out
samples from past classes (BUF_PER_CLASS each) is kept for forgetting
protection; its bytes are counted and a storage-matched k-means with the extra
slots is included. N_ATTEMPTS mutation attempts per task.

  SAGE, NCM-multi, KMeans, KMeans(+buf slots)      bounded prototype baselines
  SGD-MLP, Replay(200)                              neural baselines (torch)
  LVQ1(task)                                        LVQ1 on each task's data
  SAGE+Rand                                         random mutations + selection
  SAGE+EDDN                                         attract a=0.3, no protection
  SAGE+EDDN-frozen                                  old-class slots immutable (zero-buffer protection)
  SAGE+Struct                                       all operators, no protection
  SAGE+Full                                         all operators, 4 candidates, buffer protection delta=0
  SAGE+Full-noprotect                               same without the constraint (ablation)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import *
from sage_evolution import data, memory as M, evolution as E, metrics, stats

CAP = int(os.environ.get("SE_CAP", 100)); PER_TASK = int(os.environ.get("SE_PER_TASK", 2))
N_CLASSES = int(os.environ.get("SE_N_CLASSES", 10))
BUF_PER_CLASS = int(os.environ.get("SE_BUF_PER_CLASS", 5))
DATASET = os.environ.get("SE_DATASET", "mnist")
SEL = os.environ.get("SE_SEL", "holdout")     # 'holdout': selection on the 10% held-out task slice;
                                              # 'train': selection on the 90% write slice (+ buffer)
N_ATTEMPTS = 500
ALPHA = 0.3


def run_one(args):
    seed, adversarial, n_attempts = args
    Xtr, Xte, ytr, yte, dim = data.load_sage_original(DATASET, seed=seed)
    rng = np.random.default_rng(seed)
    order = list(range(N_CLASSES)) if adversarial else list(rng.permutation(N_CLASSES))
    tasks = [order[i:i + PER_TASK] for i in range(0, N_CLASSES, PER_TASK)]
    T = len(tasks)
    from sage_evolution.neural_baselines import SGDHead

    # ---- model zoo -------------------------------------------------------------
    names = ["SAGE", "NCM-multi", "KMeans", "KMeans(+buf)", "SGD-MLP", "Replay", "LVQ1(task)",
             "SAGE+Rand", "SAGE+EDDN", "SAGE+Struct", "SAGE+Struct-frozen",
             "SAGE+Full-noprotect", "SAGE+Full", "SAGE+Full-frozen"]
    if os.environ.get("SE_ANCHOR", "0") == "1":
        # anchor variants: the old-class prototypes themselves (a snapshot taken at the
        # start of each task) serve as a zero-storage pseudo-rehearsal set: a mutation is
        # kept only if every old prototype key is still classified as its own class.
        # v2 = second-generation operators (adaptive pair step + batch pair step).
        names = ["SAGE", "KMeans", "LVQ1(task)", "SAGE+Full-noprotect", "SAGE+Full-frozen",
                 "SAGE+Full-anchor.9", "SAGE+v2-noprotect", "SAGE+v2-frozen", "SAGE+v2-anchor.97",
                 "SAGE+v2-anchor.9", "SAGE+v2-anchor.8"]
    buf_slots = BUF_PER_CLASS * N_CLASSES
    mems = {n: M.PrototypeMemory(dim, CAP, N_CLASSES) for n in names
            if n not in ("SGD-MLP", "Replay", "KMeans(+buf)")}
    mems["KMeans(+buf)"] = M.PrototypeMemory(dim, CAP + buf_slots, N_CLASSES)
    nets = {"SGD-MLP": SGDHead(dim, N_CLASSES, replay=0, seed=42),
            "Replay": SGDHead(dim, N_CLASSES, replay=1, seed=42)}
    bufX = {n: [] for n in names}; bufy = {n: [] for n in names}
    R = {n: np.zeros((T, T)) for n in names}
    wall = {n: 0.0 for n in names}; dots = {n: 0 for n in names}; acc_rate = {n: [] for n in names}
    full = dict(ops=E.ALL_OPS, alpha=ALPHA, n_candidates=4, util_mode="lifetime", balanced=True)
    V2 = E.ALL_OPS + ("attract_repel_adaptive", "batch_pair")
    evo_cfg = {
        "SAGE+Rand": dict(ops=("attract",), alpha=ALPHA, directed=False),
        "SAGE+EDDN": dict(ops=("attract",), alpha=ALPHA),
        "SAGE+Struct": dict(ops=E.ALL_OPS, alpha=ALPHA),                       # naive: batch utility
        "SAGE+Struct-frozen": dict(ops=E.ALL_OPS, alpha=ALPHA, freeze=True),   # zero-buffer protection
        "SAGE+Full-noprotect": dict(full),
        "SAGE+Full": dict(full, protect=True, delta=0.0),                      # buffer-based protection
        "SAGE+Full-frozen": dict(full, protect=True, delta=0.0, freeze=True),  # both
        "SAGE+Full-anchor.9": dict(full, anchor=0.9),
        "SAGE+v2-noprotect": dict(full, ops=V2),
        "SAGE+v2-frozen": dict(full, ops=V2, freeze=True),
        "SAGE+v2-anchor.97": dict(full, ops=V2, anchor=0.97),
        "SAGE+v2-anchor.9": dict(full, ops=V2, anchor=0.9),
        "SAGE+v2-anchor.8": dict(full, ops=V2, anchor=0.8),
    }
    uses_buffer = {n for n, c in evo_cfg.items() if c.get("protect")}
    seen = []
    for t, task in enumerate(tasks):
        mask = np.isin(ytr, task); Xt, yt = Xtr[mask], ytr[mask]
        p = rng.permutation(len(yt)); Xt, yt = Xt[p], yt[p]
        n_hold = len(yt) // 10
        Xw, yw, Xh, yh = Xt[n_hold:], yt[n_hold:], Xt[:n_hold], yt[:n_hold]
        old = list(seen); seen += list(task)
        for n in names:
            t0 = time.time()
            if n == "SAGE":
                M.sage_pc_write(mems[n], Xt, yt); dots[n] += len(yt) * CAP // 10
            elif n == "NCM-multi":
                M.ncm_multi_write(mems[n], Xt, yt); dots[n] += len(yt) * CAP // 10
            elif n in ("KMeans", "KMeans(+buf)"):
                M.kmeans_batch(mems[n], Xt, yt, seed)
            elif n in nets:
                nets[n].learn_task(Xt, yt)
            elif n == "LVQ1(task)":
                M.sage_pc_write(mems[n], Xt, yt)
                M.lvq1_train(mems[n], Xt, yt, epochs=3, lr0=0.03, seed=seed)
                dots[n] += 3 * len(yt) * CAP
            else:                                        # evolutionary variants
                mem = mems[n]
                M.sage_pc_write(mem, Xw, yw); dots[n] += len(yw) * CAP // 10
                Xs0, ys0 = (Xw, yw) if SEL == "train" else (Xh, yh)
                Xsel = np.concatenate([Xs0] + bufX[n]) if bufX[n] else Xs0
                ysel = np.concatenate([ys0] + bufy[n]) if bufy[n] else ys0
                cfg = dict(evo_cfg[n])
                protect = old if cfg.pop("protect", False) else ()
                frozen = old if cfg.pop("freeze", False) else ()
                anchor = cfg.pop("anchor", None)
                if n not in uses_buffer:                 # selection on current task only
                    Xsel, ysel = Xs0, ys0
                ev = E.Evolver(mem, Xw, yw, Xsel, ysel, seed=seed + t, protect=protect,
                               frozen=frozen, anchor_tau=anchor if (anchor and old) else None, **cfg)
                ev.run(n_attempts)
                s = ev.summary(); dots[n] += s["dots"]; acc_rate[n].append(s["accept_rate"])
                # keep BUF_PER_CLASS held-out samples per new class for future protection
                for c in task:
                    idx = np.where(yh == c)[0][:BUF_PER_CLASS]
                    bufX[n].append(Xh[idx]); bufy[n].append(yh[idx])
            wall[n] += time.time() - t0
            # evaluate on every task seen so far
            model = nets.get(n) or mems[n]
            for j in range(t + 1):
                mj = np.isin(yte, tasks[j])
                R[n][t, j] = np.mean(model.predict(Xte[mj]) == yte[mj])
    rows = []
    for n in names:
        model = nets.get(n) or mems[n]
        r = metrics.evaluate(model, Xte, yte) if n in mems else None
        pred = model.predict(Xte)
        cl = metrics.cl_metrics(R[n])
        nbytes = model.bytes()
        if n in uses_buffer:
            nbytes += sum(len(b) for b in bufy[n]) * (dim * 4 + 1)
        row = dict(seed=seed, ordering="adversarial" if adversarial else "random", method=n,
                   final_acc=float(np.mean(pred == yte)),
                   macro_f1=float(__import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(yte, pred, average="macro")),
                   first_task_acc=R[n][T - 1, 0], **cl, bytes=nbytes, wall=wall[n], dots=dots[n],
                   accept_rate=float(np.mean(acc_rate[n])) if acc_rate[n] else None,
                   order=" ".join(map(str, order)))
        for c in range(N_CLASSES):
            row["acc_c%d" % c] = float(np.mean(pred[yte == c] == c))
        rows.append(row)
    return rows, {n: (nets.get(n) or mems[n]).predict(Xte).astype(np.int8) for n in names}, yte.astype(np.int8), {n: R[n] for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--attempts", type=int, default=N_ATTEMPTS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    name = "exp04_%s_incremental" % DATASET + a.tag + ("_anchor" if os.environ.get("SE_ANCHOR", "0") == "1" else "")
    tee = Tee(os.path.join(LOGS, name + ".log"))
    print("=== %s ===" % name, provenance(), vars(a), "BUF_PER_CLASS", BUF_PER_CLASS, "SEL", SEL)
    jobs = [(s, False, a.attempts) for s in range(a.seeds)] + [(s, True, a.attempts) for s in range(a.seeds)]
    rows = []; preds = {}; ytes = []; Rs = {}
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for job, (r, p, yte, R) in zip(jobs, ex.map(run_one, jobs)):
            rows += r; ytes.append(yte)
            for k, v in p.items(): preds.setdefault(k, []).append(v)
            for k, v in R.items(): Rs.setdefault(k, []).append(v)
            print("  seed %d %s (%.0fs): " % (job[0], "adv" if job[1] else "rnd", time.time() - t0) +
                  " | ".join("%s %.3f" % (x["method"], x["final_acc"]) for x in r), flush=True)
    write_csv(rows, os.path.join(RESULTS, name + "_runs.csv"))
    np.savez_compressed(os.path.join(RESULTS, name + "_preds.npz"), yte=np.array(ytes),
                        **{k: np.array(v) for k, v in preds.items()})
    write_json({k: np.mean(v, 0) for k, v in Rs.items()}, os.path.join(RESULTS, name + "_accmatrix_mean.json"))
    summary = {}
    for ordering in ("random", "adversarial"):
        sub = [r for r in rows if r["ordering"] == ordering]
        methods = []
        for r in sub:
            if r["method"] not in methods: methods.append(r["method"])
        get = lambda m, k: np.array([r[k] for r in sub if r["method"] == m], float)
        print("\n--- %s orderings (n=%d) ---" % (ordering, a.seeds))
        print("%-20s %7s %6s %7s %7s %7s %7s %8s %6s %6s" % ("method", "final%", "sd", "first%", "BWT", "FORGET", "F1", "bytes", "wall", "accpt"))
        summary[ordering] = {}
        for m in methods:
            fa = get(m, "final_acc") * 100
            mean, sd, lo, hi = stats.mean_ci(fa)
            summary[ordering][m] = dict(final_mean=mean, final_sd=sd, ci=[lo, hi],
                                        first_task=float(get(m, "first_task_acc").mean() * 100),
                                        BWT=float(get(m, "BWT").mean() * 100), FORGET=float(get(m, "FORGET").mean() * 100),
                                        FWT=float(get(m, "FWT").mean() * 100),
                                        macro_f1=float(get(m, "macro_f1").mean() * 100),
                                        bytes=float(get(m, "bytes").mean()), wall=float(get(m, "wall").mean()),
                                        dots=float(get(m, "dots").mean()),
                                        vs_kmeans=stats.paired_summary(fa, get("KMeans", "final_acc") * 100),
                                        vs_sage=stats.paired_summary(fa, get("SAGE", "final_acc") * 100),
                                        vs_ncm_multi=stats.paired_summary(fa, get("NCM-multi", "final_acc") * 100) if "NCM-multi" in methods else None)
            ar = [r["accept_rate"] for r in sub if r["method"] == m and r["accept_rate"] is not None]
            print("%-20s %7.2f %6.2f %7.2f %+7.2f %7.2f %7.2f %8.0f %6.1f %6s" % (
                m, mean, sd, summary[ordering][m]["first_task"], summary[ordering][m]["BWT"],
                summary[ordering][m]["FORGET"], summary[ordering][m]["macro_f1"],
                summary[ordering][m]["bytes"], summary[ordering][m]["wall"],
                "%.2f" % np.mean(ar) if ar else "-"))
    write_json(dict(provenance=provenance(), args=vars(a), summary=summary), os.path.join(RESULTS, name + "_summary.json"))
    print("total %.0fs" % (time.time() - t0)); tee.close()


if __name__ == "__main__":
    main()
