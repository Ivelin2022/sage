"""Robustness: label noise, test-time feature noise, and covariate shift with
online adaptation under a fixed memory budget (MNIST, capacity 100).

A. Label noise. Symmetric label noise at rate r in {0, 0.1, 0.2} on the 50k
   training labels (validation labels equally noisy; test labels clean).
B. Feature noise. Models trained on clean data; isotropic Gaussian noise of
   std s in {0, 0.1, 0.2, 0.4} (relative to unit-norm features) added to the
   test features, then re-normalised.
C. Shift + adaptation. Phase 1: learn clean MNIST. Phase 2: a stream of
   SHIFTED images (each image rolled by +3 px right and +3 px down, PCA from
   phase 1 applied) arrives; each method adapts with the SAME bounded memory
   and no access to phase-1 data except its own state (evolution variants get
   a 5/class buffer of phase-1 validation samples, counted in bytes).
   We report accuracy on the clean test set (retention) and the shifted test
   set (adaptation) after phase 2, plus the harmonic mean.
   Adapters: SAGE (keeps writing), NCM-multi (keeps averaging), KMeans-refit
   (refit on phase-2 data only: the forget-everything extreme), KMeans-frozen
   (no adaptation), LVQ1 (continues on the stream), SAGE+EDDN (attract, buffer
   protection), SAGE+Full (all ops, protection), SAGE+Full-nostruct (attract/split/merge only).
   Evolution variants keep SAGE's online write on the phase-2 stream, then evolve.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from common import *
from sage_evolution import data, memory as M, evolution as E, metrics, stats
from sage_evolution.memory import unit

CAP = 100; N_ATTEMPTS = 2000; ALPHA = 0.3; BUF_PER_CLASS = 5


def fit_all(Xtr, ytr, Xva, yva, seed, n_attempts):
    out = {}
    sage = M.make_memory("sage", Xtr, ytr, 64, CAP, 10, seed=seed); out["SAGE"] = sage
    out["NCM-multi"] = M.make_memory("ncm_multi", Xtr, ytr, 64, CAP, 10, seed=seed)
    out["KMeans"] = M.make_memory("kmeans", Xtr, ytr, 64, CAP, 10, seed=seed)
    m = sage.copy(); M.lvq1_train(m, Xtr, ytr, epochs=3, lr0=0.03, seed=seed); out["LVQ1"] = m
    m = sage.copy(); M.glvq_train(m, Xtr, ytr, epochs=3, lr0=0.03, seed=seed); out["GLVQ"] = m
    m = sage.copy(); E.evolve(m, Xtr, ytr, Xva, yva, n_attempts, ops=("attract",), alpha=ALPHA, seed=seed)
    out["SAGE+EDDN"] = m
    m = sage.copy(); E.evolve(m, Xtr, ytr, Xva, yva, n_attempts, ops=E.ALL_OPS, alpha=ALPHA, seed=seed,
                              n_candidates=4, protect=range(10))
    out["SAGE+Full"] = m
    return out


def job_noise(args):
    seed, n_attempts = args
    rows = []
    D = data.load_split("mnist", seed=seed)
    Xtr, ytr, Xva, yva, Xte, yte = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    rng = np.random.default_rng(seed); p = rng.permutation(len(ytr)); Xtr, ytr = Xtr[p], ytr[p]
    # A. label noise
    for r in (0.0, 0.1, 0.2):
        def noisy(y, rng):
            y = y.copy(); flip = rng.random(len(y)) < r
            y[flip] = (y[flip] + rng.integers(1, 10, flip.sum())) % 10
            return y
        ytr_n = noisy(ytr, np.random.default_rng(seed + 1)); yva_n = noisy(yva, np.random.default_rng(seed + 2))
        models = fit_all(Xtr, ytr_n, Xva, yva_n, seed, n_attempts)
        for name, m in models.items():
            rows.append(dict(part="label_noise", seed=seed, level=r, method=name,
                             test_acc=metrics.evaluate(m, Xte, yte)["acc"]))
        if r == 0.0:
            clean_models = models
    # B. feature noise at test time (models from the clean fit)
    for s in (0.0, 0.1, 0.2, 0.4):
        noise = np.random.default_rng(seed + 3).standard_normal(Xte.shape) * s / np.sqrt(Xte.shape[1])
        Xn = unit(Xte + noise * np.sqrt(Xte.shape[1]) * 1.0) if s > 0 else Xte
        # the noise std per coordinate is s/sqrt(d) so the noise vector norm ~ s
        for name, m in clean_models.items():
            rows.append(dict(part="feature_noise", seed=seed, level=s, method=name,
                             test_acc=metrics.evaluate(m, Xn, yte)["acc"]))
    return rows


def job_shift(args):
    seed, n_attempts = args
    rows = []
    Xtr_raw, ytr_raw, Xte_raw, yte = data.load_raw("mnist")
    Xtr_raw = Xtr_raw.astype(np.float64) / 255.0; Xte_raw = Xte_raw.astype(np.float64) / 255.0
    Xtr_raw, Xva_raw, ytr, yva = train_test_split(Xtr_raw, ytr_raw, test_size=10000, random_state=seed,
                                                  stratify=ytr_raw)
    # phase 1 data = half of the training images (clean); phase 2 stream = the other half, shifted
    X1, X2, y1, y2 = train_test_split(Xtr_raw, ytr, test_size=0.5, random_state=seed, stratify=ytr)
    Xv1, Xv2, yv1, yv2 = train_test_split(Xva_raw, yva, test_size=0.5, random_state=seed, stratify=yva)

    def shift(Ximg):
        im = Ximg.reshape(-1, 28, 28)
        return np.roll(np.roll(im, 3, axis=1), 3, axis=2).reshape(len(Ximg), 784)
    pca = PCA(64, random_state=seed).fit(X1)
    f = lambda X: unit(pca.transform(X))
    X1f, Xv1f, Xtef = f(X1), f(Xv1), f(Xte_raw)
    X2f, Xv2f, Xte_sf = f(shift(X2)), f(shift(Xv2)), f(shift(Xte_raw))
    rng = np.random.default_rng(seed)
    # --- phase 1 ---
    sage = M.make_memory("sage", X1f, y1, 64, CAP, 10, seed=seed)
    ncm = M.make_memory("ncm_multi", X1f, y1, 64, CAP, 10, seed=seed)
    km = M.make_memory("kmeans", X1f, y1, 64, CAP, 10, seed=seed)
    lvq = sage.copy(); M.lvq1_train(lvq, X1f, y1, epochs=3, lr0=0.03, seed=seed)
    eddn = sage.copy(); E.evolve(eddn, X1f, y1, Xv1f, yv1, n_attempts, ops=("attract",), alpha=ALPHA, seed=seed)
    full = sage.copy(); E.evolve(full, X1f, y1, Xv1f, yv1, n_attempts, ops=E.ALL_OPS, alpha=ALPHA, seed=seed,
                                 n_candidates=4, protect=range(10))
    phase1 = {"SAGE": sage, "NCM-multi": ncm, "KMeans-frozen": km, "KMeans-refit": km.copy(), "LVQ1": lvq,
              "SAGE+EDDN": eddn, "SAGE+Full": full, "SAGE+Full-nostruct": full.copy()}
    for name, m in phase1.items():
        rows.append(dict(part="shift", seed=seed, phase=1, method=name,
                         clean_acc=metrics.evaluate(m, Xtef, yte)["acc"],
                         shifted_acc=metrics.evaluate(m, Xte_sf, yte)["acc"]))
    # --- phase 2: adapt on the shifted stream ---
    buf_idx = np.concatenate([np.where(yv1 == c)[0][:BUF_PER_CLASS] for c in range(10)])
    Xbuf, ybuf = Xv1f[buf_idx], yv1[buf_idx]
    Xsel = np.concatenate([Xv2f, Xbuf]); ysel = np.concatenate([yv2, ybuf])
    t = {}
    t0 = time.time(); M.sage_pc_write(sage, X2f, y2); t["SAGE"] = time.time() - t0
    t0 = time.time(); M.ncm_multi_write(ncm, X2f, y2); t["NCM-multi"] = time.time() - t0
    t0 = time.time(); kr = M.make_memory("kmeans", X2f, y2, 64, CAP, 10, seed=seed); phase1["KMeans-refit"] = kr
    t["KMeans-refit"] = time.time() - t0; t["KMeans-frozen"] = 0.0
    t0 = time.time(); M.lvq1_train(lvq, X2f, y2, epochs=3, lr0=0.03, seed=seed); t["LVQ1"] = time.time() - t0
    # evolution variants are SAGE + evolution: they keep SAGE's online write on the
    # stream (same data access as SAGE) and then evolve with the phase-1 buffer as
    # forgetting protection.
    t0 = time.time(); M.sage_pc_write(eddn, X2f, y2)
    E.evolve(eddn, X2f, y2, Xsel, ysel, n_attempts, ops=("attract",), alpha=ALPHA, seed=seed + 1,
             protect=range(10)); t["SAGE+EDDN"] = time.time() - t0
    t0 = time.time(); M.sage_pc_write(full, X2f, y2)
    E.evolve(full, X2f, y2, Xsel, ysel, n_attempts, ops=E.ALL_OPS, alpha=ALPHA, seed=seed + 1,
             n_candidates=4, protect=range(10), util_mode="lifetime"); t["SAGE+Full"] = time.time() - t0
    ff = phase1["SAGE+Full-nostruct"]          # no repel / redistribute: cannot damage other classes' slots
    t0 = time.time(); M.sage_pc_write(ff, X2f, y2)
    E.evolve(ff, X2f, y2, Xsel, ysel, n_attempts, ops=("attract", "split", "merge"), alpha=ALPHA,
             seed=seed + 1, n_candidates=4, protect=range(10), util_mode="lifetime")
    t["SAGE+Full-nostruct"] = time.time() - t0
    for name, m in phase1.items():
        ca = metrics.evaluate(m, Xtef, yte)["acc"]; sa = metrics.evaluate(m, Xte_sf, yte)["acc"]
        rows.append(dict(part="shift", seed=seed, phase=2, method=name, clean_acc=ca, shifted_acc=sa,
                         hmean=2 * ca * sa / (ca + sa + 1e-12), wall=t[name],
                         bytes=m.bytes() + (len(ybuf) * (64 * 4 + 1) if name.startswith("SAGE+") else 0)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--attempts", type=int, default=N_ATTEMPTS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    name = "exp07_robustness" + a.tag
    tee = Tee(os.path.join(LOGS, name + ".log")); print("=== %s ===" % name, provenance(), vars(a))
    rows = []; t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job_noise, [(s, a.attempts) for s in range(a.seeds)]):
            rows += r; print("  noise job done (%.0fs)" % (time.time() - t0), flush=True)
        for r in ex.map(job_shift, [(s, a.attempts) for s in range(a.seeds)]):
            rows += r; print("  shift job done (%.0fs)" % (time.time() - t0), flush=True)
    write_csv(rows, os.path.join(RESULTS, name + "_runs.csv"))
    summary = {}
    for part, key in (("label_noise", "level"), ("feature_noise", "level")):
        print("\n--- %s: test accuracy %% (mean over %d seeds) ---" % (part, a.seeds))
        sub = [r for r in rows if r["part"] == part]
        levels = sorted(set(r[key] for r in sub)); methods = []
        for r in sub:
            if r["method"] not in methods: methods.append(r["method"])
        print("%-12s" % "method" + "".join("%10s" % ("%s=%.1f" % (key, l)) for l in levels))
        summary[part] = {}
        for m in methods:
            vals = [np.mean([r["test_acc"] for r in sub if r["method"] == m and r[key] == l]) * 100 for l in levels]
            summary[part][m] = dict(zip([str(l) for l in levels], vals))
            print("%-12s" % m + "".join("%10.2f" % v for v in vals))
    print("\n--- covariate shift: after phase 2 (mean over seeds) ---")
    sub = [r for r in rows if r["part"] == "shift" and r["phase"] == 2]
    sub1 = [r for r in rows if r["part"] == "shift" and r["phase"] == 1]
    methods = []
    for r in sub:
        if r["method"] not in methods: methods.append(r["method"])
    print("%-18s %9s %9s | %9s %9s %7s %8s" % ("method", "clean@1", "shift@1", "clean@2", "shift@2", "hmean", "bytes"))
    summary["shift"] = {}
    for m in methods:
        g = lambda rs, k: float(np.mean([r[k] for r in rs if r["method"] == m]) * 100)
        summary["shift"][m] = dict(clean1=g(sub1, "clean_acc"), shift1=g(sub1, "shifted_acc"), clean2=g(sub, "clean_acc"),
                                   shift2=g(sub, "shifted_acc"), hmean=g(sub, "hmean"),
                                   bytes=float(np.mean([r["bytes"] for r in sub if r["method"] == m])))
        d = summary["shift"][m]
        print("%-18s %9.2f %9.2f | %9.2f %9.2f %7.2f %8.0f" % (m, d["clean1"], d["shift1"], d["clean2"], d["shift2"], d["hmean"], d["bytes"]))
    write_json(dict(provenance=provenance(), args=vars(a), summary=summary), os.path.join(RESULTS, name + "_summary.json"))
    print("total %.0fs" % (time.time() - t0)); tee.close()


if __name__ == "__main__":
    main()
