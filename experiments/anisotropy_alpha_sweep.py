"""
Test 14 -- Partial anisotropy (alpha sweep): is the Test 12/13 trade-off
tunable, or fundamental?

BACKGROUND
  Test 12: RAW nomic (mean|cos| 0.433) -> single-composite factorization is
           FREE (100% in one greedy sweep, up to M = 1.25e8).
  Test 13: RAW -> superposition memory COLLAPSES (cued 0.367 at K=32),
           while All-but-the-Top (mean|cos| 0.048) holds cued 1.000 at K=32.
  Those two runs only sampled the endpoints. n_pc=0 and n_pc=1 is a CLIFF:
  one PC carries nearly all the anisotropy (0.433 -> 0.048).

THIS TEST
  Instead of REMOVING the common component, SCALE it by alpha.
    common_i = mean(V) + proj_i onto top-n_pc PCs of centered V
    unique_i = v_i - common_i
    v_i(alpha) = normalize(unique_i + alpha * common_i)
  alpha = 1.0 -> raw;  alpha = 0.0 -> All-but-the-Top.  Sweep between.

THE QUESTION
  Does an alpha* exist where BOTH still work -- factorization >= 70% AND
  cued retrieval at K=32 >= 70%?  If yes, the trade-off is a tunable knob and
  SAGE gets one preprocessing parameter instead of an either/or. If no alpha
  satisfies both, the trade-off is FUNDAMENTAL -- which is a clean, publishable
  negative and closes the question.

PRE-REGISTERED PREDICTIONS (recorded before execution)
  P1  mean|cos| rises monotonically with alpha.
  P2  Factorization accuracy rises with alpha.
  P3  Superposition (cued @ K=32) falls with alpha.
  P4  UNKNOWN by design -- this is the question, not a prediction. Whether the
      curves overlap above 70% is what the run decides. No prediction is
      registered so that neither outcome can be presented as expected.

METRICS
  factorization = uncued full-triple recovery at K=1 (the Test 12 setting)
  memory        = cued retrieval (object | subject, relation) at K in {8,20,32}
  objective     = min(factorization, cued@K32)  -- the max-min compromise

Run from SPHERE/sage_sphere (the folder containing data\\):
    python -u experiments\\anisotropy_alpha_sweep.py --quick
    python -u experiments\\anisotropy_alpha_sweep.py
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------- config -------------------------------------
SEED = 20260803
D = 768
ALPHAS = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.0]
N_VOCAB = 200
K_MEMORY = [8, 20, 32]
K_GATE = 32
N_PC = 1                          # matches the Test 12/13 endpoint
N_DRAWS = 3
TRIALS = 30
T_MAX_ICM = 30
THRESH = 0.70
EPS = 1e-12

RESULTS_DIR = "results"
DATA_PATH = os.path.join("data", "embeddings_cache.npz")
FINDINGS = "findings.md"
EXP_NAME = "Test 14 -- Partial anisotropy alpha sweep"


# ------------------------------- primitives ---------------------------------
def phasor_norm(z):
    m = np.abs(z)
    return z / np.where(m < EPS, EPS, m)


def to_phasor(V):
    return phasor_norm(np.fft.fft(V.astype(np.float64), axis=-1))


def unit(V):
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.where(n < EPS, EPS, n)


def decompose(V, n_pc=N_PC):
    """Split each vector into common (mean + top-PC projection) and unique."""
    V = unit(V)
    mu = V.mean(axis=0, keepdims=True)
    X = V - mu
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = Vt[:n_pc]
    proj = X @ P.T @ P
    common = mu + proj
    unique = V - common
    return common, unique


def scaled(common, unique, alpha):
    """alpha=1 -> raw; alpha=0 -> All-but-the-Top."""
    return unit(unique + alpha * common)


def mean_abs_cos(V, rng, sample=600):
    idx = rng.choice(V.shape[0], size=min(sample, V.shape[0]), replace=False)
    G = V[idx] @ V[idx].T
    iu = np.triu_indices(len(idx), 1)
    return float(np.abs(G[iu]).mean())


# ------------------------------- solvers ------------------------------------
def uncued_icm(s, books, t_max=T_MAX_ICM):
    F = len(books)
    ests = [phasor_norm(b.sum(axis=0)) for b in books]
    idx = [0] * F
    last, stable = None, 0
    for _ in range(t_max):
        for i in range(F):
            r = s.copy()
            for j in range(F):
                if j != i:
                    r = r * np.conj(ests[j])
            idx[i] = int(np.argmax((np.conj(books[i]) @ r).real))
            ests[i] = books[i][idx[i]]
        tri = tuple(idx)
        if tri == last:
            stable += 1
            if stable >= 2:
                break
        else:
            last, stable = tri, 0
    return tuple(idx)


def cued_retrieve(s, books, subj_i, rel_i):
    r = s * np.conj(books[0][subj_i]) * np.conj(books[1][rel_i])
    sc = (np.conj(books[2]) @ r).real
    o = np.argsort(sc)[::-1]
    denom = abs(float(sc[o[0]])) + EPS
    return int(o[0]), (float(sc[o[0]]) - float(sc[o[1]])) / denom


# ------------------------------- cell ---------------------------------------
def run_alpha(V, N, ks, master, alpha, aniso, n_draws, trials):
    fact_ok = 0
    cued_ok = {K: 0 for K in ks}
    margins = {K: [] for K in ks}
    tot = 0

    for _ in range(n_draws):
        rng = np.random.default_rng(master.integers(1 << 62))
        sel = rng.choice(V.shape[0], size=3 * N, replace=False)
        P = to_phasor(V[sel])
        books = [P[0:N], P[N:2 * N], P[2 * N:3 * N]]

        for _ in range(trials):
            # --- factorization: single composite, uncued (Test 12 setting)
            tri = tuple(int(x) for x in rng.integers(0, N, size=3))
            s1 = books[0][tri[0]] * books[1][tri[1]] * books[2][tri[2]]
            fact_ok += (uncued_icm(s1, books) == tri)

            # --- memory: cued retrieval at each K (Test 13 setting)
            for K in ks:
                facts = [tuple(int(x) for x in rng.integers(0, N, size=3))
                         for _ in range(K)]
                sK = np.zeros(D, dtype=complex)
                for f in facts:
                    sK = sK + books[0][f[0]] * books[1][f[1]] * books[2][f[2]]
                q = facts[rng.integers(0, K)]
                got, mg = cued_retrieve(sK, books, q[0], q[1])
                cued_ok[K] += (got == q[2])
                margins[K].append(mg)
            tot += 1

    fact = fact_ok / tot
    cued = {K: cued_ok[K] / tot for K in ks}
    obj = min(fact, cued.get(K_GATE, 0.0))
    cell = {"alpha": alpha, "mean_abs_cos": aniso, "N": N,
            "factorization_acc": fact,
            "cued_acc": {str(K): cued[K] for K in ks},
            "margin_mean": {str(K): float(np.mean(margins[K])) for K in ks},
            "objective_min": obj,
            "chance_cued": 1.0 / N, "n_trials": tot}
    print("[alpha=%.2f |cos|=%.3f] factorization=%.3f | %s | min(fact,K%d)=%.3f"
          % (alpha, aniso, fact,
             " ".join("cued@K%d=%.3f" % (K, cued[K]) for K in ks),
             K_GATE, obj))
    sys.stdout.flush()
    return cell


# ------------------------------- main ---------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    master = np.random.default_rng(SEED)

    if not os.path.exists(DATA_PATH):
        print("[FATAL] %s not found. Run from the folder containing data\\."
              % DATA_PATH)
        return
    z = np.load(DATA_PATH, allow_pickle=True)
    V0 = None
    for k in z.keys():
        a = z[k]
        if (isinstance(a, np.ndarray) and a.ndim == 2
                and a.dtype != object and a.shape[1] == D):
            V0 = np.asarray(a, dtype=np.float64)
            print("[data] npz key '%s' shape %s" % (k, str(a.shape)))
            break
    if V0 is None:
        print("[FATAL] no (n,%d) float array found." % D)
        return

    alphas = [1.0, 0.5, 0.2, 0.0] if args.quick else ALPHAS
    ks = [8, 32] if args.quick else K_MEMORY
    nd = 1 if args.quick else N_DRAWS
    tr = 12 if args.quick else TRIALS
    N = N_VOCAB

    common, unique = decompose(V0, N_PC)
    print("[setup] decomposed: common = mean + top-%d PC projection" % N_PC)

    res = {"experiment": EXP_NAME,
           "config": {"seed": SEED, "D": D, "N": N, "n_pc": N_PC,
                      "alphas": alphas, "K_memory": ks, "K_gate": K_GATE,
                      "threshold": THRESH, "trials_per_cell": nd * tr},
           "question": ("does an alpha exist where factorization >= %.0f%% AND "
                        "cued@K=%d >= %.0f%%?" % (THRESH * 100, K_GATE,
                                                  THRESH * 100)),
           "predictions": {
               "P1": "mean|cos| rises monotonically with alpha",
               "P2": "factorization rises with alpha",
               "P3": "cued@K32 falls with alpha",
               "P4": "DELIBERATELY UNREGISTERED -- overlap is the question"},
           "cells": {}}

    aniso_rng = np.random.default_rng(SEED + 1)
    for a in alphas:
        Va = scaled(common, unique, a)
        aniso = mean_abs_cos(Va, aniso_rng)
        res["cells"]["alpha=%.2f" % a] = run_alpha(Va, N, ks, master, a,
                                                   aniso, nd, tr)

    # --------------------------- evaluation ---------------------------------
    C = [res["cells"]["alpha=%.2f" % a] for a in alphas]
    order = np.argsort([c["alpha"] for c in C])
    seq = [C[i] for i in order]                       # ascending alpha

    p1 = all(seq[i]["mean_abs_cos"] <= seq[i + 1]["mean_abs_cos"] + 0.02
             for i in range(len(seq) - 1))
    p2 = seq[-1]["factorization_acc"] >= seq[0]["factorization_acc"] - 0.05
    p3 = (seq[-1]["cued_acc"][str(K_GATE)]
          <= seq[0]["cued_acc"][str(K_GATE)] + 0.05)

    both = [c for c in C
            if c["factorization_acc"] >= THRESH
            and c["cued_acc"][str(K_GATE)] >= THRESH]
    best = max(C, key=lambda c: c["objective_min"])

    if both:
        a_list = ", ".join("alpha=%.2f (fact %.2f / cued %.2f, |cos| %.3f)"
                           % (c["alpha"], c["factorization_acc"],
                              c["cued_acc"][str(K_GATE)], c["mean_abs_cos"])
                           for c in sorted(both, key=lambda x: -x["alpha"]))
        verdict = ("SWEET SPOT FOUND -- the trade-off is TUNABLE. Both metrics "
                   ">=%.0f%% at: %s. SAGE gains one preprocessing knob instead "
                   "of an either/or." % (THRESH * 100, a_list))
    else:
        verdict = ("FUNDAMENTAL TRADE-OFF -- no alpha reaches %.0f%% on both. "
                   "Best compromise alpha=%.2f (|cos|=%.3f): factorization "
                   "%.2f, cued@K=%d %.2f, min=%.2f. Anisotropy cannot serve "
                   "factorization and superposition at once."
                   % (THRESH * 100, best["alpha"], best["mean_abs_cos"],
                      best["factorization_acc"],
                      K_GATE, best["cued_acc"][str(K_GATE)],
                      best["objective_min"]))
    verdict += "  || P1=%s P2=%s P3=%s" % (p1, p2, p3)

    res["predictions_met"] = {"P1": bool(p1), "P2": bool(p2), "P3": bool(p3)}
    res["best_compromise"] = best
    res["verdict"] = verdict
    res["runtime_sec"] = round(time.time() - t0, 1)

    out = os.path.join(RESULTS_DIR, "anisotropy_alpha_sweep.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("\n[saved] %s" % out)
    print("[VERDICT] %s" % verdict)

    # --------------------------- figure -------------------------------------
    try:
        plt.rcParams.update({"figure.facecolor": "#0a0a0a",
                             "axes.facecolor": "#111111",
                             "axes.edgecolor": "white", "axes.labelcolor": "white",
                             "text.color": "white", "xtick.color": "white",
                             "ytick.color": "white"})
        fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
        xs = [c["alpha"] for c in seq]
        ax[0].plot(xs, [c["factorization_acc"] * 100 for c in seq], "o-",
                   color="#4fc3f7", label="factorization (K=1, uncued)")
        for K, col in zip(ks, ["#81c784", "#ffb74d", "#f06292"]):
            ax[0].plot(xs, [c["cued_acc"][str(K)] * 100 for c in seq], "s--",
                       color=col, label="cued memory K=%d" % K)
        ax[0].axhline(THRESH * 100, ls=":", c="white", alpha=.6)
        ax[0].set_xlabel("alpha  (0 = All-but-the-Top,  1 = raw)")
        ax[0].set_ylabel("accuracy %")
        ax[0].set_title("Is there an overlap above 70%?", fontsize=10)
        ax[0].legend(facecolor="#111111", labelcolor="white", fontsize=7)
        ax[0].grid(alpha=.15)

        ax[1].plot([c["mean_abs_cos"] for c in seq],
                   [c["objective_min"] * 100 for c in seq], "o-",
                   color="#ba68c8")
        ax[1].axhline(THRESH * 100, ls=":", c="white", alpha=.6)
        ax[1].set_xlabel("mean |cos| (measured anisotropy)")
        ax[1].set_ylabel("min(factorization, cued@K=%d) %%" % K_GATE)
        ax[1].set_title("Max-min compromise", fontsize=10)
        ax[1].grid(alpha=.15)

        fig.suptitle("Test 14: partial anisotropy -- tunable knob or hard "
                     "trade-off?", color="white")
        fig.tight_layout()
        png = os.path.join(RESULTS_DIR, "anisotropy_alpha_sweep.png")
        fig.savefig(png, dpi=140, facecolor=fig.get_facecolor())
        print("[saved] %s" % png)
    except Exception as e:
        print("[warn] figure failed: %s" % e)

    # --------------------------- findings -----------------------------------
    L = ["\n## %s\n" % EXP_NAME,
         "- Tests 12 and 13 only sampled the endpoints (n_pc=0 vs 1), which is "
         "a cliff: one PC carries nearly all anisotropy (|cos| 0.433 -> 0.048). "
         "This sweeps the common component by a scale factor alpha instead of "
         "removing it.\n",
         "- Question: does an alpha exist where factorization AND cued memory "
         "at K=%d are both >=%.0f%%? P4 deliberately UNREGISTERED so neither "
         "outcome can be claimed as expected.\n" % (K_GATE, THRESH * 100)]
    for c in seq:
        L.append("- [alpha=%.2f |cos|=%.3f] factorization=%.1f%% | %s | "
                 "min(fact,K%d)=%.1f%%\n"
                 % (c["alpha"], c["mean_abs_cos"], c["factorization_acc"] * 100,
                    " ".join("cued@K%s=%.1f%%" % (K, v * 100)
                             for K, v in c["cued_acc"].items()),
                    K_GATE, c["objective_min"] * 100))
    L.append("- **VERDICT (computed): %s**\n" % verdict)
    try:
        with open(FINDINGS, "a", encoding="utf-8") as f:
            f.writelines(L)
        print("[appended] %s" % FINDINGS)
    except OSError as e:
        print("[warn] findings.md append failed: %s" % e)


if __name__ == "__main__":
    main()
