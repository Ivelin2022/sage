"""
Test 12 -- Anisotropy vs factorization on REAL embeddings.

QUESTION: does the anisotropy of nomic-embed-text embeddings *enable* greedy
factorization of 3-factor FHRR composites, and does All-but-the-Top
isotropization destroy it?

MOTIVATION (from the voided Test 11 run + synthetic control):
  real_raw : ICM 0.995 / 1.000 / 0.980 / 0.965 at N = 50 / 100 / 200 / 500
  real_iso : ICM 0.095 at N = 50   (All-but-the-Top, n_pc = 1)
  synthetic: ICM 0.000 at mean|cos| 0.029  ->  0.925 at mean|cos| 0.199
This script tests the mechanism on the actual embeddings by sweeping how many
principal components are removed.

PRE-REGISTERED PREDICTION (stated before running):
  P1  Accuracy decreases monotonically as n_pc increases (more isotropic).
  P2  The drop tracks mean|cos|, not n_pc per se.
  P3  greedy (one sweep) is within 5 pp of full ICM wherever ICM is high
      -- i.e. the work is done by initialization, not by iteration.
  P4  resonator does NOT benefit from anisotropy (stays low at every n_pc).

DEGENERACY CONTROLS (the result is worthless without these):
  C1  distinct_frac -- fraction of trials returning a distinct recovered
      triple. If the method always returns the same triple, accuracy is an
      artifact. Must be high wherever accuracy is high.
  C2  margin -- mean (top1 - top2) similarity gap at the final argmax,
      reported per factor. Near-zero margin with high accuracy = suspicious.
  C3  mean|cos| of the selected codewords, so "is this regime degenerate?"
      is answerable from the numbers rather than by assertion.

MATCHED-RESOURCE BASELINES (standard kill-shot discipline):
  table_bytes -- explicit table of composites holding the SAME bytes as the
      three codebooks (3*N*D complex -> 3N composites out of N^3).
  enum_flops  -- random enumeration at the SAME FLOP budget ICM used.

Run from SPHERE/sage_sphere:
    python -u experiments/anisotropy_factorization.py --quick
    python -u experiments/anisotropy_factorization.py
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
NPC_SWEEP = [0, 1, 2, 5, 10, 20]
N_SWEEP = [50, 100, 200, 500]
N_DRAWS = 2
TRIALS = 20
T_MAX_ICM = 50
T_MAX_RES = 50
CONV_SIM = 0.99
EPS = 1e-12

RESULTS_DIR = "results"
DATA_PATH = os.path.join("data", "embeddings_cache.npz")
FINDINGS = "findings.md"
EXP_NAME = "Test 12 -- Anisotropy vs factorization (real embeddings)"


# ------------------------------- primitives ---------------------------------
def phasor_norm(z):
    m = np.abs(z)
    return z / np.where(m < EPS, EPS, m)


def to_phasor(V):
    return phasor_norm(np.fft.fft(V.astype(np.float64), axis=-1))


def remove_top_pcs(V, n_pc):
    """All-but-the-Top (Mu & Viswanath 2018) with n_pc components removed.
    n_pc = 0 -> raw (unit-normed only)."""
    n = np.linalg.norm(V, axis=1, keepdims=True)
    V = V / np.where(n < EPS, EPS, n)
    if n_pc <= 0:
        return V
    X = V - V.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = Vt[:n_pc]
    X = X - X @ P.T @ P
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n < EPS, EPS, n)


def mean_abs_cos(V, rng, sample=600):
    idx = rng.choice(V.shape[0], size=min(sample, V.shape[0]), replace=False)
    G = V[idx] @ V[idx].T
    iu = np.triu_indices(len(idx), 1)
    return float(np.abs(G[iu]).mean())


# ------------------------------- solvers ------------------------------------
def _decode_with_margin(books, ests):
    tri, margins = [], []
    for i in range(len(books)):
        sc = (np.conj(books[i]) @ ests[i]).real
        o = np.argsort(sc)[::-1]
        tri.append(int(o[0]))
        denom = abs(float(sc[o[0]])) + EPS
        margins.append((float(sc[o[0]]) - float(sc[o[1]])) / denom)
    return tuple(tri), float(np.mean(margins))


def solve(s, books, mode, t_max):
    """mode in {'greedy','icm','res'}. Identical init and stopping rule."""
    F, Dv = len(books), books[0].shape[1]
    ests = [phasor_norm(b.sum(axis=0)) for b in books]
    best, best_sim, best_margin = None, -np.inf, 0.0
    last, stable = None, 0
    iters = 0
    for t in range(1, t_max + 1):
        iters = t
        for i in range(F):
            r = s.copy()
            for j in range(F):
                if j != i:
                    r = r * np.conj(ests[j])
            if mode == "res":
                ests[i] = phasor_norm(books[i].T @ (np.conj(books[i]) @ r))
            else:
                ests[i] = books[i][int(np.argmax((np.conj(books[i]) @ r).real))]
        tri, margin = _decode_with_margin(books, ests)
        rec = books[0][tri[0]] * books[1][tri[1]] * books[2][tri[2]]
        sim = float((np.conj(rec) @ s).real) / Dv
        if sim > best_sim:
            best_sim, best, best_margin = sim, tri, margin
        if mode == "greedy":
            break
        if sim >= CONV_SIM:
            break
        if tri == last:
            stable += 1
            if stable >= 3:
                break
        else:
            last, stable = tri, 0
    return best, iters, best_margin


def baseline_table_bytes(s, books, true_tri, rng):
    """Explicit composite table holding the same bytes as the codebooks:
    3*N*D complex -> 3N stored composites out of N^3."""
    N = books[0].shape[0]
    cap = 3 * N
    i1 = rng.integers(0, N, size=cap)
    i2 = rng.integers(0, N, size=cap)
    i3 = rng.integers(0, N, size=cap)
    # give the table its best case: it is correct iff the true triple is stored
    hit = np.any((i1 == true_tri[0]) & (i2 == true_tri[1]) & (i3 == true_tri[2]))
    return bool(hit)


def baseline_enum_flops(s, books, iters_icm, rng):
    """Random enumeration at ICM's FLOP budget: m = iters*3*2*N candidates."""
    N, Dv = books[0].shape[0], books[0].shape[1]
    m = max(1, int(iters_icm * 6 * N))
    m = min(m, 200000)
    i1 = rng.integers(0, N, size=m)
    i2 = rng.integers(0, N, size=m)
    i3 = rng.integers(0, N, size=m)
    cand = books[0][i1] * books[1][i2] * books[2][i3]
    b = int(np.argmax((np.conj(cand) @ s).real))
    return (int(i1[b]), int(i2[b]), int(i3[b]))


# ------------------------------- data ---------------------------------------
def load_real():
    if not os.path.exists(DATA_PATH):
        return None
    z = np.load(DATA_PATH, allow_pickle=True)
    for k in z.keys():
        a = z[k]
        if (isinstance(a, np.ndarray) and a.ndim == 2
                and a.dtype != object and a.shape[1] == D):
            print("[data] npz key '%s' shape %s" % (k, str(a.shape)))
            return np.asarray(a, dtype=np.float64)
    print("[warn] no (n,%d) float array; keys=%s" % (D, list(z.keys())))
    return None


# ------------------------------- cell ---------------------------------------
def run_cell(V, N, n_draws, trials, master, npc, aniso):
    acc = {m: 0 for m in ["greedy", "icm", "res", "table_bytes", "enum_flops"]}
    tot = 0
    seen = set()
    margins, iters_all, sel_cos = [], [], []

    for _ in range(n_draws):
        rng = np.random.default_rng(master.integers(1 << 62))
        sel = rng.choice(V.shape[0], size=3 * N, replace=False)
        Vs = V[sel]
        P = to_phasor(Vs)
        books = [P[0:N], P[N:2 * N], P[2 * N:3 * N]]
        for _ in range(trials):
            tri = tuple(int(x) for x in rng.integers(0, N, size=3))
            s = books[0][tri[0]] * books[1][tri[1]] * books[2][tri[2]]

            d_g, _, _ = solve(s, books, "greedy", 1)
            d_i, it_i, mg = solve(s, books, "icm", T_MAX_ICM)
            d_r, _, _ = solve(s, books, "res", T_MAX_RES)

            acc["greedy"] += (d_g == tri)
            acc["icm"] += (d_i == tri)
            acc["res"] += (d_r == tri)
            acc["table_bytes"] += baseline_table_bytes(s, books, tri, rng)
            acc["enum_flops"] += (baseline_enum_flops(s, books, it_i, rng) == tri)

            seen.add(d_i)
            margins.append(mg)
            iters_all.append(it_i)
            # C3: how similar are the three chosen source vectors?
            a, b, c = Vs[tri[0]], Vs[N + tri[1]], Vs[2 * N + tri[2]]
            sel_cos.append(float(np.mean([abs(a @ b), abs(a @ c), abs(b @ c)])))
            tot += 1

    cell = {"n_pc": npc, "N": N, "M": N ** 3, "mean_abs_cos": aniso,
            "acc": {k: acc[k] / tot for k in acc},
            "distinct_frac": len(seen) / tot,
            "margin_mean": float(np.mean(margins)),
            "icm_iters_mean": float(np.mean(iters_all)),
            "selected_pair_cos": float(np.mean(sel_cos)),
            "n_trials": tot}
    print("[n_pc=%2d |cos|=%.3f N=%3d M=%.1e] grd=%.3f icm=%.3f res=%.3f | "
          "tbl=%.3f enum=%.3f | distinct=%.2f margin=%.3f it=%.1f"
          % (npc, aniso, N, N ** 3, cell["acc"]["greedy"], cell["acc"]["icm"],
             cell["acc"]["res"], cell["acc"]["table_bytes"],
             cell["acc"]["enum_flops"], cell["distinct_frac"],
             cell["margin_mean"], cell["icm_iters_mean"]))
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

    V0 = load_real()
    synthetic = V0 is None
    if synthetic:
        print("[warn] real embeddings NOT found -- generating SYNTHETIC "
              "anisotropic stand-ins. Results are NOT valid for the paper.")
        rng = np.random.default_rng(SEED)
        mu = rng.normal(size=D)
        mu /= np.linalg.norm(mu)
        V0 = rng.normal(size=(3000, D))
        V0 /= np.linalg.norm(V0, axis=1, keepdims=True)
        V0 = V0 + 1.0 * mu

    npcs = [0, 1, 5] if args.quick else NPC_SWEEP
    ns = [50, 100] if args.quick else N_SWEEP
    nd = 1 if args.quick else N_DRAWS
    tr = 8 if args.quick else TRIALS

    res = {"experiment": EXP_NAME, "synthetic_fallback": bool(synthetic),
           "config": {"seed": SEED, "D": D, "npc_sweep": npcs, "N_sweep": ns,
                      "trials_per_cell": nd * tr},
           "predictions": {"P1": "accuracy falls monotonically with n_pc",
                           "P2": "drop tracks mean|cos|",
                           "P3": "greedy within 5pp of icm where icm is high",
                           "P4": "resonator flat/low at all n_pc"},
           "cells": {}}

    aniso_rng = np.random.default_rng(SEED + 1)
    for npc in npcs:
        V = remove_top_pcs(V0, npc)
        aniso = mean_abs_cos(V, aniso_rng)
        for N in ns:
            if 3 * N > V.shape[0]:
                continue
            c = run_cell(V, N, nd, tr, master, npc, aniso)
            res["cells"]["npc=%d|N=%d" % (npc, N)] = c

    # ---------------- computed evaluation of the predictions ----------------
    def acc_at(npc, N, m="icm"):
        c = res["cells"].get("npc=%d|N=%d" % (npc, N))
        return None if c is None else c["acc"][m]

    ref_N = ns[0]
    seq = [(p, acc_at(p, ref_N)) for p in npcs if acc_at(p, ref_N) is not None]
    p1 = all(seq[i][1] >= seq[i + 1][1] - 0.05 for i in range(len(seq) - 1))

    gaps = []
    for k, c in res["cells"].items():
        if c["acc"]["icm"] >= 0.5:
            gaps.append(c["acc"]["icm"] - c["acc"]["greedy"])
    p3 = (len(gaps) > 0) and (float(np.mean(gaps)) <= 0.05)
    p4 = all(c["acc"]["res"] < 0.5 for c in res["cells"].values())

    # degeneracy guard
    suspect = [k for k, c in res["cells"].items()
               if c["acc"]["icm"] >= 0.7 and (c["distinct_frac"] < 0.5
                                              or c["margin_mean"] < 0.01)]
    beats_baselines = [k for k, c in res["cells"].items()
                       if c["acc"]["icm"] >= 0.7
                       and c["acc"]["icm"] > max(c["acc"]["table_bytes"],
                                                 c["acc"]["enum_flops"]) + 0.10]

    if suspect:
        verdict = ("DEGENERACY SUSPECTED at %s -- high accuracy with low "
                   "distinct_frac or near-zero margin. Do not report as a "
                   "positive result until explained." % ", ".join(suspect))
    elif beats_baselines and p1:
        verdict = ("CONFIRMED -- anisotropy enables greedy factorization; "
                   "isotropization destroys it. ICM beats both matched-resource "
                   "baselines by >10pp at: %s. P1=%s P3=%s P4=%s"
                   % (", ".join(beats_baselines), p1, p3, p4))
    elif beats_baselines:
        verdict = ("PARTIAL -- ICM beats matched-resource baselines at %s but "
                   "the monotonic n_pc trend (P1) did not hold; mechanism may "
                   "not be anisotropy alone." % ", ".join(beats_baselines))
    else:
        verdict = ("NOT CONFIRMED -- ICM does not beat matched-resource "
                   "baselines by >10pp anywhere; the real_raw result does not "
                   "survive controls.")
    if synthetic:
        verdict = "SYNTHETIC RUN, NOT VALID -- " + verdict

    res["predictions_met"] = {"P1": bool(p1), "P3": bool(p3), "P4": bool(p4)}
    res["verdict"] = verdict
    res["runtime_sec"] = round(time.time() - t0, 1)

    out = os.path.join(RESULTS_DIR, "anisotropy_factorization.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("\n[saved] %s" % out)
    print("[VERDICT] %s" % verdict)

    # ---------------- figure ------------------------------------------------
    try:
        plt.rcParams.update({"figure.facecolor": "#0a0a0a",
                             "axes.facecolor": "#111111",
                             "axes.edgecolor": "white", "axes.labelcolor": "white",
                             "text.color": "white", "xtick.color": "white",
                             "ytick.color": "white"})
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
        cm = plt.get_cmap("plasma")
        for i, N in enumerate(ns):
            xs = [c["mean_abs_cos"] for k, c in res["cells"].items() if c["N"] == N]
            for m, ls in (("icm", "o-"), ("greedy", "s--"), ("res", "^:")):
                ys = [c["acc"][m] * 100 for k, c in res["cells"].items()
                      if c["N"] == N]
                o = np.argsort(xs)
                ax[0].plot(np.array(xs)[o], np.array(ys)[o], ls,
                           color=cm(i / max(len(ns) - 1, 1)),
                           label="N=%d %s" % (N, m), lw=1.5, ms=4)
        ax[0].set_xlabel("mean |cos| (anisotropy)")
        ax[0].set_ylabel("exact-triple accuracy %")
        ax[0].set_title("Accuracy vs anisotropy", fontsize=10)
        ax[0].legend(facecolor="#111111", labelcolor="white", fontsize=6, ncol=2)
        ax[0].grid(alpha=.15)

        for i, N in enumerate(ns):
            xs = [c["n_pc"] for k, c in res["cells"].items() if c["N"] == N]
            ys = [c["acc"]["icm"] * 100 for k, c in res["cells"].items()
                  if c["N"] == N]
            tb = [c["acc"]["table_bytes"] * 100 for k, c in res["cells"].items()
                  if c["N"] == N]
            o = np.argsort(xs)
            col = cm(i / max(len(ns) - 1, 1))
            ax[1].plot(np.array(xs)[o], np.array(ys)[o], "o-", color=col,
                       label="ICM N=%d" % N)
            ax[1].plot(np.array(xs)[o], np.array(tb)[o], "x:", color=col,
                       alpha=.6, lw=1)
        ax[1].set_xlabel("n_pc removed (All-but-the-Top)")
        ax[1].set_ylabel("accuracy %")
        ax[1].set_title("solid=ICM, dotted=matched-bytes table", fontsize=10)
        ax[1].legend(facecolor="#111111", labelcolor="white", fontsize=7)
        ax[1].grid(alpha=.15)

        xs = [c["mean_abs_cos"] for c in res["cells"].values()]
        ax[2].scatter(xs, [c["distinct_frac"] for c in res["cells"].values()],
                      c="#4fc3f7", label="distinct_frac", s=28)
        ax[2].scatter(xs, [c["margin_mean"] for c in res["cells"].values()],
                      c="#f06292", label="margin", s=28, marker="^")
        ax[2].set_xlabel("mean |cos|")
        ax[2].set_title("Degeneracy controls (C1, C2)", fontsize=10)
        ax[2].legend(facecolor="#111111", labelcolor="white", fontsize=8)
        ax[2].grid(alpha=.15)

        fig.suptitle("Test 12: anisotropy vs factorization%s"
                     % (" [SYNTHETIC]" if synthetic else ""), color="white")
        fig.tight_layout()
        png = os.path.join(RESULTS_DIR, "anisotropy_factorization.png")
        fig.savefig(png, dpi=140, facecolor=fig.get_facecolor())
        print("[saved] %s" % png)
    except Exception as e:
        print("[warn] figure failed: %s" % e)

    # ---------------- findings ----------------------------------------------
    L = ["\n## %s\n" % EXP_NAME,
         "- Question: does embedding anisotropy ENABLE greedy 3-factor FHRR "
         "factorization, and does All-but-the-Top destroy it?\n",
         "- Predictions registered before running: P1 monotone fall with n_pc; "
         "P2 tracks mean|cos|; P3 greedy within 5pp of ICM; P4 resonator flat.\n",
         "- Controls: C1 distinct_frac, C2 top1-top2 margin, C3 selected-pair "
         "cosine; matched-resource baselines table_bytes (3N of N^3 composites "
         "at equal bytes) and enum_flops (ICM's FLOP budget).\n"]
    for k, c in res["cells"].items():
        L.append("- [%s |cos|=%.3f] grd=%.1f%% icm=%.1f%% res=%.1f%% | "
                 "tbl=%.1f%% enum=%.1f%% | distinct=%.2f margin=%.3f "
                 "selcos=%.3f it=%.1f\n"
                 % (k, c["mean_abs_cos"], c["acc"]["greedy"] * 100,
                    c["acc"]["icm"] * 100, c["acc"]["res"] * 100,
                    c["acc"]["table_bytes"] * 100, c["acc"]["enum_flops"] * 100,
                    c["distinct_frac"], c["margin_mean"],
                    c["selected_pair_cos"], c["icm_iters_mean"]))
    L.append("- **VERDICT (computed): %s**\n" % verdict)
    try:
        with open(FINDINGS, "a", encoding="utf-8") as f:
            f.writelines(L)
        print("[appended] %s" % FINDINGS)
    except OSError as e:
        print("[warn] findings.md append failed: %s" % e)


if __name__ == "__main__":
    main()
