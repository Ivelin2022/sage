"""
Test 11 -- Resonator Network factorization (PRE-REGISTERED, see
resonator_preregistration.md). Gradient-free factorization of a 3-factor FHRR
composite vs ICM / greedy / FLOP-matched enumeration, on ideal and real
(nomic) codebooks.

Run from SPHERE/sage_sphere:
    python -u experiments/resonator_factorization.py

Conventions: ASCII prints, utf-8, Agg, dark theme, saves results/*.json+png,
appends findings.md entry with a COMPUTED verdict.
"""

import os
import json
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------- pre-registered config ------------------------
SEED = 42
D = 768
T_MAX = 100
PATIENCE = 3                      # decoded triple stable this many iters -> stop
N_SWEEP = [50, 100, 200, 500]
N_DRAWS = 5                       # independent codebook draws per (cond, N)
TRIALS_PER_DRAW = 40              # -> 200 trials per (cond, N)
CONDITIONS = ["ideal", "real_raw", "real_iso"]
GATE_MIN_N = 100                  # gate evaluated at N >= this
GATE_DELTA_PP = 10.0              # resonator - ICM >= +10pp
GATE_ABS_ACC = 0.70               # resonator absolute >= 70%
SANITY_IDEAL_ACC = 0.90           # ideal @ N=100 below this -> implementation suspect
N_BOOT = 10000
EPS = 1e-12

RESULTS_DIR = "results"
DATA_PATH = os.path.join("data", "embeddings_cache.npz")
FINDINGS = "findings.md"
EXP_NAME = "Test 11 -- Resonator factorization (pre-registered)"


# ----------------------------- FHRR primitives ------------------------------
def phasor_norm(z):
    """Project complex array to unit modulus elementwise."""
    m = np.abs(z)
    m[m < EPS] = EPS
    return z / m


def to_phasor(V):
    """Real vectors (n, D) -> unit phasors (n, D) via FFT phases.
    NOTE (pre-registered): conjugate-symmetric -> effective dof ~ D/2."""
    Z = np.fft.fft(V.astype(np.float64), axis=-1)
    return phasor_norm(Z)


def rand_phasor(rng, n, d):
    return np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(n, d)))


def sims(C, r):
    """Similarity of residual r (D,) against codebook C (N, D)."""
    return (np.conj(C) @ r).real / C.shape[1]


def all_but_the_top(V, n_pc=1):
    """Mu, Bhat & Viswanath 2018. Mean-center, remove top n_pc PCs, renorm."""
    X = V - V.mean(axis=0, keepdims=True)
    # top principal directions via SVD of centered matrix
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = Vt[:n_pc]                              # (n_pc, D)
    X = X - X @ P.T @ P
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n < EPS] = EPS
    return X / n


# ----------------------------- contenders -----------------------------------
def decode(books, ests):
    return tuple(int(np.argmax(sims(books[i], ests[i]))) for i in range(3))


def run_resonator(s, books, t_max=T_MAX, patience=PATIENCE):
    """Soft resonator. Returns (decoded triple, iters_used)."""
    ests = [phasor_norm(b.sum(axis=0)) for b in books]
    last, stable = None, 0
    for t in range(1, t_max + 1):
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            r = s * np.conj(ests[j]) * np.conj(ests[k])
            w = np.conj(books[i]) @ r              # (N,)
            ests[i] = phasor_norm(books[i].T @ w)
        dec = decode(books, ests)
        if dec == last:
            stable += 1
            if stable >= patience:
                return dec, t
        else:
            last, stable = dec, 0
    return last, t_max


def run_icm(s, books, t_max=T_MAX, patience=PATIENCE, one_sweep=False):
    """Hard alternating argmax (iterated conditional modes). Same init/stop.
    one_sweep=True -> the 'greedy' contender."""
    ests = [phasor_norm(b.sum(axis=0)) for b in books]
    idx = [None, None, None]
    last, stable = None, 0
    for t in range(1, t_max + 1):
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            r = s * np.conj(ests[j]) * np.conj(ests[k])
            idx[i] = int(np.argmax(sims(books[i], r)))
            ests[i] = books[i][idx[i]]
        dec = tuple(idx)
        if one_sweep:
            return dec, 1
        if dec == last:
            stable += 1
            if stable >= patience:
                return dec, t
        else:
            last, stable = dec, 0
    return last, t_max


def run_subset(s, books, m, rng):
    """FLOP-matched random enumeration over m random triples."""
    N = books[0].shape[0]
    m = max(1, int(m))
    i1 = rng.integers(0, N, size=m)
    i2 = rng.integers(0, N, size=m)
    i3 = rng.integers(0, N, size=m)
    cand = books[0][i1] * books[1][i2] * books[2][i3]      # (m, D)
    sc = (np.conj(cand) @ s).real / cand.shape[1]
    b = int(np.argmax(sc))
    return (int(i1[b]), int(i2[b]), int(i3[b]))


# ----------------------------- stats -----------------------------------------
def paired_bootstrap_ci(a, b, n_boot=N_BOOT, seed=0):
    """95% CI of mean(a) - mean(b), paired."""
    rng = np.random.default_rng(seed)
    d = a.astype(np.float64) - b.astype(np.float64)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mcnemar_exact(a, b):
    """Exact binomial McNemar on discordant pairs (two-sided)."""
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n = n01 + n10
    if n == 0:
        return 1.0, n10, n01
    k = min(n01, n10)
    # two-sided exact binomial, p=0.5
    from math import comb
    tail = sum(comb(n, x) for x in range(0, k + 1)) * (0.5 ** n)
    p = min(1.0, 2.0 * tail)
    return float(p), n10, n01


# ----------------------------- data ------------------------------------------
def load_real_embeddings():
    if not os.path.exists(DATA_PATH):
        return None
    z = np.load(DATA_PATH, allow_pickle=True)
    V = None
    for key in z.keys():
        arr = z[key]
        if (isinstance(arr, np.ndarray) and arr.ndim == 2
                and arr.dtype != object and arr.shape[1] == D):
            V = np.asarray(arr, dtype=np.float64)
            print("[data] using npz key '%s' shape %s" % (key, str(arr.shape)))
            break
    if V is None:
        print("[warn] no (n, %d) float array found in %s; keys=%s"
              % (D, DATA_PATH, list(z.keys())))
        return None
    n = np.linalg.norm(V, axis=1, keepdims=True)
    n[n < EPS] = EPS
    return V / n


# ----------------------------- experiment ------------------------------------
def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    master = np.random.default_rng(SEED)

    V_raw = load_real_embeddings()
    if V_raw is None:
        print("[warn] %s not found -- running IDEAL condition only." % DATA_PATH)
        conditions = ["ideal"]
        V_iso = None
    else:
        conditions = list(CONDITIONS)
        V_iso = all_but_the_top(V_raw, n_pc=1)
        print("[data] real embeddings: %d x %d (iso: All-but-the-Top D=1)"
              % (V_raw.shape[0], V_raw.shape[1]))

    results = {"experiment": EXP_NAME,
               "config": {"seed": SEED, "D": D, "T_max": T_MAX,
                          "N_sweep": N_SWEEP, "draws": N_DRAWS,
                          "trials_per_draw": TRIALS_PER_DRAW,
                          "gate": {"min_N": GATE_MIN_N,
                                   "delta_pp": GATE_DELTA_PP,
                                   "abs_acc": GATE_ABS_ACC}},
               "cells": {}}

    for cond in conditions:
        for N in N_SWEEP:
            need = 3 * N
            if cond != "ideal" and V_raw is not None and need > V_raw.shape[0]:
                print("[skip] %s N=%d needs %d rows > %d available"
                      % (cond, N, need, V_raw.shape[0]))
                continue

            corr = {m: [] for m in ["resonator", "icm", "greedy", "subset"]}
            fac_corr = {m: [] for m in ["resonator", "icm"]}
            iters_res, iters_icm = [], []

            for draw in range(N_DRAWS):
                rng = np.random.default_rng(master.integers(1 << 62))
                if cond == "ideal":
                    books = [rand_phasor(rng, N, D) for _ in range(3)]
                else:
                    V = V_raw if cond == "real_raw" else V_iso
                    sel = rng.choice(V.shape[0], size=need, replace=False)
                    P = to_phasor(V[sel])
                    books = [P[0:N], P[N:2 * N], P[2 * N:3 * N]]

                for _ in range(TRIALS_PER_DRAW):
                    tri = tuple(int(x) for x in rng.integers(0, N, size=3))
                    s = books[0][tri[0]] * books[1][tri[1]] * books[2][tri[2]]

                    d_res, t_res = run_resonator(s, books)
                    d_icm, t_icm = run_icm(s, books)
                    d_grd, _ = run_icm(s, books, one_sweep=True)
                    m_budget = t_res * (2 * N + 3)          # FLOP-matched (see prereg)
                    d_sub = run_subset(s, books, m_budget, rng)

                    corr["resonator"].append(d_res == tri)
                    corr["icm"].append(d_icm == tri)
                    corr["greedy"].append(d_grd == tri)
                    corr["subset"].append(d_sub == tri)
                    fac_corr["resonator"].append(
                        sum(int(a == b) for a, b in zip(d_res, tri)) / 3.0)
                    fac_corr["icm"].append(
                        sum(int(a == b) for a, b in zip(d_icm, tri)) / 3.0)
                    iters_res.append(t_res)
                    iters_icm.append(t_icm)

            a = np.array(corr["resonator"], dtype=int)
            b = np.array(corr["icm"], dtype=int)
            lo, hi = paired_bootstrap_ci(a, b, seed=SEED + N)
            p_mc, n10, n01 = mcnemar_exact(a, b)

            cell = {"acc": {m: float(np.mean(corr[m])) for m in corr},
                    "factor_acc": {m: float(np.mean(fac_corr[m])) for m in fac_corr},
                    "iters_mean": {"resonator": float(np.mean(iters_res)),
                                   "icm": float(np.mean(iters_icm))},
                    "res_vs_icm": {"delta": float(a.mean() - b.mean()),
                                   "ci95": [lo, hi], "mcnemar_p": p_mc,
                                   "n10_res_only": n10, "n01_icm_only": n01},
                    "n_trials": int(len(a))}
            results["cells"]["%s|N=%d" % (cond, N)] = cell

            print("[%s N=%3d] res=%.3f icm=%.3f greedy=%.3f subset=%.3f "
                  "| d=%+.3f CI[%.3f,%.3f] p=%.2e | iters res=%.1f icm=%.1f"
                  % (cond, N, cell["acc"]["resonator"], cell["acc"]["icm"],
                     cell["acc"]["greedy"], cell["acc"]["subset"],
                     cell["res_vs_icm"]["delta"], lo, hi, p_mc,
                     cell["iters_mean"]["resonator"], cell["iters_mean"]["icm"]))

    # ------------------------- pre-registered verdict ------------------------
    sanity_ok = True
    key_ideal = "ideal|N=%d" % GATE_MIN_N
    if key_ideal in results["cells"]:
        sanity_ok = results["cells"][key_ideal]["acc"]["resonator"] >= SANITY_IDEAL_ACC

    go_cells = []
    if "real_iso" in conditions:
        for N in [n for n in N_SWEEP if n >= GATE_MIN_N]:
            k = "real_iso|N=%d" % N
            if k not in results["cells"]:
                continue
            c = results["cells"][k]
            ok = (c["res_vs_icm"]["delta"] * 100.0 >= GATE_DELTA_PP
                  and c["res_vs_icm"]["ci95"][0] > 0.0
                  and c["res_vs_icm"]["mcnemar_p"] < 0.05
                  and c["acc"]["resonator"] >= GATE_ABS_ACC)
            if ok:
                go_cells.append(k)

    if not sanity_ok:
        verdict = "IMPLEMENTATION SUSPECT (ideal N=%d below %.0f%%) -- debug before verdict" \
                  % (GATE_MIN_N, SANITY_IDEAL_ACC * 100)
    elif go_cells:
        verdict = "GO -- gate met at: %s" % ", ".join(go_cells)
    elif "real_iso" in conditions:
        verdict = "NO-GO -- resonator does not beat ICM per pre-registered gate on real_iso"
    else:
        verdict = "INCOMPLETE -- real embeddings missing; ideal-only run"

    results["sanity_ok"] = bool(sanity_ok)
    results["verdict"] = verdict
    results["runtime_sec"] = round(time.time() - t0, 1)

    out_json = os.path.join(RESULTS_DIR, "resonator_factorization.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n[saved] %s" % out_json)
    print("[VERDICT] %s" % verdict)

    # ------------------------- figure ---------------------------------------
    plt.rcParams.update({"figure.facecolor": "#0a0a0a", "axes.facecolor": "#111111",
                         "axes.edgecolor": "white", "axes.labelcolor": "white",
                         "text.color": "white", "xtick.color": "white",
                         "ytick.color": "white"})
    fig, axes = plt.subplots(1, len(conditions), figsize=(5.2 * len(conditions), 4.4),
                             squeeze=False)
    colors = {"resonator": "#4fc3f7", "icm": "#ffb74d",
              "greedy": "#e57373", "subset": "#9e9e9e"}
    for ax, cond in zip(axes[0], conditions):
        for m in ["resonator", "icm", "greedy", "subset"]:
            xs, ys = [], []
            for N in N_SWEEP:
                k = "%s|N=%d" % (cond, N)
                if k in results["cells"]:
                    xs.append(N)
                    ys.append(results["cells"][k]["acc"][m] * 100)
            ax.plot(xs, ys, "o-", color=colors[m], label=m)
        ax.axhline(GATE_ABS_ACC * 100, ls=":", c="white", lw=1, alpha=0.6)
        ax.set_xscale("log")
        ax.set_xticks(N_SWEEP)
        ax.set_xticklabels([str(n) for n in N_SWEEP])
        ax.set_ylim(-2, 102)
        ax.set_title(cond, color="white")
        ax.set_xlabel("N per codebook (search space = N^3)")
        ax.grid(alpha=0.15)
    axes[0][0].set_ylabel("exact-triple accuracy %")
    axes[0][0].legend(facecolor="#111111", labelcolor="white")
    fig.suptitle("Resonator vs ICM/greedy/FLOP-matched enumeration (D=%d)" % D,
                 color="white")
    fig.tight_layout()
    out_png = os.path.join(RESULTS_DIR, "resonator_factorization.png")
    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    print("[saved] %s" % out_png)

    # ------------------------- findings.md append ---------------------------
    lines = ["\n## %s\n" % EXP_NAME]
    lines.append("- Task: factor s = e1(*)e2(*)e3, disjoint codebooks, no superposition. "
                 "D=%d (real phasors: effective dof ~D/2), T_max=%d, %d trials/cell.\n"
                 % (D, T_MAX, N_DRAWS * TRIALS_PER_DRAW))
    for k, c in results["cells"].items():
        lines.append("- [%s] res=%.1f%% icm=%.1f%% greedy=%.1f%% subset=%.1f%% | "
                     "res-icm=%+.1fpp CI[%+.1f,%+.1f] McNemar p=%.2e | "
                     "iters res=%.1f\n"
                     % (k, c["acc"]["resonator"] * 100, c["acc"]["icm"] * 100,
                        c["acc"]["greedy"] * 100, c["acc"]["subset"] * 100,
                        c["res_vs_icm"]["delta"] * 100,
                        c["res_vs_icm"]["ci95"][0] * 100,
                        c["res_vs_icm"]["ci95"][1] * 100,
                        c["res_vs_icm"]["mcnemar_p"],
                        c["iters_mean"]["resonator"]))
    lines.append("- **VERDICT (computed vs pre-registered gate): %s**\n" % verdict)
    try:
        with open(FINDINGS, "a", encoding="utf-8") as f:
            f.writelines(lines)
        print("[appended] %s" % FINDINGS)
    except OSError as e:
        print("[warn] could not append findings.md: %s" % e)


if __name__ == "__main__":
    main()

