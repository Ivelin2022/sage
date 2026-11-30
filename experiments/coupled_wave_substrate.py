r"""
TEST 16 - COUPLED-WAVE SUBSTRATE: does fixed spatial coupling beat plain cosine?
================================================================================
Ivelin Likov / SAGE. Run from:  ...\SPHERE\sage_sphere
    python coupled_wave_substrate.py

PRE-REGISTRATION (written before running; do not edit after seeing results)
--------------------------------------------------------------------------
QUESTION
    SAGE's 3D substrate is currently decorative: points are independent, so no
    signal can travel between them. If we couple neighbouring points with a
    FIXED, UNTRAINED law (a graph Laplacian built from spatial adjacency) and
    propagate a query through the medium, does retrieval improve over plain
    cosine?

WHY THIS IS NOT A RERUN OF THE CLOSED WAVE-PROPAGATION NEGATIVE
    The earlier negative used DIFFUSION, exp(-tau*L), which is monotonically
    low-pass and therefore *must* oversmooth. That result stands and is
    replicated here as the DIFFUSION arm. The new arm is the true WAVE
    operator, cos(tau*sqrt(L)), which is oscillatory, not low-pass: it inverts
    some spectral bands rather than attenuating all of them. If diffusion
    fails and wave also fails, propagation is closed permanently.

STRUCTURAL HONESTY
    A fixed untrained coupling is a fixed linear filter. Propagated retrieval
    is therefore retrieval under kernel f(L) instead of the identity. tau=0
    reduces EXACTLY to plain cosine (asserted in code). The entire bet reduces
    to one question: does the wave kernel align with semantics better than the
    identity kernel? Nothing here can beat cosine "for free".

SUBSTRATES (the controlled contrast)
    CUBE   - coords = PCA-3, min-max scaled into the unit cube. RETAINS radial
             magnitude along PC1, i.e. carrier strength is part of position.
    SPHERE - coords = PCA-3 projected to unit norm. DISCARDS radial magnitude,
             i.e. carrier stripped, direction only.
    SHUFFLE- cube coords randomly permuted across items. NEGATIVE control:
             coupling with no semantic meaning. MUST NOT win.
    ORACLE - graph built from true kNN in the FULL 768-d space, bypassing the
             3D substrate entirely. POSITIVE control / power check. It is not a
             SAGE proposal (it needs the full embeddings, so it cannot be the
             substrate) but it upper-bounds what ANY fixed coupling can buy.
             Its role is to disambiguate a null result:
               ORACLE wins, CUBE/SPHERE lose -> propagation works, the 3D
                   geometry is simply the wrong graph. Substrate is the problem.
               ORACLE also loses -> propagation itself buys nothing over cosine
                   at any graph. Stronger, more final negative.

TASK
    Noisy-query top-1 retrieval. Take stored item i, corrupt with Gaussian
    noise at level sigma, retrieve. Correct iff argmax == i. Propagation can
    only help if spatial neighbours are semantic neighbours, i.e. if the
    geometry means something.

BASELINES (matched-resource, all within the same sweep)
    B0  tau = 0                -> plain cosine on raw embeddings (HARD baseline)
    B1  SHUFFLE substrate      -> coupling without semantics (null)
    B2  uncoupled              -> identical to B0 by construction

PROTOCOL
    Items split into disjoint FIT and HELD halves (1500 / 1500). PCA basis
    learned on FIT ONLY and applied to both. tau* selected on FIT, then
    evaluated once on HELD. Same protocol as the validated alpha sweep.

GO GATE (all four must hold)
    G1  Interior optimum: tau* > 0 on the FIT half.
    G2  On HELD, best tau beats tau=0 by >= 5.0 percentage points top-1
        accuracy at some sigma.
    G3  Bootstrap 95% CI on that gap excludes zero.
    G4  SHUFFLE control does not beat tau=0 by >= 5.0pp at the same sigma.

NO-GO / FALSIFIED
    If tau* == 0 for both CUBE and SPHERE across all sigma, the fixed-coupling
    substrate adds nothing over cosine. The 3D geometry is then closed
    permanently, not merely unproven, and this file is the record of it.
    Report the negative; do not tune the operator to rescue it.
================================================================================
"""

import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ config ---
DATA_PATH   = os.path.join("data", "embeddings_cache.npz")
NPZ_KEY     = "embs"
RESULTS_DIR = "results"
SEED        = 0

K_NEIGHBOURS = 6                                   # spatial degree of coupling
TAUS         = np.round(np.arange(0.0, 3.01, 0.1), 2)
# Noise levels are CALIBRATED, not hardcoded: we solve for the sigma that drives
# plain cosine to each target accuracy. Propagation can only demonstrate anything
# in the band where cosine is actually failing; at 100% baseline the test has no
# power. Targets are fixed blind, before seeing any propagated result.
ACC_TARGETS  = [0.90, 0.70, 0.50, 0.30]
N_QUERIES    = 400                                 # queries per (arm, sigma)
N_BOOT       = 2000
GAP_GATE_PP  = 5.0                                 # G2 threshold

SUBSTRATES = ["CUBE", "SPHERE", "SHUFFLE", "ORACLE"]
SIGMAS     = []                                    # filled by calibration
OPERATORS  = ["WAVE", "DIFFUSION"]


# ------------------------------------------------------------------- utils ---
def l2norm(x, axis=-1, eps=1e-12):
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)


def pca_basis(X, n_components=3):
    """Learn a PCA basis on X. Returns (mean, components[n_components, D])."""
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    # economy SVD; rows of Vt are principal directions, descending
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, Vt[:n_components]


def place(X, mu, comps, substrate, rng):
    """Map embeddings to substrate coordinates used for building the graph."""
    if substrate == "ORACLE":
        return X                                    # full 768-d, positive control
    C = (X - mu) @ comps.T                          # (N, 3) PCA scores
    if substrate == "SPHERE":
        return l2norm(C, axis=1)                    # direction only, carrier stripped
    lo, hi = C.min(axis=0, keepdims=True), C.max(axis=0, keepdims=True)
    cube = (C - lo) / (hi - lo + 1e-12)             # unit cube, carrier retained
    if substrate == "SHUFFLE":
        return cube[rng.permutation(cube.shape[0])]  # negative control
    return cube


def knn_adjacency(coords, k):
    """Symmetric binary kNN adjacency in substrate space, no self-loops."""
    n = coords.shape[0]
    sq = (coords ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (coords @ coords.T)
    np.fill_diagonal(d2, np.inf)
    idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
    A = np.zeros((n, n), dtype=np.float64)
    A[np.repeat(np.arange(n), k), idx.ravel()] = 1.0
    A = np.maximum(A, A.T)                          # symmetrise
    return A


def laplacian_eig(A):
    """Eigendecomposition of the symmetric normalised Laplacian. lam in [0, 2]."""
    deg = A.sum(axis=1)
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L = np.eye(A.shape[0]) - (dinv[:, None] * A * dinv[None, :])
    L = 0.5 * (L + L.T)                             # kill numerical asymmetry
    lam, U = np.linalg.eigh(L)
    return np.clip(lam, 0.0, None), U


def spectral_filter(lam, tau, operator):
    """f(lambda). Both operators satisfy f(0)=1, so tau=0 is exactly identity."""
    if operator == "WAVE":
        return np.cos(tau * np.sqrt(lam))           # oscillatory, NOT low-pass
    return np.exp(-tau * lam)                       # diffusion, low-pass


# -------------------------------------------------------------- experiment ---

def calibrate_sigmas(Xn, q_idx, rng, targets=ACC_TARGETS):
    """Bisect sigma so plain-cosine top-1 accuracy hits each target."""
    D = Xn.shape[1]
    nz = rng.standard_normal((q_idx.size, D)) / np.sqrt(D)

    def acc(sigma):
        Q = l2norm(Xn[q_idx] + sigma * nz, axis=1)
        return float(((Q @ Xn.T).argmax(axis=1) == q_idx).mean())

    hi = 1.0
    while acc(hi) > min(targets) and hi < 512.0:
        hi *= 2.0

    out = []
    for t in targets:
        lo, h = 0.0, hi
        for _ in range(28):
            mid = 0.5 * (lo + h)
            if acc(mid) > t:
                lo = mid
            else:
                h = mid
        out.append(round(0.5 * (lo + h), 4))
    return out


def run_arm(Xn, coords, q_idx, noise_bank):
    """
    Returns hit[sigma][operator] -> bool array (n_taus, n_queries) of top-1 hits.
    Accuracy is the row mean; the full matrix is kept for the paired bootstrap.
    Query similarities are propagated as s' = U diag(f(lam)) U^T s.
    """
    A = knn_adjacency(coords, K_NEIGHBOURS)
    lam, U = laplacian_eig(A)

    out = {}
    for si, sigma in enumerate(SIGMAS):
        Q = l2norm(Xn[q_idx] + sigma * noise_bank[si], axis=1)   # (Q, D)
        S = Q @ Xn.T                                             # (Q, N) cosine
        St = S @ U                                               # project once
        cos_hit = (S.argmax(axis=1) == q_idx)

        out[sigma] = {}
        for operator in OPERATORS:
            hits = np.empty((len(TAUS), q_idx.size), dtype=bool)
            for ti, tau in enumerate(TAUS):
                Sp = (St * spectral_filter(lam, tau, operator)[None, :]) @ U.T
                hits[ti] = (Sp.argmax(axis=1) == q_idx)
            out[sigma][operator] = hits

            if TAUS[0] == 0.0:                                   # tau=0 == cosine
                gap = abs(hits[0].mean() - cos_hit.mean())
                assert gap <= 1.5 / q_idx.size, (
                    f"tau=0 must reduce to plain cosine (gap {gap:.4f})")
    return out


def bootstrap_gap(correct_best, correct_base, rng, n_boot=N_BOOT):
    """95% CI on the paired accuracy gap, in percentage points."""
    n = correct_best.size
    gaps = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, n, n)
        gaps[b] = correct_best[s].mean() - correct_base[s].mean()
    return 100.0 * np.percentile(gaps, [2.5, 97.5])



def make_plot(results, path):
    """tau sweep per substrate/operator; tau=0 is the plain-cosine baseline."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    colours = {"CUBE": "#4fc3f7", "SPHERE": "#ffb74d",
               "SHUFFLE": "#9e9e9e", "ORACLE": "#81c784"}

    for r, operator in enumerate(OPERATORS):
        for c, sigma in enumerate([SIGMAS[0], SIGMAS[-1]]):
            ax = axes[r, c]
            for sub in SUBSTRATES:
                acc = 100.0 * np.array(results["HELD"][sub][str(sigma)][operator])
                ax.plot(TAUS, acc, color=colours[sub], lw=2,
                        ls="--" if sub in ("SHUFFLE", "ORACLE") else "-",
                        label=sub)
                base = 100.0 * results["HELD"][sub][str(sigma)][operator][0]
            ax.axhline(base, color="#ef5350", lw=1, ls=":",
                       label="cosine (tau=0)")
            ax.set_title(f"{operator}  sigma={sigma:.2f}  (HELD)", fontsize=11)
            ax.set_ylabel("top-1 accuracy (%)")
            ax.grid(alpha=0.15)
            if r == 1:
                ax.set_xlabel("tau  (coupling strength; 0 = uncoupled)")
    axes[0, 0].legend(fontsize=8, framealpha=0.2)
    fig.suptitle("Test 16 - fixed coupled-wave substrate vs plain cosine",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        raise SystemExit(
            f"Embeddings not found at {DATA_PATH}\n"
            f"cwd = {os.getcwd()}\n"
            "Run this from the sage_sphere folder, not from where the script lives."
        )

    X = np.load(DATA_PATH)[NPZ_KEY].astype(np.float64)
    N = X.shape[0]
    print(f"loaded {X.shape} from {DATA_PATH}")

    # disjoint FIT / HELD halves
    perm = rng.permutation(N)
    fit_idx, held_idx = perm[: N // 2], perm[N // 2:]
    X_fit, X_held = X[fit_idx], X[held_idx]

    # everything lives in L2-normalised space, including the PCA basis
    Xn_fit, Xn_held = l2norm(X_fit, 1), l2norm(X_held, 1)

    # PCA basis learned on FIT ONLY, applied to both halves
    mu, comps = pca_basis(Xn_fit, 3)
    D = X.shape[1]

    global SIGMAS
    SIGMAS = calibrate_sigmas(Xn_fit,
                              np.random.default_rng(SEED + 3).choice(
                                  Xn_fit.shape[0], min(N_QUERIES, Xn_fit.shape[0]),
                                  replace=False),
                              np.random.default_rng(SEED + 4))
    print("calibrated sigmas (cosine ~ "
          + ", ".join(f"{100*t:.0f}%" for t in ACC_TARGETS) + "): "
          + ", ".join(f"{s_:.2f}" for s_ in SIGMAS))

    results, hits = {}, {}
    for half_name, Xn in (("FIT", Xn_fit), ("HELD", Xn_held)):
        n = Xn.shape[0]
        qrng = np.random.default_rng(SEED + 1)
        q_idx = qrng.choice(n, size=min(N_QUERIES, n), replace=False)
        noise_bank = [qrng.standard_normal((q_idx.size, D)) / np.sqrt(D)
                      for _ in SIGMAS]

        results[half_name], hits[half_name] = {}, {}
        for substrate in SUBSTRATES:
            coords = place(Xn, mu, comps, substrate,
                           np.random.default_rng(SEED + 7))
            hits[half_name][substrate] = run_arm(Xn, coords, q_idx, noise_bank)
            results[half_name][substrate] = {
                str(sg): {op: hits[half_name][substrate][sg][op]
                          .mean(axis=1).tolist() for op in OPERATORS}
                for sg in SIGMAS
            }
            print(f"  {half_name:4s} {substrate:8s} done  ({time.time()-t0:.0f}s)")

    # -------------------------------------------------------------- verdict --
    print("\n" + "=" * 74)
    print("VERDICT")
    print("=" * 74)

    verdict_lines, any_go = [], False
    oracle_gain = 0.0
    for substrate in ["CUBE", "SPHERE", "ORACLE"]:
        for operator in OPERATORS:
            for sigma in SIGMAS:
                fit_acc  = np.array(results["FIT"][substrate][str(sigma)][operator])
                held_acc = np.array(results["HELD"][substrate][str(sigma)][operator])

                ti_star = int(fit_acc.argmax())
                tau_star = float(TAUS[ti_star])
                gap_pp = 100.0 * (held_acc[ti_star] - held_acc[0])

                shuf = np.array(results["HELD"]["SHUFFLE"][str(sigma)][operator])
                shuf_gap = 100.0 * (shuf.max() - shuf[0])

                h = hits["HELD"][substrate][sigma][operator]
                lo, hi = bootstrap_gap(h[ti_star], h[0],
                                       np.random.default_rng(SEED + 11))

                g1 = tau_star > 0.0
                g2 = gap_pp >= GAP_GATE_PP
                g3 = lo > 0.0
                g4 = shuf_gap < GAP_GATE_PP
                ok = g1 and g2 and g3 and g4
                if substrate == "ORACLE":
                    oracle_gain = max(oracle_gain, gap_pp)
                    ok = False              # positive control, not a SAGE claim
                any_go |= ok

                line = (f"{substrate:6s} {operator:9s} sigma={sigma:.2f}  "
                        f"tau*={tau_star:.1f}  "
                        f"cosine={100*held_acc[0]:5.1f}%  "
                        f"best={100*held_acc[ti_star]:5.1f}%  "
                        f"gap={gap_pp:+5.1f}pp CI[{lo:+.1f},{hi:+.1f}]  "
                        f"shuf={shuf_gap:+5.1f}pp  "
                        f"[{'GO' if ok else 'no'}]")
                print(line)
                verdict_lines.append(line)

    if any_go:
        headline = ("GO - fixed coupling on the 3D substrate beats plain cosine; "
                    "the geometry carries retrievable signal")
    elif oracle_gain >= GAP_GATE_PP:
        headline = (f"NO-GO (substrate) - propagation works on the ORACLE graph "
                    f"(+{oracle_gain:.1f}pp) but not on CUBE/SPHERE. The wave "
                    f"machinery is fine; the 3D placement is the wrong graph.")
    else:
        headline = (f"NO-GO (propagation) - even the ORACLE graph gains only "
                    f"{oracle_gain:+.1f}pp. Fixed coupling buys nothing over "
                    f"cosine at any graph. Wave propagation closed permanently.")
    print("\n" + headline)

    payload = {
        "test": "16_coupled_wave_substrate",
        "config": {"k": K_NEIGHBOURS, "taus": TAUS.tolist(), "acc_targets": ACC_TARGETS, "sigmas": SIGMAS,
                   "n_queries": N_QUERIES, "seed": SEED, "gate_pp": GAP_GATE_PP},
        "results": results,
        "verdict": headline,
        "oracle_gain_pp": round(oracle_gain, 2),
        "lines": verdict_lines,
        "runtime_s": round(time.time() - t0, 1),
    }
    out_json = os.path.join(RESULTS_DIR, "test16_coupled_wave.json")
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    with open("findings.md", "a", encoding="utf-8") as f:
        f.write("\n\n## Test 16 - Coupled-Wave Substrate (cube vs sphere)\n\n")
        f.write(f"**{headline}**\n\n```\n" + "\n".join(verdict_lines) + "\n```\n")

    png = os.path.join(RESULTS_DIR, "test16_coupled_wave.png")
    make_plot(results, png)

    print(f"\nwrote {out_json}, {png}, appended findings.md  "
          f"({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
