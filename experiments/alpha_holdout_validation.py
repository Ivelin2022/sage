"""
Test 15 -- Held-out validation of the alpha optimum.

BACKGROUND (Test 14, real nomic, 3000 embeddings):
  alpha=1.00 |cos|=0.433  fact 0.978  cued@K32 0.311
  alpha=0.60 |cos|=0.219  fact 0.833  cued@K32 0.844   <- only alpha >=0.70 on both
  alpha=0.40 |cos|=0.110  fact 0.289  cued@K32 0.967
  Conclusion offered: ~20% residual anisotropy is optimal.

THREE PROBLEMS WITH THAT CONCLUSION, WHICH THIS TEST ADDRESSES:
  (1) IN-SAMPLE. alpha was chosen and evaluated on the same 3000 embeddings,
      and the PCA defining the "common" direction also saw all of them.
  (2) COARSE GRID. The cliff sits between alpha 0.50 (fact 0.633) and 0.60
      (fact 0.833). Two points bracket it; the optimum could be anywhere between.
  (3) NO UNCERTAINTY. A single argmax over a noisy curve is not an estimate.

PROTOCOL
  - Split the embeddings into two DISJOINT halves: FIT and HELD.
  - Compute the decomposition (mean + top-PC) on FIT ONLY, then APPLY that same
    mean and principal direction to HELD. HELD never informs the transform.
  - Sweep a FINE grid of alpha on both halves.
  - PAIRED DESIGN: identical codebook selections and identical query triples
    across every alpha, so alpha-to-alpha differences carry no draw noise.
  - Bootstrap the optimum over trials to get a CI on alpha*, not a point guess.

PRE-REGISTERED SUCCESS CRITERIA (set before running)
  S1  TRANSFER: performance at alpha*_FIT, measured on HELD, is >=0.70 on BOTH
      factorization and cued@K=32.
  S2  STABILITY: |alpha*_FIT - alpha*_HELD| <= 0.10.
  S3  PRECISION: the 95% bootstrap CI on alpha*_HELD spans <= 0.20.
  All three -> the optimum is a stable property, reportable as "alpha ~ X".
  S1 only  -> usable but imprecise; report a usable RANGE, not a point.
  S1 fails -> alpha is a fitted constant, not a property. Report Test 14 as
              in-sample only and drop the optimum claim.

Run from SPHERE/sage_sphere (folder containing data\\):
    python -u experiments\\alpha_holdout_validation.py --quick
    python -u experiments\\alpha_holdout_validation.py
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
ALPHAS = [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85, 1.00]
N_VOCAB = 150
K_GATE = 32
N_PC = 1
N_DRAWS = 4
TRIALS = 30
T_MAX_ICM = 30
THRESH = 0.70
N_BOOT = 2000
S2_TOL = 0.10
S3_SPAN = 0.20
EPS = 1e-12

RESULTS_DIR = "results"
DATA_PATH = os.path.join("data", "embeddings_cache.npz")
FINDINGS = "findings.md"
EXP_NAME = "Test 15 -- Held-out validation of the alpha optimum"


# ------------------------------- primitives ---------------------------------
def phasor_norm(z):
    m = np.abs(z)
    return z / np.where(m < EPS, EPS, m)


def to_phasor(V):
    return phasor_norm(np.fft.fft(V.astype(np.float64), axis=-1))


def unit(V):
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.where(n < EPS, EPS, n)


def fit_transform_basis(V_fit, n_pc=N_PC):
    """Learn mean + top principal directions from the FIT half only."""
    V = unit(V_fit)
    mu = V.mean(axis=0, keepdims=True)
    X = V - mu
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return mu, Vt[:n_pc]


def apply_basis(V, mu, P):
    """Split V into (common, unique) using a basis learned elsewhere."""
    V = unit(V)
    X = V - mu
    common = mu + X @ P.T @ P
    return common, V - common


def scaled(common, unique, alpha):
    return unit(unique + alpha * common)


def mean_abs_cos(V, rng, sample=500):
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
    return int(np.argmax((np.conj(books[2]) @ r).real))


# --------------------------- paired sweep over alpha ------------------------
def sweep_half(V_half, mu, P, alphas, N, n_draws, trials, master, tag):
    """PAIRED: identical index selections across every alpha."""
    common, unique = apply_basis(V_half, mu, P)
    Vs = {a: scaled(common, unique, a) for a in alphas}
    aniso_rng = np.random.default_rng(SEED + 7)
    aniso = {a: mean_abs_cos(Vs[a], aniso_rng) for a in alphas}

    fact = {a: [] for a in alphas}
    cued = {a: [] for a in alphas}

    for _ in range(n_draws):
        rng = np.random.default_rng(master.integers(1 << 62))
        sel = rng.choice(V_half.shape[0], size=3 * N, replace=False)
        specs = []
        for _ in range(trials):
            tri = tuple(int(x) for x in rng.integers(0, N, size=3))
            facts = [tuple(int(x) for x in rng.integers(0, N, size=3))
                     for _ in range(K_GATE)]
            qi = int(rng.integers(0, K_GATE))
            specs.append((tri, facts, qi))

        for a in alphas:
            Pp = to_phasor(Vs[a][sel])
            books = [Pp[0:N], Pp[N:2 * N], Pp[2 * N:3 * N]]
            for tri, facts, qi in specs:
                s1 = books[0][tri[0]] * books[1][tri[1]] * books[2][tri[2]]
                fact[a].append(uncued_icm(s1, books) == tri)
                sK = np.zeros(D, dtype=complex)
                for f in facts:
                    sK = sK + books[0][f[0]] * books[1][f[1]] * books[2][f[2]]
                q = facts[qi]
                cued[a].append(cued_retrieve(sK, books, q[0], q[1]) == q[2])

    F = np.array([fact[a] for a in alphas], dtype=int)      # (A, T)
    Cc = np.array([cued[a] for a in alphas], dtype=int)     # (A, T)
    obj = np.minimum(F.mean(axis=1), Cc.mean(axis=1))
    a_star = float(alphas[int(np.argmax(obj))])

    for i, a in enumerate(alphas):
        print("  [%s alpha=%.2f |cos|=%.3f] fact=%.3f cued@K%d=%.3f min=%.3f"
              % (tag, a, aniso[a], F[i].mean(), K_GATE, Cc[i].mean(), obj[i]))
    sys.stdout.flush()
    return {"alphas": alphas, "aniso": aniso, "F": F, "C": Cc,
            "fact_mean": F.mean(axis=1).tolist(),
            "cued_mean": Cc.mean(axis=1).tolist(),
            "objective": obj.tolist(), "alpha_star": a_star,
            "n_trials": int(F.shape[1])}


def bootstrap_alpha_star(F, Cc, alphas, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    T = F.shape[1]
    stars = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, T, size=T)
        o = np.minimum(F[:, idx].mean(axis=1), Cc[:, idx].mean(axis=1))
        stars[b] = alphas[int(np.argmax(o))]
    return (float(np.percentile(stars, 2.5)),
            float(np.percentile(stars, 97.5)),
            float(np.median(stars)))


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

    alphas = [0.40, 0.55, 0.70, 1.00] if args.quick else ALPHAS
    nd = 2 if args.quick else N_DRAWS
    tr = 12 if args.quick else TRIALS
    N = 100 if args.quick else N_VOCAB

    split = np.random.default_rng(SEED).permutation(V0.shape[0])
    half = V0.shape[0] // 2
    V_fit, V_held = V0[split[:half]], V0[split[half:]]
    print("[split] FIT %d embeddings | HELD %d embeddings (disjoint)"
          % (V_fit.shape[0], V_held.shape[0]))

    mu, P = fit_transform_basis(V_fit, N_PC)
    print("[basis] mean + top-%d PC learned on FIT only, applied to both\n" % N_PC)

    print("=== FIT half ===")
    R_fit = sweep_half(V_fit, mu, P, alphas, N, nd, tr, master, "FIT")
    print("\n=== HELD-OUT half ===")
    R_held = sweep_half(V_held, mu, P, alphas, N, nd, tr, master, "HELD")

    # ------------------------- criteria -------------------------------------
    a_fit, a_held = R_fit["alpha_star"], R_held["alpha_star"]
    i_fit = alphas.index(a_fit)
    held_fact_at_fit = R_held["fact_mean"][i_fit]
    held_cued_at_fit = R_held["cued_mean"][i_fit]

    s1 = (held_fact_at_fit >= THRESH) and (held_cued_at_fit >= THRESH)
    s2 = abs(a_fit - a_held) <= S2_TOL + 1e-9
    lo, hi, med = bootstrap_alpha_star(R_held["F"], R_held["C"], alphas,
                                       seed=SEED + 3)
    s3 = (hi - lo) <= S3_SPAN + 1e-9

    usable = [alphas[i] for i in range(len(alphas))
              if R_held["fact_mean"][i] >= THRESH
              and R_held["cued_mean"][i] >= THRESH]

    if s1 and s2 and s3:
        verdict = ("VALIDATED -- alpha* transfers. FIT alpha*=%.2f -> HELD "
                   "fact %.3f / cued %.3f; HELD alpha*=%.2f; bootstrap 95%% CI "
                   "[%.2f, %.2f]. Report the optimum as alpha ~ %.2f."
                   % (a_fit, held_fact_at_fit, held_cued_at_fit, a_held,
                      lo, hi, med))
    elif s1:
        verdict = ("USABLE BUT IMPRECISE -- alpha*_FIT transfers (HELD fact "
                   "%.3f / cued %.3f) but S2=%s S3=%s (CI [%.2f, %.2f]). "
                   "Report a RANGE, not a point. Usable alphas on HELD: %s"
                   % (held_fact_at_fit, held_cued_at_fit, s2, s3, lo, hi,
                      usable if usable else "none"))
    else:
        verdict = ("DOES NOT TRANSFER -- alpha*_FIT=%.2f gives only fact %.3f "
                   "/ cued %.3f on HELD. Test 14's optimum is an in-sample "
                   "fitted constant, not a property of the representation. "
                   "Drop the optimum claim; report Test 14 as in-sample only."
                   % (a_fit, held_fact_at_fit, held_cued_at_fit))
    verdict += "  || S1=%s S2=%s S3=%s" % (s1, s2, s3)

    res = {"experiment": EXP_NAME,
           "config": {"seed": SEED, "D": D, "N": N, "n_pc": N_PC,
                      "alphas": alphas, "K_gate": K_GATE, "threshold": THRESH,
                      "trials_per_alpha": R_fit["n_trials"],
                      "paired_design": True,
                      "basis_learned_on": "FIT half only"},
           "criteria": {"S1_transfer": bool(s1), "S2_stability": bool(s2),
                        "S3_precision": bool(s3),
                        "alpha_star_fit": a_fit, "alpha_star_held": a_held,
                        "held_at_fit_alpha": {"factorization": held_fact_at_fit,
                                              "cued": held_cued_at_fit},
                        "bootstrap_ci_held": [lo, hi], "bootstrap_median": med,
                        "usable_alphas_held": usable},
           "fit": {k: v for k, v in R_fit.items() if k not in ("F", "C")},
           "held": {k: v for k, v in R_held.items() if k not in ("F", "C")},
           "verdict": verdict, "runtime_sec": round(time.time() - t0, 1)}

    out = os.path.join(RESULTS_DIR, "alpha_holdout_validation.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("\n[saved] %s" % out)
    print("[VERDICT] %s" % verdict)

    # ------------------------- figure ---------------------------------------
    try:
        plt.rcParams.update({"figure.facecolor": "#0a0a0a",
                             "axes.facecolor": "#111111",
                             "axes.edgecolor": "white", "axes.labelcolor": "white",
                             "text.color": "white", "xtick.color": "white",
                             "ytick.color": "white"})
        fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
        for R, nm, st in ((R_fit, "FIT", "-"), (R_held, "HELD", "--")):
            ax[0].plot(alphas, np.array(R["fact_mean"]) * 100, "o" + st,
                       color="#4fc3f7", alpha=1.0 if nm == "FIT" else .55,
                       label="factorization %s" % nm)
            ax[0].plot(alphas, np.array(R["cued_mean"]) * 100, "s" + st,
                       color="#f06292", alpha=1.0 if nm == "FIT" else .55,
                       label="cued@K%d %s" % (K_GATE, nm))
        ax[0].axhline(THRESH * 100, ls=":", c="white", alpha=.6)
        ax[0].set_xlabel("alpha (0 = All-but-the-Top, 1 = raw)")
        ax[0].set_ylabel("accuracy %")
        ax[0].set_title("Fine grid, FIT vs HELD-OUT", fontsize=10)
        ax[0].legend(facecolor="#111111", labelcolor="white", fontsize=7)
        ax[0].grid(alpha=.15)

        ax[1].plot(alphas, np.array(R_fit["objective"]) * 100, "o-",
                   color="#ba68c8", label="FIT")
        ax[1].plot(alphas, np.array(R_held["objective"]) * 100, "s--",
                   color="#81c784", label="HELD")
        ax[1].axvspan(lo, hi, color="#ffb74d", alpha=.18,
                      label="95%% CI on alpha* [%.2f, %.2f]" % (lo, hi))
        ax[1].axhline(THRESH * 100, ls=":", c="white", alpha=.6)
        ax[1].set_xlabel("alpha")
        ax[1].set_ylabel("min(factorization, cued@K%d) %%" % K_GATE)
        ax[1].set_title("Max-min objective + bootstrap CI", fontsize=10)
        ax[1].legend(facecolor="#111111", labelcolor="white", fontsize=7)
        ax[1].grid(alpha=.15)

        fig.suptitle("Test 15: does the alpha optimum survive held-out data?",
                     color="white")
        fig.tight_layout()
        png = os.path.join(RESULTS_DIR, "alpha_holdout_validation.png")
        fig.savefig(png, dpi=140, facecolor=fig.get_facecolor())
        print("[saved] %s" % png)
    except Exception as e:
        print("[warn] figure failed: %s" % e)

    # ------------------------- findings -------------------------------------
    L = ["\n## %s\n" % EXP_NAME,
         "- Addresses three weaknesses in Test 14: in-sample alpha selection, "
         "coarse grid across the cliff, and no uncertainty on the optimum.\n",
         "- Protocol: disjoint FIT/HELD split; mean + top-%d PC learned on FIT "
         "ONLY and applied to both; paired design (identical index selections "
         "across alphas); %d-resample bootstrap on alpha*.\n" % (N_PC, N_BOOT),
         "- Criteria registered before running: S1 transfer (HELD >=%.0f%% on "
         "both at alpha*_FIT); S2 |alpha*_FIT - alpha*_HELD| <= %.2f; "
         "S3 bootstrap CI span <= %.2f.\n" % (THRESH * 100, S2_TOL, S3_SPAN)]
    for nm, R in (("FIT", R_fit), ("HELD", R_held)):
        for i, a in enumerate(alphas):
            L.append("- [%s alpha=%.2f |cos|=%.3f] fact=%.1f%% cued@K%d=%.1f%% "
                     "min=%.1f%%\n"
                     % (nm, a, R["aniso"][a], R["fact_mean"][i] * 100, K_GATE,
                        R["cued_mean"][i] * 100, R["objective"][i] * 100))
    L.append("- **VERDICT (computed): %s**\n" % verdict)
    try:
        with open(FINDINGS, "a", encoding="utf-8") as f:
            f.writelines(L)
        print("[appended] %s" % FINDINGS)
    except OSError as e:
        print("[warn] findings.md append failed: %s" % e)


if __name__ == "__main__":
    main()
