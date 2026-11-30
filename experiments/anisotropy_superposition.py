"""
Test 13 -- Superposition capacity under anisotropy.

CONTEXT: Test 12 found that RAW (anisotropic) nomic embeddings allow a single
3-factor FHRR composite to be factorized at 100% in ONE greedy sweep, up to
M = 1.25e8, while All-but-the-Top (n_pc >= 1) destroys this completely.
Mechanism: the dominant principal component acts as a shared CARRIER, so
unbinding by the codebook mean strips the common phase and the combinatorial
search collapses into three independent nearest-neighbour lookups.

THE QUESTION THIS TEST DECIDES: SAGE does not query a single composite --
it queries a MEMORY holding K bound facts in superposition. Does the carrier
mechanism survive superposition, or does it evaporate exactly where SAGE
needs it?

PRE-REGISTERED PREDICTIONS (recorded before execution):
  P1  Cued accuracy falls with K in every condition.
  P2  CRUX: anisotropy (n_pc=0) HURTS superposition relative to isotropic
      (n_pc=1), reversing its Test 12 advantage. Rationale: the carrier is
      shared by all K stored composites, so they add constructively while
      their unique parts average out; crosstalk scales with item similarity.
      If P2 is FALSE and raw still wins, the carrier story is incomplete and
      must be revised -- that outcome is informative, not a failure.
  P3  Overlapping codebooks underperform disjoint ones (role collisions).
  P4  The matched-bytes explicit table beats FHRR at every K tested.
      Stated up front so a loss is not spun after the fact.

PRIMARY METRIC: cued retrieval -- given (subject, relation), recover object.
  This is the operation SAGE actually performs.
SECONDARY: uncued full-triple recovery -- recover ANY of the K stored triples
  from the bare composite.

Chance level for both is reported explicitly (1/N and 1/N^3).

Run from SPHERE/sage_sphere (same folder as your data/ dir):
    python -u anisotropy_superposition.py --quick
    python -u anisotropy_superposition.py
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
K_SWEEP = [1, 2, 3, 5, 8, 12, 20, 32, 50]
N_VOCAB = [200, 500]
NPC = [0, 1]                      # raw (anisotropic) vs All-but-the-Top
CODEBOOK_MODES = ["disjoint", "overlap"]
N_DRAWS = 3
TRIALS = 20
T_MAX_ICM = 30
EPS = 1e-12

G1_ACC = 0.70                     # cued accuracy needed...
G1_K = 32                         # ...at K >= this (SAGE's existing R=32 wall)
BYTES_PER_COMPLEX = 16            # complex128
BYTES_PER_INDEX = 2               # uint16 index

RESULTS_DIR = "results"
DATA_PATH = os.path.join("data", "embeddings_cache.npz")
FINDINGS = "findings.md"
EXP_NAME = "Test 13 -- Superposition capacity under anisotropy"


# ------------------------------- primitives ---------------------------------
def phasor_norm(z):
    m = np.abs(z)
    return z / np.where(m < EPS, EPS, m)


def to_phasor(V):
    return phasor_norm(np.fft.fft(V.astype(np.float64), axis=-1))


def remove_top_pcs(V, n_pc):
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


# ------------------------------- retrieval ----------------------------------
def cued_retrieve(s, books, subj_i, rel_i):
    """Given (subject, relation) recover object. Returns (idx, margin)."""
    r = s * np.conj(books[0][subj_i]) * np.conj(books[1][rel_i])
    sc = (np.conj(books[2]) @ r).real
    o = np.argsort(sc)[::-1]
    denom = abs(float(sc[o[0]])) + EPS
    return int(o[0]), (float(sc[o[0]]) - float(sc[o[1]])) / denom


def uncued_icm(s, books, t_max=T_MAX_ICM):
    """Greedy/ICM recovery of one triple from the superposed memory."""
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


def table_capacity_acc(K):
    """Explicit index table holding the same bytes as one FHRR memory vector.
    FHRR memory = D complex128. Table entry = 3 uint16 indices."""
    cap = (D * BYTES_PER_COMPLEX) // (3 * BYTES_PER_INDEX)
    return min(1.0, cap / max(K, 1)), cap


# ------------------------------- cell ---------------------------------------
def run_cell(V, N, K, mode, npc, aniso, master, n_draws, trials):
    cued_ok = 0
    uncued_ok = 0
    tot = 0
    margins, seen = [], set()

    for _ in range(n_draws):
        rng = np.random.default_rng(master.integers(1 << 62))
        if mode == "disjoint":
            need = 3 * N
            sel = rng.choice(V.shape[0], size=need, replace=False)
            P = to_phasor(V[sel])
            books = [P[0:N], P[N:2 * N], P[2 * N:3 * N]]
        else:  # overlap: one shared vocabulary used for all three roles
            sel = rng.choice(V.shape[0], size=N, replace=False)
            P = to_phasor(V[sel])
            books = [P, P, P]

        for _ in range(trials):
            facts = [tuple(int(x) for x in rng.integers(0, N, size=3))
                     for _ in range(K)]
            s = np.zeros(D, dtype=complex)
            for f in facts:
                s = s + books[0][f[0]] * books[1][f[1]] * books[2][f[2]]

            q = facts[rng.integers(0, K)]
            got, mg = cued_retrieve(s, books, q[0], q[1])
            cued_ok += (got == q[2])
            margins.append(mg)

            tri = uncued_icm(s, books)
            uncued_ok += (tri in set(facts))
            seen.add(tri)
            tot += 1

    tbl_acc, tbl_cap = table_capacity_acc(K)
    cell = {"N": N, "K": K, "mode": mode, "n_pc": npc, "mean_abs_cos": aniso,
            "cued_acc": cued_ok / tot,
            "uncued_acc": uncued_ok / tot,
            "table_bytes_acc": tbl_acc, "table_capacity_facts": tbl_cap,
            "chance_cued": 1.0 / N, "chance_uncued": 1.0 / (N ** 3),
            "margin_mean": float(np.mean(margins)),
            "distinct_frac": len(seen) / tot,
            "n_trials": tot}
    print("[npc=%d |cos|=%.3f %-8s N=%3d K=%2d] cued=%.3f (chance %.4f) "
          "uncued=%.3f | tbl=%.3f | margin=%.3f distinct=%.2f"
          % (npc, aniso, mode, N, K, cell["cued_acc"], cell["chance_cued"],
             cell["uncued_acc"], tbl_acc, cell["margin_mean"],
             cell["distinct_frac"]))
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

    ks = [1, 3, 8, 20, 32] if args.quick else K_SWEEP
    ns = [200] if args.quick else N_VOCAB
    nd = 1 if args.quick else N_DRAWS
    tr = 10 if args.quick else TRIALS

    res = {"experiment": EXP_NAME,
           "config": {"seed": SEED, "D": D, "K_sweep": ks, "N_vocab": ns,
                      "npc": NPC, "modes": CODEBOOK_MODES,
                      "trials_per_cell": nd * tr,
                      "primary_metric": "cued retrieval (obj | subj, rel)",
                      "G1": {"acc": G1_ACC, "K": G1_K}},
           "predictions": {
               "P1": "cued accuracy falls with K everywhere",
               "P2": "CRUX: raw (n_pc=0) HURTS superposition vs isotropic",
               "P3": "overlap underperforms disjoint",
               "P4": "matched-bytes table beats FHRR at every K"},
           "cells": {}}

    aniso_rng = np.random.default_rng(SEED + 1)
    for npc in NPC:
        V = remove_top_pcs(V0, npc)
        aniso = mean_abs_cos(V, aniso_rng)
        for mode in CODEBOOK_MODES:
            for N in ns:
                need = 3 * N if mode == "disjoint" else N
                if need > V.shape[0]:
                    continue
                for K in ks:
                    c = run_cell(V, N, K, mode, npc, aniso, master, nd, tr)
                    res["cells"]["npc=%d|%s|N=%d|K=%d" % (npc, mode, N, K)] = c

    # --------------------------- computed evaluation ------------------------
    C = res["cells"]

    def get(npc, mode, N, K, f="cued_acc"):
        c = C.get("npc=%d|%s|N=%d|K=%d" % (npc, mode, N, K))
        return None if c is None else c[f]

    # P1: monotone-ish decline in K
    p1 = True
    for npc in NPC:
        for mode in CODEBOOK_MODES:
            for N in ns:
                seq = [get(npc, mode, N, K) for K in ks]
                seq = [x for x in seq if x is not None]
                if len(seq) >= 2 and seq[-1] > seq[0] + 0.05:
                    p1 = False

    # P2 (crux): does raw beat isotropic at matched (mode, N, K)?
    raw_wins, iso_wins, ties = 0, 0, 0
    for mode in CODEBOOK_MODES:
        for N in ns:
            for K in ks:
                a, b = get(0, mode, N, K), get(1, mode, N, K)
                if a is None or b is None:
                    continue
                if a > b + 0.05:
                    raw_wins += 1
                elif b > a + 0.05:
                    iso_wins += 1
                else:
                    ties += 1
    p2 = iso_wins > raw_wins          # P2 predicted isotropic to win

    # P3
    dis_wins = ov_wins = 0
    for npc in NPC:
        for N in ns:
            for K in ks:
                a, b = get(npc, "disjoint", N, K), get(npc, "overlap", N, K)
                if a is None or b is None:
                    continue
                if a > b + 0.05:
                    dis_wins += 1
                elif b > a + 0.05:
                    ov_wins += 1
    p3 = dis_wins > ov_wins

    # P4
    p4 = all(c["table_bytes_acc"] >= c["cued_acc"] for c in C.values())

    # G1: does anything reach 70% cued at K >= 32?
    g1_hits = [k for k, c in C.items()
               if c["K"] >= G1_K and c["cued_acc"] >= G1_ACC]
    best = max(C.values(), key=lambda c: c["cued_acc"]) if C else None

    if g1_hits:
        raw_hits = [k for k in g1_hits if k.startswith("npc=0|")]
        iso_hits = [k for k in g1_hits if k.startswith("npc=1|")]
        if raw_hits:
            who = ("RAW/anisotropic reaches it (%s) -- the Test 12 carrier "
                   "mechanism survives superposition." % ", ".join(raw_hits))
        else:
            who = ("ONLY the ISOTROPIC condition reaches it (%s). The Test 12 "
                   "carrier mechanism does NOT survive superposition: "
                   "anisotropy helps single-composite factorization and hurts "
                   "memory capacity. These are opposing regimes."
                   % ", ".join(iso_hits))
        verdict = ("REACHES WALL -- cued retrieval >=%.0f%% at K>=%d. %s"
                   % (G1_ACC * 100, G1_K, who))
    else:
        kmax = {}
        for k, c in C.items():
            if c["cued_acc"] >= G1_ACC:
                tag = "npc=%d|%s|N=%d" % (c["n_pc"], c["mode"], c["N"])
                kmax[tag] = max(kmax.get(tag, 0), c["K"])
        verdict = ("BELOW WALL -- no condition reaches %.0f%% cued at K>=%d. "
                   "Max K at >=%.0f%%: %s. Superposition, not factorization, "
                   "is the binding constraint for SAGE."
                   % (G1_ACC * 100, G1_K, G1_ACC * 100,
                      kmax if kmax else "none at any K"))
    verdict += ("  || P1=%s P2(crux, iso>raw)=%s [raw_wins=%d iso_wins=%d "
                "ties=%d] P3=%s P4=%s" % (p1, p2, raw_wins, iso_wins, ties,
                                          p3, p4))

    res["predictions_met"] = {"P1": bool(p1), "P2": bool(p2), "P3": bool(p3),
                              "P4": bool(p4),
                              "P2_detail": {"raw_wins": raw_wins,
                                            "iso_wins": iso_wins,
                                            "ties": ties}}
    res["verdict"] = verdict
    res["runtime_sec"] = round(time.time() - t0, 1)

    out = os.path.join(RESULTS_DIR, "anisotropy_superposition.json")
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
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
        styles = {(0, "disjoint"): ("#4fc3f7", "o-"),
                  (0, "overlap"): ("#4fc3f7", "s--"),
                  (1, "disjoint"): ("#f06292", "o-"),
                  (1, "overlap"): ("#f06292", "s--")}
        for (npc, mode), (col, ls) in styles.items():
            for N in ns:
                xs = [K for K in ks if get(npc, mode, N, K) is not None]
                ys = [get(npc, mode, N, K) * 100 for K in xs]
                if xs:
                    ax[0].plot(xs, ys, ls, color=col, lw=1.6, ms=4,
                               alpha=1.0 if N == ns[0] else 0.5,
                               label="npc=%d %s N=%d" % (npc, mode, N))
        ax[0].axhline(G1_ACC * 100, ls=":", c="white", alpha=.6)
        ax[0].axvline(G1_K, ls=":", c="#ffb74d", alpha=.8)
        ax[0].set_xscale("log")
        ax[0].set_xlabel("K facts superposed")
        ax[0].set_ylabel("cued retrieval accuracy %")
        ax[0].set_title("PRIMARY: object | (subject, relation)", fontsize=10)
        ax[0].legend(facecolor="#111111", labelcolor="white", fontsize=6)
        ax[0].grid(alpha=.15)

        for (npc, mode), (col, ls) in styles.items():
            for N in ns:
                xs = [K for K in ks
                      if get(npc, mode, N, K, "uncued_acc") is not None]
                ys = [get(npc, mode, N, K, "uncued_acc") * 100 for K in xs]
                if xs:
                    ax[1].plot(xs, ys, ls, color=col, lw=1.6, ms=4,
                               alpha=1.0 if N == ns[0] else 0.5)
        ax[1].set_xscale("log")
        ax[1].set_xlabel("K facts superposed")
        ax[1].set_ylabel("uncued full-triple accuracy %")
        ax[1].set_title("SECONDARY: recover any stored triple", fontsize=10)
        ax[1].grid(alpha=.15)

        fig.suptitle("Test 13: does the carrier mechanism survive superposition?",
                     color="white")
        fig.tight_layout()
        png = os.path.join(RESULTS_DIR, "anisotropy_superposition.png")
        fig.savefig(png, dpi=140, facecolor=fig.get_facecolor())
        print("[saved] %s" % png)
    except Exception as e:
        print("[warn] figure failed: %s" % e)

    # --------------------------- findings -----------------------------------
    L = ["\n## %s\n" % EXP_NAME,
         "- Decides whether Test 12's carrier mechanism survives the operation "
         "SAGE actually performs: querying a memory of K superposed facts.\n",
         "- PRIMARY metric: cued retrieval (object | subject, relation). "
         "SECONDARY: uncued full-triple recovery. Chance levels reported.\n",
         "- Predictions registered before running: P1 accuracy falls with K; "
         "P2 (CRUX) anisotropy HURTS superposition, reversing Test 12; "
         "P3 overlap < disjoint; P4 matched-bytes table beats FHRR at every K.\n"]
    for k, c in C.items():
        L.append("- [%s |cos|=%.3f] cued=%.1f%% (chance %.2f%%) uncued=%.1f%% | "
                 "tbl_bytes=%.1f%% (cap %d facts) | margin=%.3f distinct=%.2f\n"
                 % (k, c["mean_abs_cos"], c["cued_acc"] * 100,
                    c["chance_cued"] * 100, c["uncued_acc"] * 100,
                    c["table_bytes_acc"] * 100, c["table_capacity_facts"],
                    c["margin_mean"], c["distinct_frac"]))
    L.append("- **VERDICT (computed): %s**\n" % verdict)
    try:
        with open(FINDINGS, "a", encoding="utf-8") as f:
            f.writelines(L)
        print("[appended] %s" % FINDINGS)
    except OSError as e:
        print("[warn] findings.md append failed: %s" % e)


if __name__ == "__main__":
    main()
