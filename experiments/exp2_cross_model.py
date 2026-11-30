"""
EXP2 -- Cross-model replication of the alpha optimum
=====================================================

PRE-REGISTRATION: see EXP2_preregistration.md (written 2026-09-28, before any
run). The criteria below are copied from it and must not be edited after
results exist.

Question
    Test 15 validated alpha* = 0.60 (CI [0.55, 0.60]) on nomic-embed-text only.
    Does alpha* VARY across embedding models while the GEOMETRY at the optimum
    (IsoScore) stays fixed?

Models (all 768-D, so embedding dimension is held exactly constant)
    nomic-embed-text v1.5   contrastive      (existing cache; Test 15's data)
    bge-base-en-v1.5        contrastive
    e5-base-v2              contrastive
    all-mpnet-base-v2       contrastive
    bert-base-uncased       masked LM, mean-pooled
    gpt2 (small)            autoregressive, mean-pooled
    Identical 3000-word vocabulary, identical order, for every model.

Protocol: Test 15, UNCHANGED, per model. The primitives, solvers, paired
sweep and bootstrap below are copied verbatim from alpha_holdout_validation.py.
Every model gets a fresh master RNG with Test 15's seed, so every model sees
identical splits, codebook selections and query triples.

Criteria (fixed in advance)
    G0  SANITY: nomic alpha*_HELD in [0.55, 0.60]. Else nothing is interpreted.
    INCLUSION (per model): Test 15 S1 -- at alpha*_FIT, HELD factorization and
        cued@32 both >= 0.70. Failing models are reported as
        "no workable alpha window", not dropped silently.
    U1  alpha* VARIES: range of alpha*_HELD across included models >= 0.20.
    U2  GEOMETRY FIXED (AMENDED 2026-09-28, see pre-registration):
        coefficient of variation of the MEAN-VECTOR NORM ||mean(X)|| of the
        HELD unit vectors at alpha*_HELD <= 0.15, AND smaller than the CV of
        the raw (alpha=1.0) mean-vector norm across the same models.
        Reason: IsoScore is computed on centred data and is therefore blind
        to the mean offset, which is what alpha predominantly scales.
    SECONDARY: Spearman rho(raw IsoScore, alpha*_HELD) >= 0.6 (unchanged),
        plus rho(raw mean-vector norm, alpha*_HELD), reported.

Outcomes
    U1 & U2         -> universal law (target geometry, model-specific alpha)
    not U1, U2      -> alpha ~ constant across models
    not U2          -> optimum is model-specific; drop universality
    < 4 included    -> inconclusive

Run (PowerShell, from anywhere inside the project):
    pip install sentence-transformers
    python -u exp2_cross_model.py --quick          # ~smoke test
    python -u exp2_cross_model.py                  # full run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# ─────────────────────────── project root ──────────────────────────────────
MARKERS = ("findings.md", "cube_core_v3_torch.py", "MEMORY.md", ".git")


def find_project_root(start: Path) -> Path:
    cur = start.resolve()
    for c in [cur, *cur.parents]:
        if any((c / m).exists() for m in MARKERS):
            return c
    return cur


ROOT = find_project_root(Path(__file__).parent)
RESULTS_DIR = ROOT / "results_substrates"
EMB_DIR = ROOT / "data" / "exp2_embeddings"
ALPHA_DIR = ROOT / "data" / "exp2_alpha_star"
FINDINGS = ROOT / "findings_substrates.md"

# ─────────────────── Test 15 config (VERBATIM — do not edit) ────────────────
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

# ─────────────────── EXP2 criteria (from the pre-registration) ─────────────
G0_RANGE = (0.55, 0.60)
U1_MIN_RANGE = 0.20
U2_MAX_CV = 0.15
RHO_MIN = 0.6
MIN_INCLUDED = 4

MODELS = {
    # name: (hf_id, loader, text_prefix)
    "nomic": (None, "cache", ""),
    "bge-base": ("BAAI/bge-base-en-v1.5", "st", ""),
    "e5-base": ("intfloat/e5-base-v2", "st", "query: "),
    "mpnet-base": ("sentence-transformers/all-mpnet-base-v2", "st", ""),
    "bert-base": ("bert-base-uncased", "mean", ""),
    "gpt2": ("gpt2", "mean", ""),
}
CONTRASTIVE = {"nomic", "bge-base", "e5-base", "mpnet-base"}


# ═══════════════ Test 15 primitives (VERBATIM) ═════════════════════════════
def phasor_norm(z):
    m = np.abs(z)
    return z / np.where(m < EPS, EPS, m)


def to_phasor(V):
    return phasor_norm(np.fft.fft(V.astype(np.float64), axis=-1))


def unit(V):
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.where(n < EPS, EPS, n)


def fit_transform_basis(V_fit, n_pc=N_PC):
    V = unit(V_fit)
    mu = V.mean(axis=0, keepdims=True)
    X = V - mu
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return mu, Vt[:n_pc]


def apply_basis(V, mu, P):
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


def sweep_half(V_half, mu, P, alphas, N, n_draws, trials, master, tag):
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

    F = np.array([fact[a] for a in alphas], dtype=int)
    Cc = np.array([cued[a] for a in alphas], dtype=int)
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
# ═══════════════ end of verbatim Test 15 code ══════════════════════════════


# ─────────────────────────── IsoScore ──────────────────────────────────────
def isoscore(X: np.ndarray) -> float:
    """
    IsoScore (Rudman, Gillman, Rayne & Eickhoff, ACL Findings 2022),
    Algorithm 1. 0 = all variance in one direction, 1 = perfectly isotropic.
    Basis-independent: computed in the PCA basis of the point cloud.
    """
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    cov = np.cov(X, rowvar=False)
    var = np.clip(np.linalg.eigvalsh(cov), 0.0, None)   # PCA-basis variances
    n = var.shape[0]
    var_hat = np.sqrt(n) * var / max(np.linalg.norm(var), EPS)
    delta = np.linalg.norm(var_hat - 1.0) / np.sqrt(2 * (n - np.sqrt(n)))
    phi = (n - delta ** 2 * (n - np.sqrt(n))) ** 2 / n ** 2
    return float((n * phi - 1) / (n - 1))


def mean_vector_norm(X: np.ndarray) -> float:
    """||mean of unit vectors||. The uncentred offset that alpha scales and
    that the (uncentred) FFT phasor mapping sees. For unit vectors,
    E[cos] over distinct pairs ~ ||mean||^2."""
    return float(np.linalg.norm(unit(np.asarray(X, np.float64)).mean(axis=0)))


def top_eig_fraction(X: np.ndarray) -> float:
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    var = np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False)), 0.0, None)
    return float(var.max() / max(var.sum(), EPS))


# ─────────────────────────── embeddings ────────────────────────────────────
def find_nomic_cache(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        return p
    hits = [p for p in ROOT.rglob("embeddings_cache.npz")
            if "venv" not in p.parts and "exp2_embeddings" not in p.parts]
    if not hits:
        raise SystemExit("[FATAL] embeddings_cache.npz not found under "
                         f"{ROOT}. Pass --cache <path>.")
    return hits[0]


def load_nomic(path: Path):
    z = np.load(path, allow_pickle=True)
    words = [str(w) for w in z["words"]]
    V = np.asarray(z["embs"], dtype=np.float64)
    assert V.shape == (len(words), D), V.shape
    return words, V


def embed_model(name: str, words: list[str], device: str) -> np.ndarray:
    """Embed the SAME word list with a HuggingFace model. Cached to disk."""
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    out = EMB_DIR / f"{name}.npz"
    if out.exists():
        z = np.load(out, allow_pickle=True)
        if [str(w) for w in z["words"]] == words:
            print(f"[embed] {name}: cached {out.name}")
            return np.asarray(z["embs"], dtype=np.float64)
        print(f"[embed] {name}: cached vocabulary differs — re-embedding")

    hf_id, loader, prefix = MODELS[name]
    texts = [prefix + w for w in words]
    t0 = time.time()

    if loader == "st":
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(hf_id, device=device)
        V = m.encode(texts, batch_size=128, convert_to_numpy=True,
                     normalize_embeddings=False, show_progress_bar=False)
    else:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(hf_id)
        if tok.pad_token is None:                     # GPT-2 has none
            tok.pad_token = tok.eos_token
        model = AutoModel.from_pretrained(hf_id).to(device).eval()
        chunks = []
        with torch.no_grad():
            for i in range(0, len(texts), 128):
                b = tok(texts[i:i + 128], padding=True, truncation=True,
                        return_tensors="pt").to(device)
                h = model(**b).last_hidden_state
                mask = b["attention_mask"].unsqueeze(-1).float()
                chunks.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy())
        V = np.concatenate(chunks)

    V = np.asarray(V, dtype=np.float64)
    if V.shape != (len(words), D):
        raise SystemExit(f"[FATAL] {name} produced {V.shape}, expected "
                         f"({len(words)}, {D}). Dimension must be held fixed.")
    np.savez(out, words=np.array(words, dtype=object), embs=V.astype(np.float32))
    print(f"[embed] {name}: {V.shape} in {time.time() - t0:.1f}s -> {out.name}")
    return V


# ─────────────────────────── one model ─────────────────────────────────────
def run_model(name: str, V0: np.ndarray, words: list[str], quick: bool) -> dict:
    t0 = time.time()
    alphas = [0.40, 0.55, 0.70, 1.00] if quick else ALPHAS
    nd = 2 if quick else N_DRAWS
    tr = 12 if quick else TRIALS
    N = 100 if quick else N_VOCAB

    master = np.random.default_rng(SEED)                 # identical per model
    split = np.random.default_rng(SEED).permutation(V0.shape[0])
    half = V0.shape[0] // 2
    V_fit, V_held = V0[split[:half]], V0[split[half:]]

    mu, P = fit_transform_basis(V_fit, N_PC)
    print(f"\n=== {name} — FIT ===")
    R_fit = sweep_half(V_fit, mu, P, alphas, N, nd, tr, master, f"{name} FIT")
    print(f"=== {name} — HELD ===")
    R_held = sweep_half(V_held, mu, P, alphas, N, nd, tr, master,
                        f"{name} HELD")

    a_fit, a_held = R_fit["alpha_star"], R_held["alpha_star"]
    i_fit = alphas.index(a_fit)
    hf, hc = R_held["fact_mean"][i_fit], R_held["cued_mean"][i_fit]
    s1 = (hf >= THRESH) and (hc >= THRESH)
    s2 = abs(a_fit - a_held) <= S2_TOL + 1e-9
    lo, hi, med = bootstrap_alpha_star(R_held["F"], R_held["C"], alphas,
                                       seed=SEED + 3)
    s3 = (hi - lo) <= S3_SPAN + 1e-9

    # isotropy on HELD, at every alpha
    common, unique = apply_basis(V_held, mu, P)
    iso = {a: isoscore(scaled(common, unique, a)) for a in alphas}
    topfrac = {a: top_eig_fraction(scaled(common, unique, a)) for a in alphas}
    mnorm = {a: mean_vector_norm(scaled(common, unique, a)) for a in alphas}

    # save the alpha*-transformed vocabulary for the later sphere-vs-cube test
    if not quick:
        ALPHA_DIR.mkdir(parents=True, exist_ok=True)
        c_all, u_all = apply_basis(V0, mu, P)
        np.savez(ALPHA_DIR / f"{name}.npz",
                 words=np.array(words, dtype=object),
                 embs=scaled(c_all, u_all, a_held).astype(np.float32),
                 alpha_star=a_held)

    return {
        "model": name,
        "contrastive": name in CONTRASTIVE,
        "alpha_star_fit": a_fit, "alpha_star_held": a_held,
        "held_at_fit_alpha": {"factorization": hf, "cued": hc},
        "S1": bool(s1), "S2": bool(s2), "S3": bool(s3),
        "bootstrap_ci_held": [lo, hi], "bootstrap_median": med,
        "alpha_star_at_grid_edge": a_held in (alphas[0], alphas[-1]),
        "isoscore_raw": iso[1.0] if 1.0 in iso else iso[alphas[-1]],
        "isoscore_at_alpha_star": iso[a_held],
        "isoscore_by_alpha": {str(a): v for a, v in iso.items()},
        "mean_norm_raw": mnorm[alphas[-1]],
        "mean_norm_at_alpha_star": mnorm[a_held],
        "mean_norm_by_alpha": {str(a): v for a, v in mnorm.items()},
        "top_eig_frac_raw": topfrac[alphas[-1]],
        "top_eig_frac_at_alpha_star": topfrac[a_held],
        "mean_abs_cos_raw": R_held["aniso"][alphas[-1]],
        "mean_abs_cos_at_alpha_star": R_held["aniso"][a_held],
        "fit": {k: v for k, v in R_fit.items() if k not in ("F", "C")},
        "held": {k: v for k, v in R_held.items() if k not in ("F", "C")},
        "runtime_sec": round(time.time() - t0, 1),
    }


def _worker(args):
    name, path, words, quick = args
    V = np.asarray(np.load(path, allow_pickle=True)["embs"], dtype=np.float64)
    return run_model(name, V, words, quick)


# ─────────────────────────── verdict ───────────────────────────────────────
def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def cv(x):
    x = np.asarray(x, dtype=float)
    return float(x.std() / abs(x.mean())) if abs(x.mean()) > EPS else float("inf")


def verdict(per_model: dict, quick: bool) -> dict:
    out = {}
    nomic = per_model.get("nomic")
    g0 = (nomic is not None
          and G0_RANGE[0] - 1e-9 <= nomic["alpha_star_held"] <= G0_RANGE[1] + 1e-9)
    out["G0_nomic_reproduces_test15"] = bool(g0)
    out["nomic_alpha_star_held"] = nomic["alpha_star_held"] if nomic else None

    included = [m for m, r in per_model.items() if r["S1"]]
    excluded = [m for m, r in per_model.items() if not r["S1"]]
    out["included"] = included
    out["no_workable_alpha_window"] = excluded

    if len(included) >= 2:
        a = [per_model[m]["alpha_star_held"] for m in included]
        mn_star = [per_model[m]["mean_norm_at_alpha_star"] for m in included]
        mn_raw = [per_model[m]["mean_norm_raw"] for m in included]
        iso_raw = [per_model[m]["isoscore_raw"] for m in included]
        iso_star = [per_model[m]["isoscore_at_alpha_star"] for m in included]
        rng_a = max(a) - min(a)
        cv_star, cv_raw = cv(mn_star), cv(mn_raw)
        rho = spearman(iso_raw, a)
        out.update({
            "alpha_star_range": round(rng_a, 3),
            "cv_mean_norm_at_alpha_star": round(cv_star, 4),
            "cv_mean_norm_raw": round(cv_raw, 4),
            "cv_isoscore_at_alpha_star_reported": round(cv(iso_star), 4),
            "cv_isoscore_raw_reported": round(cv(iso_raw), 4),
            "spearman_rho_raw_iso_vs_alpha_star": round(rho, 3),
            "spearman_rho_raw_mean_norm_vs_alpha_star_reported":
                round(spearman(mn_raw, a), 3),
            "U1_alpha_varies": bool(rng_a >= U1_MIN_RANGE - 1e-9),
            "U2_geometry_fixed": bool(cv_star <= U2_MAX_CV and cv_star < cv_raw),
            "secondary_rho_pass": bool(rho >= RHO_MIN),
        })
    else:
        out.update({"U1_alpha_varies": None, "U2_geometry_fixed": None,
                    "secondary_rho_pass": None})

    if quick:
        call = "QUICK MODE — smoke test only, not a result"
    elif not g0:
        call = ("PIPELINE FAILURE — nomic did not reproduce Test 15 "
                f"(alpha*_HELD={out['nomic_alpha_star_held']}). "
                "No cross-model result is interpretable.")
    elif len(included) < MIN_INCLUDED:
        call = (f"INCONCLUSIVE — only {len(included)} of {len(per_model)} "
                f"models have a workable alpha window (need {MIN_INCLUDED}).")
    elif out["U1_alpha_varies"] and out["U2_geometry_fixed"]:
        call = ("UNIVERSAL LAW — alpha* varies across models but the mean-vector norm at "
                "the optimum is fixed. The optimum is a target geometry.")
    elif out["U2_geometry_fixed"]:
        call = "CONSTANT ALPHA — alpha* ~ constant across models; one value transfers."
    else:
        call = ("MODEL-SPECIFIC — geometry at the optimum is not fixed. Report "
                "alpha* per model; drop the universality claim.")
    out["outcome"] = call
    return out


# ─────────────────────────── plot ──────────────────────────────────────────
def make_plot(per_model: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(per_model)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

    for m in names:
        r = per_model[m]
        al = r["held"]["alphas"]
        style = "-" if r["contrastive"] else "--"
        ax[0].plot(al, r["held"]["objective"], style, marker="o", label=m)
    ax[0].axhline(THRESH, ls=":", c="grey")
    ax[0].set_xlabel("alpha (0 = remove common component, 1 = raw)")
    ax[0].set_ylabel("min(factorization, cued@32), HELD")
    ax[0].set_title("Objective per model")
    ax[0].legend(fontsize=7)

    x = np.arange(len(names))
    a_star = [per_model[m]["alpha_star_held"] for m in names]
    ci = np.array([per_model[m]["bootstrap_ci_held"] for m in names])
    err = np.vstack([np.array(a_star) - ci[:, 0], ci[:, 1] - np.array(a_star)])
    colors = ["tab:green" if per_model[m]["S1"] else "tab:red" for m in names]
    ax[1].bar(x, a_star, color=colors, alpha=.75)
    ax[1].errorbar(x, a_star, yerr=np.clip(err, 0, None), fmt="none", c="k",
                   capsize=3)
    ax[1].set_xticks(x, names, rotation=30, ha="right", fontsize=8)
    ax[1].set_ylabel("alpha* (HELD) with 95% bootstrap CI")
    ax[1].set_title("U1: does alpha* vary? (red = no workable window)")

    raw = [per_model[m]["mean_norm_raw"] for m in names]
    star = [per_model[m]["mean_norm_at_alpha_star"] for m in names]
    w = 0.38
    ax[2].bar(x - w / 2, raw, w, label="raw (alpha=1)", color="tab:grey")
    ax[2].bar(x + w / 2, star, w, label="at alpha*", color="tab:blue")
    ax[2].set_xticks(x, names, rotation=30, ha="right", fontsize=8)
    ax[2].set_ylabel("mean-vector norm (HELD)")
    ax[2].set_title("U2: is geometry at the optimum fixed?")
    ax[2].legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"[out] {path}")


# ─────────────────────────── main ──────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="Test 15's quick settings. Smoke test only.")
    ap.add_argument("--cache", default=None,
                    help="Path to nomic embeddings_cache.npz (auto-found).")
    ap.add_argument("--models", default=",".join(MODELS),
                    help="Comma-separated subset (for smoke tests only; the "
                         "pre-registered run uses all six).")
    ap.add_argument("--workers", type=int, default=3,
                    help="Models evaluated in parallel (CPU processes).")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no_findings", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in names:
        if m not in MODELS:
            raise SystemExit(f"[FATAL] unknown model '{m}'. Options: {list(MODELS)}")
    partial = set(names) != set(MODELS)
    if partial and not args.quick:
        print("[warn] model subset on a full run — result is NOT the "
              "pre-registered experiment.")

    try:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:
        device = args.device or "cpu"

    cache = find_nomic_cache(args.cache)
    words, V_nomic = load_nomic(cache)
    print(f"[data] nomic cache {cache}  {V_nomic.shape}  words={len(words)}")

    # 1. embed everything first (GPU, sequential), cache to disk
    paths = {}
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    for m in names:
        if MODELS[m][1] == "cache":
            p = EMB_DIR / "nomic.npz"
            np.savez(p, words=np.array(words, dtype=object),
                     embs=V_nomic.astype(np.float32))
        else:
            embed_model(m, words, device)
            p = EMB_DIR / f"{m}.npz"
        paths[m] = p

    # 2. Test 15 protocol per model (CPU, parallel across models)
    jobs = [(m, str(paths[m]), words, args.quick) for m in names]
    per_model = {}
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(_worker, jobs):
                per_model[r["model"]] = r
                print(f"[done] {r['model']}: alpha*_HELD={r['alpha_star_held']:.2f} "
                      f"S1={r['S1']} |mean| raw={r['mean_norm_raw']:.3f} "
                      f"at alpha*={r['mean_norm_at_alpha_star']:.3f} "
                      f"({r['runtime_sec']}s)")
    else:
        for j in jobs:
            r = _worker(j)
            per_model[r["model"]] = r
    per_model = {m: per_model[m] for m in names}

    v = verdict(per_model, args.quick)

    print("\n=== PER MODEL ===")
    for m, r in per_model.items():
        print(f"{m:11s} alpha*_FIT={r['alpha_star_fit']:.2f} "
              f"alpha*_HELD={r['alpha_star_held']:.2f} "
              f"CI=[{r['bootstrap_ci_held'][0]:.2f},{r['bootstrap_ci_held'][1]:.2f}] "
              f"S1={r['S1']!s:5s} "
              f"Iso raw={r['isoscore_raw']:.3f} "
              f"|mean| raw={r['mean_norm_raw']:.3f} *={r['mean_norm_at_alpha_star']:.3f}"
              + ("  [alpha* at grid edge]" if r["alpha_star_at_grid_edge"] else ""))
    print("\n=== VERDICT ===")
    for k, val in v.items():
        print(f"  {k}: {val}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    tag = "_quick" if args.quick else ""
    blob = {
        "experiment": "EXP2 cross-model replication of the alpha optimum",
        "quick": args.quick, "model_subset": partial,
        "nomic_cache": str(cache),
        "config": {"seed": SEED, "D": D, "alphas": ALPHAS, "n_vocab": N_VOCAB,
                   "K_gate": K_GATE, "n_pc": N_PC, "n_draws": N_DRAWS,
                   "trials": TRIALS, "threshold": THRESH, "n_boot": N_BOOT},
        "criteria": {"G0_range": G0_RANGE, "U1_min_range": U1_MIN_RANGE,
                     "U2_max_cv": U2_MAX_CV, "rho_min": RHO_MIN,
                     "min_included": MIN_INCLUDED},
        "verdict": v,
        "per_model": per_model,
        "runtime_sec": round(time.time() - t0, 1),
    }
    jpath = RESULTS_DIR / f"exp2_cross_model{tag}_{stamp}.json"
    jpath.write_text(json.dumps(blob, indent=2, default=float))
    print(f"[out] {jpath}")
    make_plot(per_model, RESULTS_DIR / f"exp2_cross_model{tag}_{stamp}.png")

    if not args.quick and not partial and not args.no_findings:
        lines = [f"\n## EXP2 — Cross-model replication of the alpha optimum "
                 f"({time.strftime('%Y-%m-%d')})\n",
                 f"- Results: `{jpath.name}`. Pre-registration: "
                 f"`EXP2_preregistration.md`.\n"]
        for m, r in per_model.items():
            lines.append(
                f"- {m}: alpha*_HELD={r['alpha_star_held']:.2f} "
                f"CI [{r['bootstrap_ci_held'][0]:.2f}, "
                f"{r['bootstrap_ci_held'][1]:.2f}], S1={r['S1']}, "
                f"IsoScore raw {r['isoscore_raw']:.3f}, mean-vector norm "
                f"{r['mean_norm_raw']:.3f} -> {r['mean_norm_at_alpha_star']:.3f} "
                f"at alpha*\n")
        lines.append(f"- **OUTCOME (computed): {v['outcome']}**\n")
        with open(FINDINGS, "a", encoding="utf-8") as fh:
            fh.writelines(lines)
        print(f"[appended] {FINDINGS}")
    print(f"[time] {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
