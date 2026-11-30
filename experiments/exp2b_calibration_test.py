"""
EXP2b -- Out-of-sample test of the alpha calibration rule
=========================================================

PRE-REGISTRATION: EXP2b_preregistration.md (2026-09-28). Criteria below are
copied from it and must not be edited after Phase 1 has run.

Rule R (fixed): learn the Test 15 basis on the FIT half; scan alpha from 0.00
to 2.00 in steps of 0.01 on FIT; alpha_hat = alpha where the mean-vector norm
of the transformed unit vectors equals T = 0.47 (linear interpolation).

TWO PHASES
    Phase 1  --phase predict   embed models, compute alpha_hat, write
                               exp2b_predictions.json, print its SHA-256.
                               NO binding evaluation happens here.
    Phase 2  --phase test      refuses to run without the predictions file;
                               records its hash; runs Test 15 per model.

Requires exp2_cross_model.py in the same folder (Test 15 code lives there,
verbatim, and is imported rather than copied a second time).

Run (PowerShell, project root):
    python -u exp2b_calibration_test.py --phase predict --quick
    python -u exp2b_calibration_test.py --phase test    --quick
    python -u exp2b_calibration_test.py --phase predict
    python -u exp2b_calibration_test.py --phase test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp2_cross_model as E  # noqa: E402  (Test 15 code, verbatim)

# ───────────────────── pre-registered constants (DO NOT EDIT) ──────────────
T_TARGET = 0.47
SCAN = np.round(np.arange(0.0, 2.0 + 1e-9, 0.01), 2)
GRID = [0.00, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55,
        0.60, 0.65, 0.70, 0.75, 0.85, 1.00, 1.15, 1.30]
QUICK_GRID = [0.00, 0.30, 0.55, 0.70, 1.00, 1.30]

P1_TOL = 0.10
P1_FRAC = 0.75
P3_FRAC = 0.75
MIN_INCLUDED = 4
CONSTANTS = {"const_0.60": 0.60, "const_1.00": 1.00, "const_0.00": 0.00}
G0_RANGE = (0.55, 0.60)

NEW_MODELS = {
    "gte-base": ("thenlper/gte-base", "st", ""),
    "arctic-m": ("Snowflake/snowflake-arctic-embed-m", "st", ""),
    "distilroberta": ("sentence-transformers/all-distilroberta-v1", "st", ""),
    "mqa-mpnet": ("sentence-transformers/multi-qa-mpnet-base-dot-v1", "st", ""),
    "tas-b": ("sentence-transformers/msmarco-distilbert-base-tas-b", "st", ""),
    "m-e5-base": ("intfloat/multilingual-e5-base", "st", "query: "),
}
# EXP2 models: nomic is G0; the rest are secondary (seen in EXP2, not counted)
EXP2_MODELS = ["nomic", "bge-base", "e5-base", "mpnet-base", "bert-base", "gpt2"]

E.MODELS.update(NEW_MODELS)          # lets E.embed_model handle the new ones
RESULTS_DIR = E.RESULTS_DIR


def pred_path(quick: bool) -> Path:
    return RESULTS_DIR / ("exp2b_predictions_quick.json" if quick
                          else "exp2b_predictions.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ───────────────────────────── Rule R ──────────────────────────────────────
def split_halves(V0):
    split = np.random.default_rng(E.SEED).permutation(V0.shape[0])
    half = V0.shape[0] // 2
    return V0[split[:half]], V0[split[half:]]


def rule_alpha_hat(V0: np.ndarray) -> dict:
    """Uses the FIT half only. Never touches binding performance."""
    V_fit, _ = split_halves(V0)
    mu, P = E.fit_transform_basis(V_fit, E.N_PC)
    common, unique = E.apply_basis(V_fit, mu, P)
    norms = np.array([E.mean_vector_norm(E.scaled(common, unique, a))
                      for a in SCAN])

    d = norms - T_TARGET
    cross = np.nonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    flag = None
    if d[0] == 0:
        a_hat = float(SCAN[0])
    elif len(cross):
        i = int(cross[0])
        a0, a1, n0, n1 = SCAN[i], SCAN[i + 1], norms[i], norms[i + 1]
        a_hat = float(a0 + (T_TARGET - n0) * (a1 - a0) / (n1 - n0))
    else:
        # T outside the scanned range: nearest bound, flagged
        a_hat = float(SCAN[0] if abs(d[0]) < abs(d[-1]) else SCAN[-1])
        flag = "T_outside_scan_range"

    return {"alpha_hat": round(a_hat, 4), "flag": flag,
            "mean_norm_raw_fit": float(norms[np.where(SCAN == 1.0)[0][0]]),
            "mean_norm_min_fit": float(norms.min()),
            "mean_norm_max_fit": float(norms.max())}


# ───────────────────────────── embedding ───────────────────────────────────
def load_all(names, device):
    cache = E.find_nomic_cache(None)
    words, V_nomic = E.load_nomic(cache)
    E.EMB_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for m in names:
        if m == "nomic":
            p = E.EMB_DIR / "nomic.npz"
            np.savez(p, words=np.array(words, dtype=object),
                     embs=V_nomic.astype(np.float32))
        else:
            E.embed_model(m, words, device)
            p = E.EMB_DIR / f"{m}.npz"
        out[m] = p
    return words, out, cache


def _load(p):
    return np.asarray(np.load(p, allow_pickle=True)["embs"], dtype=np.float64)


# ───────────────────────────── Phase 1 ─────────────────────────────────────
def phase_predict(args, device):
    names = list(NEW_MODELS) + EXP2_MODELS
    words, paths, cache = load_all(names, device)

    preds = {}
    for m in names:
        r = rule_alpha_hat(_load(paths[m]))
        r["counted"] = m in NEW_MODELS
        preds[m] = r
        print(f"[predict] {m:14s} alpha_hat={r['alpha_hat']:.3f}  "
              f"raw |mean|={r['mean_norm_raw_fit']:.3f}"
              + (f"  [{r['flag']}]" if r["flag"] else "")
              + ("" if r["counted"] else "  (secondary)"))

    blob = {
        "experiment": "EXP2b predictions (Phase 1)",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "quick": args.quick,
        "rule": {"T_target": T_TARGET, "scan": [0.0, 2.0, 0.01],
                 "basis": "mean + top-1 PC on FIT half", "uses": "FIT half only"},
        "vocab_size": len(words),
        "nomic_cache": str(cache),
        "predictions": preds,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    p = pred_path(args.quick)
    if p.exists() and not args.quick and not args.overwrite:
        raise SystemExit(f"[FATAL] {p.name} already exists. Predictions are "
                         "sealed once written. (--overwrite exists only for a "
                         "genuinely failed Phase 1, and must be disclosed.)")
    p.write_text(json.dumps(blob, indent=2))
    h = sha256(p)
    print(f"\n[sealed] {p}\n[sha256] {h}")
    print("Record this hash (e.g. paste it into findings_substrates.md) "
          "BEFORE running Phase 2.")


# ───────────────────────────── Phase 2 ─────────────────────────────────────
def run_one(name, path, quick):
    t0 = time.time()
    V0 = _load(path)
    alphas = QUICK_GRID if quick else GRID
    nd = 2 if quick else E.N_DRAWS
    tr = 12 if quick else E.TRIALS
    N = 100 if quick else E.N_VOCAB

    master = np.random.default_rng(E.SEED)
    V_fit, V_held = split_halves(V0)
    mu, P = E.fit_transform_basis(V_fit, E.N_PC)
    print(f"\n=== {name} — FIT ===")
    R_fit = E.sweep_half(V_fit, mu, P, alphas, N, nd, tr, master, f"{name} FIT")
    print(f"=== {name} — HELD ===")
    R_held = E.sweep_half(V_held, mu, P, alphas, N, nd, tr, master,
                          f"{name} HELD")

    a_fit, a_held = R_fit["alpha_star"], R_held["alpha_star"]
    i_fit = alphas.index(a_fit)
    hf, hc = R_held["fact_mean"][i_fit], R_held["cued_mean"][i_fit]
    s1 = (hf >= E.THRESH) and (hc >= E.THRESH)
    lo, hi, med = E.bootstrap_alpha_star(R_held["F"], R_held["C"], alphas,
                                         seed=E.SEED + 3)
    common, unique = E.apply_basis(V_held, mu, P)
    mnorm = {a: E.mean_vector_norm(E.scaled(common, unique, a)) for a in alphas}

    return {
        "model": name, "alphas": alphas,
        "alpha_star_fit": a_fit, "alpha_star_held": a_held,
        "held_at_fit_alpha": {"factorization": hf, "cued": hc},
        "S1": bool(s1), "bootstrap_ci_held": [lo, hi], "bootstrap_median": med,
        "alpha_star_at_grid_edge": a_held in (alphas[0], alphas[-1]),
        "held_fact_by_alpha": dict(zip(map(str, alphas), R_held["fact_mean"])),
        "held_cued_by_alpha": dict(zip(map(str, alphas), R_held["cued_mean"])),
        "mean_norm_raw": mnorm[1.0],
        "mean_norm_at_alpha_star": mnorm[a_held],
        "runtime_sec": round(time.time() - t0, 1),
    }


def _worker(job):
    return run_one(*job)


def nearest(alphas, a):
    return min(alphas, key=lambda g: (abs(g - a), g))


def evaluate(results, preds, quick):
    alphas = QUICK_GRID if quick else GRID
    out = {}

    n = results.get("nomic")
    g0 = n is not None and G0_RANGE[0] - 1e-9 <= n["alpha_star_held"] <= G0_RANGE[1] + 1e-9
    out["G0_nomic"] = bool(g0)
    out["nomic_alpha_star_held"] = n["alpha_star_held"] if n else None

    new = [m for m in NEW_MODELS if m in results]
    inc = [m for m in new if results[m]["S1"]]
    out["new_included"] = inc
    out["new_no_workable_window"] = [m for m in new if not results[m]["S1"]]

    rows = []
    for m in inc:
        r, a_hat = results[m], preds[m]["alpha_hat"]
        a_star = r["alpha_star_held"]
        g = nearest(alphas, a_hat)
        p3 = (r["held_fact_by_alpha"][str(g)] >= E.THRESH
              and r["held_cued_by_alpha"][str(g)] >= E.THRESH)
        rows.append({"model": m, "alpha_hat": a_hat, "alpha_star": a_star,
                     "abs_err": round(abs(a_hat - a_star), 4),
                     "nearest_grid_to_alpha_hat": g,
                     "fact_at_alpha_hat": r["held_fact_by_alpha"][str(g)],
                     "cued_at_alpha_hat": r["held_cued_by_alpha"][str(g)],
                     "P3_ok": bool(p3)})
    out["per_model"] = rows

    if inc:
        errs = np.array([r["abs_err"] for r in rows])
        stars = np.array([r["alpha_star"] for r in rows])
        mae_rule = float(errs.mean())
        mae_const = {k: float(np.abs(stars - v).mean())
                     for k, v in CONSTANTS.items()}
        p1_frac = float((errs <= P1_TOL + 1e-9).mean())
        p3_frac = float(np.mean([r["P3_ok"] for r in rows]))
        out.update({
            "MAE_rule": round(mae_rule, 4),
            "MAE_constants": {k: round(v, 4) for k, v in mae_const.items()},
            "P1_fraction_within_0.10": round(p1_frac, 3),
            "P3_fraction_usable": round(p3_frac, 3),
            "P1": bool(p1_frac >= P1_FRAC - 1e-9),
            "P2": bool(all(mae_rule < v for v in mae_const.values())),
            "P3": bool(p3_frac >= P3_FRAC - 1e-9),
        })
        mn_star = [results[m]["mean_norm_at_alpha_star"] for m in inc]
        mn_raw = [results[m]["mean_norm_raw"] for m in inc]
        out["secondary_U2_new_models"] = {
            "cv_mean_norm_at_alpha_star": round(E.cv(mn_star), 4),
            "cv_mean_norm_raw": round(E.cv(mn_raw), 4),
            "U2": bool(E.cv(mn_star) <= E.U2_MAX_CV and E.cv(mn_star) < E.cv(mn_raw)),
        }

    out["secondary_exp2_models"] = [
        {"model": m, "alpha_hat": preds[m]["alpha_hat"],
         "alpha_star_held": results[m]["alpha_star_held"], "S1": results[m]["S1"],
         "at_grid_edge": results[m]["alpha_star_at_grid_edge"]}
        for m in EXP2_MODELS if m in results]

    if quick:
        call = "QUICK MODE — smoke test only, not a result"
    elif not g0:
        call = "PIPELINE FAILURE — nomic did not reproduce Test 15. Nothing is interpreted."
    elif len(inc) < MIN_INCLUDED:
        call = (f"INCONCLUSIVE — {len(inc)} of {len(new)} new models have a "
                f"workable alpha window (need {MIN_INCLUDED}).")
    elif out["P1"] and out["P2"] and out["P3"]:
        call = "CALIBRATION RULE VALIDATED — one measurement predicts the optimal dose."
    elif out["P2"] and out["P3"]:
        call = "RULE USEFUL BUT IMPRECISE — beats every constant, but does not pinpoint alpha*."
    elif not out["P2"]:
        call = ("RULE NOT SUPPORTED — no better than a fixed constant. EXP2 stands "
                "only as a four-model in-sample observation.")
    else:
        call = "PARTIAL — P2 passes but P3 fails; see per-model table."
    out["outcome"] = call
    return out


def make_plot(results, preds, path, quick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for m, r in results.items():
        new = m in NEW_MODELS
        ax[0].scatter(preds[m]["alpha_hat"], r["alpha_star_held"],
                      s=60, marker="o" if new else "s",
                      c=("tab:green" if r["S1"] else "tab:red") if new else "tab:grey",
                      edgecolor="k", zorder=3)
        ax[0].annotate(m, (preds[m]["alpha_hat"], r["alpha_star_held"]),
                       fontsize=7, xytext=(4, 3), textcoords="offset points")
    lim = [-0.05, 1.4]
    ax[0].plot(lim, lim, "k-", lw=0.8)
    ax[0].fill_between(lim, [l - P1_TOL for l in lim], [l + P1_TOL for l in lim],
                       color="tab:green", alpha=0.12, label="±0.10 (P1)")
    ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel("predicted alpha_hat (sealed, Phase 1)")
    ax[0].set_ylabel("observed alpha* (HELD)")
    ax[0].set_title("Prediction vs outcome (circles counted; squares = EXP2)")
    ax[0].legend(fontsize=7)

    for m, r in results.items():
        if m not in NEW_MODELS:
            continue
        al = r["alphas"]
        obj = [min(r["held_fact_by_alpha"][str(a)], r["held_cued_by_alpha"][str(a)])
               for a in al]
        line, = ax[1].plot(al, obj, marker="o", ms=3, label=m)
        ax[1].axvline(preds[m]["alpha_hat"], color=line.get_color(), ls=":", lw=1)
    ax[1].axhline(E.THRESH, c="grey", ls="--", lw=1)
    ax[1].set_xlabel("alpha")
    ax[1].set_ylabel("min(factorization, cued@32), HELD")
    ax[1].set_title("New models: objective, dotted = sealed prediction")
    ax[1].legend(fontsize=7)
    if quick:
        fig.suptitle("QUICK MODE — smoke test only", color="crimson")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"[out] {path}")


def phase_test(args, device):
    p = pred_path(args.quick)
    if not p.exists():
        raise SystemExit(f"[FATAL] {p.name} not found. Run --phase predict first.")
    h = sha256(p)
    preds_blob = json.loads(p.read_text())
    preds = preds_blob["predictions"]
    if bool(preds_blob.get("quick")) != bool(args.quick):
        raise SystemExit("[FATAL] quick/full mismatch between prediction file "
                         "and this run.")
    print(f"[sealed predictions] {p.name}  sha256={h}")

    names = list(NEW_MODELS) + EXP2_MODELS
    _, paths, _ = load_all(names, device)          # cached; no re-embedding
    jobs = [(m, str(paths[m]), args.quick) for m in names]

    results = {}
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(_worker, jobs):
                results[r["model"]] = r
                print(f"[done] {r['model']:14s} alpha*_HELD={r['alpha_star_held']:.2f} "
                      f"alpha_hat={preds[r['model']]['alpha_hat']:.3f} "
                      f"S1={r['S1']} ({r['runtime_sec']}s)")
    else:
        for j in jobs:
            r = _worker(j)
            results[r["model"]] = r
    results = {m: results[m] for m in names}

    v = evaluate(results, preds, args.quick)
    print("\n=== COUNTED (new models) ===")
    for row in v["per_model"]:
        print(f"  {row['model']:14s} alpha_hat={row['alpha_hat']:.3f} "
              f"alpha*={row['alpha_star']:.2f} |err|={row['abs_err']:.3f} "
              f"at alpha_hat: fact={row['fact_at_alpha_hat']:.3f} "
              f"cued={row['cued_at_alpha_hat']:.3f}")
    for m in v["new_no_workable_window"]:
        print(f"  {m:14s} no workable alpha window")
    print("\n=== VERDICT ===")
    for k, val in v.items():
        if k not in ("per_model", "secondary_exp2_models"):
            print(f"  {k}: {val}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    tag = "_quick" if args.quick else ""
    blob = {"experiment": "EXP2b out-of-sample test of the alpha calibration rule",
            "quick": args.quick, "predictions_file": p.name,
            "predictions_sha256": h, "grid": QUICK_GRID if args.quick else GRID,
            "criteria": {"T": T_TARGET, "P1_tol": P1_TOL, "P1_frac": P1_FRAC,
                         "P3_frac": P3_FRAC, "min_included": MIN_INCLUDED,
                         "constants": CONSTANTS, "G0_range": G0_RANGE},
            "verdict": v, "predictions": preds, "results": results,
            "runtime_sec": round(time.time() - t0, 1)}
    jpath = RESULTS_DIR / f"exp2b_calibration{tag}_{stamp}.json"
    jpath.write_text(json.dumps(blob, indent=2, default=float))
    print(f"[out] {jpath}")
    make_plot(results, preds, RESULTS_DIR / f"exp2b_calibration{tag}_{stamp}.png",
              args.quick)

    if not args.quick:
        lines = [f"\n## EXP2b — Out-of-sample test of the alpha calibration rule "
                 f"({time.strftime('%Y-%m-%d')})\n",
                 f"- Pre-registration: `EXP2b_preregistration.md`. Sealed predictions "
                 f"`{p.name}`, sha256 `{h}`. Results `{jpath.name}`.\n"]
        for row in v["per_model"]:
            lines.append(f"- {row['model']}: alpha_hat {row['alpha_hat']:.3f}, "
                         f"alpha* {row['alpha_star']:.2f}, |err| {row['abs_err']:.3f}, "
                         f"usable at alpha_hat: {row['P3_ok']}\n")
        for m in v["new_no_workable_window"]:
            lines.append(f"- {m}: no workable alpha window\n")
        if "MAE_rule" in v:
            lines.append(f"- MAE rule {v['MAE_rule']} vs constants "
                         f"{v['MAE_constants']}; P1={v['P1']} P2={v['P2']} P3={v['P3']}\n")
        lines.append(f"- **OUTCOME (computed): {v['outcome']}**\n")
        with open(E.FINDINGS, "a", encoding="utf-8") as fh:
            fh.writelines(lines)
        print(f"[appended] {E.FINDINGS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["predict", "test"], required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true",
                    help="Phase 1 only. Must be disclosed if ever used.")
    args = ap.parse_args()
    try:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:
        device = args.device or "cpu"
    (phase_predict if args.phase == "predict" else phase_test)(args, device)


if __name__ == "__main__":
    main()
