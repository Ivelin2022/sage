## EXP2 — Cross-model replication of the alpha optimum (2026-09-28)
- Results: `exp2_cross_model_20260928_153611.json`. Pre-registration: `EXP2_preregistration.md` (incl. Amendment 1).
- nomic: alpha*_HELD=0.60 CI [0.55, 0.60], S1=True, IsoScore raw 0.238, mean-vector norm 0.657 -> 0.467 at alpha*
- bge-base: alpha*_HELD=0.50 CI [0.45, 0.50], S1=True, IsoScore raw 0.183, mean-vector norm 0.722 -> 0.470 at alpha*
- e5-base: alpha*_HELD=0.30 CI [0.30, 0.30], S1=True, IsoScore raw 0.169, mean-vector norm 0.899 -> 0.533 at alpha*
- mpnet-base: alpha*_HELD=1.00 CI [1.00, 1.00], S1=True, IsoScore raw 0.158, mean-vector norm 0.454 -> 0.454 at alpha*
- bert-base: alpha*_HELD=0.30 CI [0.30, 0.30], S1=False, IsoScore raw 0.054, mean-vector norm 0.872 -> 0.511 at alpha*
- gpt2: alpha*_HELD=0.30 CI [0.30, 0.85], S1=False, IsoScore raw 0.002, mean-vector norm 0.993 -> 0.967 at alpha*
- **OUTCOME (computed): UNIVERSAL LAW — alpha* varies across models but IsoScore at the optimum is fixed. The optimum is a target geometry.**
- LABEL NOTE (2026-11-30): 'universal law' overstates the evidence: four included models, all 768-D, one task (K = 32 bound facts, 150-item codebooks) and one factorizer (ICM started from the codebook sums). Report it as a calibration rule until K, D, codebook size and solver are varied.
- CORRECTION to the outcome text: U2 was evaluated on the mean-vector norm, per Amendment 1, not IsoScore. The label string was stale in the script used for this run (fixed afterwards). Numbers are unaffected: CV of mean-vector norm 0.064 at alpha* vs 0.233 raw.
- DISCLOSURE: under the original, pre-amendment wording (IsoScore), U2 fails narrowly: CV 0.156 at alpha* vs 0.15 threshold (raw 0.164). The amendment was made after a nomic-only quick smoke test showed IsoScore is invariant to alpha (it centres the data; alpha scales the mean offset), before any other model was run.
- Secondary prediction FAILED: Spearman rho(raw IsoScore, alpha*) = -0.2. Reported: rho(raw mean-vector norm, alpha*) = -1.0 (n=4, two-sided p ~ 0.08).
- Censoring: e5-base and mpnet-base optima at grid edges; bert-base excluded at the edge. Resolved in EXP2b on an extended grid.

## EXP2b — Out-of-sample test of the alpha calibration rule (2026-09-28)
- Sealed predictions hash, recorded 2026-09-28 before Phase 2 was run: `937209dc987493ac6d94f393c7221020231a246ae8873194f412b03ce4241c5d` (Phase 1 written 15:14 UTC). Verified identical in the results JSON.
- Pre-registration: `EXP2b_preregistration.md`. Sealed predictions `exp2b_predictions.json`, sha256 `937209dc987493ac6d94f393c7221020231a246ae8873194f412b03ce4241c5d`. Results `exp2b_calibration_20260928_163800.json`.
- gte-base: alpha_hat 0.291, alpha* 0.30, |err| 0.009, usable at alpha_hat: True
- distilroberta: alpha_hat 1.099, alpha* 1.00, |err| 0.099, usable at alpha_hat: True
- mqa-mpnet: alpha_hat 0.709, alpha* 0.70, |err| 0.009, usable at alpha_hat: True
- tas-b: alpha_hat 0.378, alpha* 0.35, |err| 0.028, usable at alpha_hat: True
- m-e5-base: alpha_hat 0.234, alpha* 0.25, |err| 0.016, usable at alpha_hat: True
- arctic-m: no workable alpha window
- MAE rule 0.032 vs constants {'const_0.60': 0.28, 'const_1.00': 0.48, 'const_0.00': 0.52}; P1=True P2=True P3=True
- **OUTCOME (computed): CALIBRATION RULE VALIDATED — one measurement predicts the optimal dose.**
- Secondary, U2 on new models: CV of mean-vector norm 0.046 at alpha* vs 0.249 raw — replicates.
- Secondary, EXP2 models on extended grid (seen in EXP2, not counted): e5-base alpha* 0.25 (alpha_hat 0.253); mpnet-base 1.00 (1.057); bert-base now has a workable window at 0.25 (0.270); nomic 0.60 (0.600); bge-base 0.50 (0.495). gpt2: no window even at alpha = 0 — boundary of the rule (one principal direction cannot correct anisotropy this severe).
- Caveats: arctic-m excluded (cued 0.55 at its optimum 0.20; alpha_hat 0.16). distilroberta inside P1 by 0.001. Most errors are below the 0.05 grid spacing, so the defensible claim is "within one grid step". Scope: single words, one 3,000-word vocabulary, 768-D only.

## EXP-D2 — Position dimensionality × locality sweep, cube vs sphere (run 2026-09-28; logged 2026-11-30)
- Results: `exp_d2_posdim_locality_20260928_142238.json` (raw nomic, 3,000 × 768) and `exp_d2_posdim_locality_20260928_145841.json` (ABTT-whitened, `embeddings_isotropic.npz`). Pre-registration: header of `exp_posdim_locality_sweep.py`. 2 substrates × 5 position dims (3, 8, 16, 32, 64) × 4 points-per-frame levels (64, 256, 1024, 3000) × 3 seeds = 120 cells per run.
- GO bar (pre-registered): position − random ≥ 0.05 AND routing recall@10 ≥ 0.80 in some cell. Decisive control: position routing vs random candidates from the same frames at identical dot-product budget. Classical baseline: global spherical k-means IVF at matched budget (budget ratio 1.000 in every cell).
- Raw: best position-routing cell 0.627 (cube) / 0.635 (sphere), both at 64-D with 64 points per frame; random in that cell 0.531; global IVF 0.919–0.939. Max position − random +0.156 (cube), +0.151 (sphere).
- Whitened: best cell 0.712 (cube) / 0.736 (sphere), 64-D with 64 points per frame; random in that cell 0.614; global IVF 0.889–0.894. Max position − random +0.259 (cube), +0.343 (sphere).
- Recall rises with position dimension (Spearman 0.9–1.0) and with smaller frames (−0.8 to −1.0).
- **OUTCOME (computed): PARTIAL on both substrates and both embeddings; no GO cell.** Position carries a real signal over random selection but never approaches matched-budget IVF. Most of the locality gain comes from the k-means partition (random selection inside the best frames already reaches 0.53 raw / 0.61 whitened), not from the coordinates.
- Unpredicted: on whitened embeddings the sphere beats the cube, more so at higher dimension. A hypothesis for its own pre-registered test, not a claim.
- Positive control (clustered synthetic data) was reported as passing at PARTIAL in the 2026-09-29 session; its result file was not saved to `results_substrates/`.
- Spatial coordinate routing: closed as a negative result.

## Status note (2026-11-30)
- C1, M1 (with its RanPAC arm) and S1, pre-registered 2026-09-20, were never run: the scripts never reached this project folder and no results exist.
- Record audit and corrections: see the 2026-11-30 entry at the end of `SPHERE/sage_sphere/findings.md`. Pre-edit copies in `_backup_2026-11-30/`.
