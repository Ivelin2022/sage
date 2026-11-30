# EXP2b — Out-of-sample test of the α calibration rule (PRE-REGISTRATION)

**Written:** 2026-09-28, before any EXP2b model is embedded or evaluated. Do not edit after results exist; amendments go in a dated section at the end.

## Why this experiment

EXP2 returned UNIVERSAL LAW: across four contrastive 768-D models, α\* varied from ≤0.30 to 1.00, but the mean-vector norm of the embeddings at each model's optimum converged to 0.45–0.53. That is a four-point in-sample fit (Spearman ρ = −1.0, two-sided p ≈ 0.08), with two of the four models censored at the edge of the α grid. EXP2b converts it into a prediction: state each new model's α\* in advance from a single measurement, then check.

## The rule under test

**Target:** T = **0.47**, the mean-vector norm at α\* for the two EXP2 models whose optimum was not at a grid edge (nomic 0.467, bge-base 0.470). T is fixed now and not re-estimated.

**Rule R:** for each model, learn the Test 15 basis (mean + top PC) on the FIT half. Scan α from 0.00 to 2.00 in steps of 0.01 on the FIT half, computing the mean-vector norm of the transformed unit vectors. The predicted optimum α̂ is the α at which that norm equals T, by linear interpolation. If T lies outside the scanned range, α̂ is recorded as the nearest bound and flagged.

Rule R uses only the FIT half and never touches binding performance.

In-sample behaviour on EXP2 (for reference only; not evidence): nomic α̂ = 0.61 vs α\* = 0.60; bge-base α̂ = 0.50 vs α\* = 0.50; e5-base and mpnet-base predicted outside the old grid, which is where they were censored.

## Two-phase enforcement

**Phase 1 — predict.** Embed all models, compute α̂ for each, write `exp2b_predictions.json`, and print its SHA-256 hash. No binding evaluation is run in Phase 1.

**Phase 2 — test.** Refuses to run unless the predictions file exists. Records the hash in the results JSON. Runs the Test 15 protocol unchanged, per model.

## New models (none used in EXP2; all 768-D, all openly available)

| Model | Architecture | Pooling |
|---|---|---|
| thenlper/gte-base | BERT | mean |
| Snowflake/snowflake-arctic-embed-m | BERT | CLS |
| sentence-transformers/all-distilroberta-v1 | RoBERTa | mean |
| sentence-transformers/multi-qa-mpnet-base-dot-v1 | MPNet | CLS |
| sentence-transformers/msmarco-distilbert-base-tas-b | DistilBERT | CLS |
| intfloat/multilingual-e5-base | XLM-RoBERTa | mean |

Five architecture families. Same 3,000-word vocabulary, same order, as `embeddings_cache.npz`. Each model is used exactly as its sentence-transformers configuration specifies; multilingual-e5-base receives the `"query: "` prefix, as e5-base did in EXP2.

## Protocol

Test 15, unchanged, except for the α grid, which is extended in both directions so optima cannot be censored as they were in EXP2:

`[0.00, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85, 1.00, 1.15, 1.30]`

Every value from EXP2's grid is retained, and the paired design means results at those values are identical to what the Test 15 code would produce. Same seed, same constants, same bootstrap.

## Sanity gate

**G0:** nomic re-run on the extended grid gives α\*\_HELD ∈ [0.55, 0.60]. If not, nothing is interpreted.

## Inclusion

As in EXP2: a model enters the analysis only if at α\*\_FIT, HELD factorization and cued@32 are both ≥ 0.70. Models failing this are reported as "no workable α window". At least 4 of the 6 new models must be included, or the outcome is INCONCLUSIVE.

## Criteria (over included new models only)

**P1 — accuracy.** |α̂ − α\*\_HELD| ≤ 0.10 for at least 75% of included models.

**P2 — beats every constant.** Mean absolute error of α̂ against α\*\_HELD is lower than that of each of three constant policies: α = 0.60 (Test 15's value, which is also EXP2's mean α\*), α = 1.00 (leave embeddings raw), and α = 0.00 (remove the common component entirely, as All-but-the-Top does).

**P3 — works in practice.** At the grid point nearest α̂, HELD factorization and cued@32 are both ≥ 0.70 for at least 75% of included models. This checks that following the rule gives usable embeddings even when α̂ misses α\* slightly.

**Secondary (reported, not criterion-bearing):** U2 from EXP2 recomputed on the new models; α\* and α̂ for the EXP2 models re-run on the extended grid (e5-base and mpnet-base are informative here because T was derived without them; bert-base and gpt2 may acquire a workable window below 0.30). These are not counted toward P1–P3 because they were seen in EXP2.

## Outcomes, fixed in advance

- **P1, P2 and P3 pass:** CALIBRATION RULE VALIDATED. One measurement predicts the optimal dose for an unseen model. Headline result for v24.
- **P2 and P3 pass, P1 fails:** RULE USEFUL BUT IMPRECISE. It beats every constant and gives working embeddings, but does not pinpoint α\*.
- **P2 fails:** RULE NOT SUPPORTED. It does no better than a fixed constant. The EXP2 finding stands only as a four-model in-sample observation.
- **Fewer than 4 included:** INCONCLUSIVE.

## Explicitly not in scope

No change to T, the rule, the grid, the model list or any threshold after Phase 1. No models added or removed after Phase 1. EXP2's own pre-registration and verdict are not revisited.
