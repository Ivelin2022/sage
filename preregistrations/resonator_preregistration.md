# PRE-REGISTRATION — Resonator Network Factorization (Test 11)

Date: 2026-07-10. Status: REGISTERED BEFORE EXECUTION. Any deviation from this
document must be logged in findings.md with a reason.

---

## 1. Hypothesis (names the structural gap — per the SESSION_HANDOFF gate)

A resonator network (Frady, Kent, Olshausen, Sommer 2020) can factorize a bound
FHRR composite s = e1 (*) e2 (*) e3 back into its three factors in
O(T * 3 * N * D) work, where any explicit-table / enumeration method must search a
candidate space of size N^3.

**What a classical method structurally cannot do:** an explicit table cannot
represent the N^3 composite space at matched bytes, and enumeration cannot search
it at matched FLOPs. This is the ONLY remaining SAGE arm with a nameable
structural claim after kill-shots A/B/C.

**Known honest risks (stated up front):**
- Kill-shot A showed bind-chains lose to table+kNN — but that tested CHAINING,
  not FACTORIZATION of a composite. Different task; this is not a relitigation.
- Resonators are documented to degrade on CORRELATED codebooks. Real nomic
  embeddings are correlated (Stage 0: mean |cos| = 0.434). This is the most
  likely failure mode and is tested explicitly (ideal vs real_raw vs real_iso).
- Real embeddings converted to phasors via FFT are conjugate-symmetric →
  effective degrees of freedom ~ D/2, not D. Capacity predictions must use D/2.

## 2. Task

Single composite, three factors, no superposition (kill-shot B showed
superposition collapses ~sqrt(K); we do not re-test it).

- Codebooks C1, C2, C3: disjoint sets of N vectors each.
- Sample true triple (i, j, k) uniformly; form s = C1[i] (*) C2[j] (*) C3[k]
  (elementwise complex multiplication of unit phasors).
- Recover (i, j, k) from s given the codebooks.
- Primary metric: exact-triple accuracy. Secondary: per-factor accuracy,
  iterations to converge, FLOP-units used.

## 3. Conditions

1. `ideal`    — i.i.d. random phasors (upper bound / implementation sanity).
2. `real_raw` — nomic 768-d embeddings → FFT phase phasors, no preprocessing.
3. `real_iso` — same, after All-but-the-Top (D=1, the Stage 2 setting) then FFT.

Sweep N in {50, 100, 200, 500}. D = 768. Per (condition, N): 5 independent
codebook draws x 40 trials = 200 trials.

## 4. Contenders (all gradient-free)

- `resonator` — soft superposition estimates, phasor-normalized, T_max=100,
  early stop when decoded triple stable 3 iters.
- `icm`       — iterated conditional modes: identical loop but HARD argmax
  snap to a codeword each update. The obvious classical alternating-search
  trick and the PRIMARY baseline. Same init, same T_max, same stopping rule.
- `greedy`    — ICM truncated to one sweep (cheap sequential unbind+cleanup).
- `subset`    — FLOP-matched random enumeration: sample M random triples where
  M = mean_resonator_iters * (2N+3) (equal FLOP-units), take argmax similarity.
  Quantifies what enumeration buys at the resonator's compute budget.

## 5. Pre-registered gates

**Primary comparison: resonator vs ICM on `real_iso`, exact-triple accuracy.**

- **GO** if, at some N >= 100 on `real_iso`:
  (a) resonator - ICM >= +10 pp,
  (b) 95% paired-bootstrap CI of the difference excludes 0,
  (c) McNemar p < 0.05,
  (d) resonator absolute accuracy >= 70% at that N.
  → Next step becomes: resonator as the cleanup stage for the FHRR
  switchboard, re-test the R=32 capacity wall.
- **NO-GO** otherwise → the resonator branch is closed, the SAGE research tree
  is fully explored, and the deliverable is the writeup. No further arms.
- **Implementation-suspect clause:** if `ideal` resonator < 90% at N=100, the
  implementation is presumed buggy (literature says this regime is easy).
  Debug before rendering any verdict; do not report a NO-GO from a broken run.

**Explicitly NOT success criteria:** beating `subset` (expected trivially —
that comparison only illustrates the FLOP gap); beating `greedy` alone
(too weak a baseline to justify a new mechanism).

## 6. Analysis plan

- Paired bootstrap (10,000 resamples) on per-trial correctness differences.
- Exact binomial McNemar on discordant pairs.
- Report per-condition, per-N table + one dark-theme figure (3 panels).
- Append computed verdict to findings.md (template computes WIN/TIE/LOSS from
  the numbers; no canned verdict — per the /code-review convention).

## 7. What this decides

GO  → SAGE gains its first mechanism with a demonstrated structural edge;
      resonator-cleanup switchboard becomes the next pre-registered experiment.
NO-GO → every branch of the tree is now tested and closed; papers + memory
      library become the sole deliverables, with a clear conscience.
