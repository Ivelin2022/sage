# SAGE-Evolution: Error-Driven Directed Evolution of a Bounded, Gradient-Free Prototype Memory

*Experimental report. Version 1, 2027-01-01. All numbers trace to files in `results/` and `logs/`;
the code that produced them is in `sage_evolution/` and `experiments/`. The original SAGE
repository (commit `0ac93fb6`) was not modified.*

## 0. Summary of findings

**Verdict in one paragraph.** The proposed mechanism (EDDN: move the prototype that caused a training
error a fraction α towards the error sample, keep the change if a held-out accuracy does not fall) is
real but not new, and as specified it does not beat the strongest simple baseline. Every component has a
published precedent (the move is LVQ1's step, the accept/reject loop is a (1+1) evolution strategy over
prototypes, error-driven insertion is GNG/ARTMAP, validation-gated structural edits are evolutionary NAS;
Section 2). On MNIST at the repository's benchmark capacity it lifts SAGE from 86.7 % to 90.8 % but
stays 1.3 pp below per-class k-means and LVQ/GLVQ, which cost a tenth of the compute (Section 7). The
failure has a diagnosable cause: a single LVQ-like move chosen greedily on a 10k validation set has too
little proposal diversity and over-fits the selection set by 2–4 pp (Sections 7, 9). Fixing those two
things, not the biology, turns the idea into something that works: with seven operators, four competing
candidates per attempt and selection on the training data, directed evolution from the original SAGE
memory beats per-class k-means by **+0.89 pp (92.99 vs 92.10), 30 of 30 fresh seeds, pooled McNemar
p < 1e-78**, and beats the best LVQ-family baseline built from the same prototypes by 0.75 pp; from the
k-means memory it reaches 93.69 (+1.59 pp, 30/0) (Section 9b). The undirected control with identical
machinery ties k-means, so the error-direction is the active ingredient. The effect is capacity-dependent, and the confirmation says so: at 2 prototypes per
class the evolved memory beats GLVQ by 1.9 pp but the undirected control is as good; at 10 per class
direction matters and the recipe also beats GLVQ on Fashion-MNIST (+0.5 pp, 10/0); at 50 per class
(500 slots) the same 2000-attempt budget leaves the SAGE-initialised memory 0.3 pp *below* k-means and
0.4 below GLVQ, and only the k-means-initialised version still wins (+0.35 pp, 10/0). The mechanism is a
post-processor for capacity-starved prototype memories, not a general improvement. **A second
generation of operators changes the size but not the shape of this conclusion** (Section 9c): adding
an adaptive-step pair move and a batch pair move that applies the whole error pool at once lifts the
directed evolution on MNIST at 100 slots to **94.51 % (+2.33 pp over GLVQ, +2.39 over k-means, 5/5
fresh seeds, pooled McNemar p < 1e-93)**, with the undirected control at 92.30 (= k-means), the same
result from SAGE, k-means or GLVQ initialisation, and 500 attempts (2 minutes) already beating the
whole first-generation budget. Evolution of the address layout of the geometric SAGE-grid (the
Cube/Sphere idea) helps offline (+19 pp) but does not rescue it class-incrementally, and zero-storage
anchor protection of old prototypes is shown to fail monotonically in the slack it allows (Sections 8c, 8d).

**What was reproduced.**
* The repository's class-incremental MNIST benchmark reproduces exactly (SAGE-pc 86.2, per-class k-means
  90.8, SGD-MLP 19.7, Replay 82.9, NCM 79.7) from the repository's own script with a local data loader
  (Section 5).
* The three Digits pilots reproduce in pattern but their effects are at the noise floor: replacement
  mutations give nothing; partial mutations give +0.2 pp over k-means (30 seeds, CI [0.01, 0.40],
  Wilcoxon p = 0.08); with a proper validation split directed beats random by +0.6 pp (p = 0.001) but
  neither beats k-means significantly (Section 6). None of the three pilot numbers should be cited as
  evidence for the mechanism.

**What was found (MNIST unless stated; 10–30 seeds; test set never used for selection).**
* Offline, 100 slots: SAGE 86.7 < SAGE+EDDN (best α = 0.2) 90.9 < NCM-multi 91.6 < LVQ1 91.9 =
  KMeans 92.1 = GLVQ 92.1. α in {0.05 … 0.5} changes the result by < 0.4 pp; 0.2–0.3 is best.
  Rollback vs accept-all: no difference. 200 and 500 slots: same ordering, gap to k-means 1 pp.
* Limited memory (20 slots): the order flips. SAGE+EDDN 87.1 > GLVQ 86.7 > LVQ1 85.5 > KMeans 85.0,
  because discriminative placement beats quantisation when each class has two prototypes (Section 12).
* Class-incremental: nothing evolutionary helps. KMeans 91.4, LVQ1 91.2, SAGE+EDDN 88.1 ≈ SAGE+Rand
  87.8, SAGE 86.3; structural operators without protection collapse to 63 % (first task 32 %); freezing
  old classes stops forgetting and removes the gain (Section 8). Fashion-MNIST incremental: same, and
  attract-only lowers the first task from 67 to 58 % through interference (Section 10).
* Fashion-MNIST offline: LVQ1/GLVQ 81.0 > KMeans+Full 80.2 > SAGE+EDDN 79.7 > KMeans 79.2 at 100 slots;
  at 500 slots LVQ1 (82.8) leads every evolved variant (79.6–80.4) by 2–3 pp (Section 10).
* Robustness: label-noise tolerance of the evolved memories equals k-means's and is below LVQ/GLVQ's;
  under feature noise the evolved memories are the *least* robust of all methods; under covariate shift
  NCM-multi retains best and SAGE+Full adapts best (Section 11).
* Cost: memory and inference latency are identical to SAGE's at equal capacity; training compute is
  20–75× k-means and 2.5–10× LVQ with a rate search (Section 13).

**Ablations (Section 9) isolate the mechanism.** Training-set selection +0.9 pp and no val/test gap;
candidates 1 → 4 → 8: +0.9 / +1.25 pp; attract+repel (the LVQ2.1 pair) +0.9 pp over attract alone;
structural operators alone −1.8 pp, in the mix useful through diversity; redistribution of slots
between classes +0.1 pp (n.s.); GLVQ's smooth cost as fitness −0.8 pp; rollback 0; lifetime vs batch
utility 0.

**Claims that the evidence supports**, and only these: (i) a directed (1+λ) prototype evolution with
LVQ-type and structural operators, several candidates and training-set selection is a gradient-free
post-processor that improves both SAGE's online memory and per-class k-means on MNIST by about 1–1.6 pp
at 100 slots with no change to memory or inference; (ii) the improvement is caused by targeting the
error-responsible prototype pair, because the undirected control gives nothing; (iii) the original
proposal (single attract move, validation-set selection) is inferior to LVQ/GLVQ at every capacity
above 20 slots and does not address catastrophic forgetting. **Claims that it does not support:**
novelty of directed mutation, knowledge preservation in class-incremental learning, robustness, or any
result on natural images (CIFAR could not be downloaded in this environment; Section 15).

## 1. Objective and scope

The SAGE repository (v25 paper, `papers/SAGE_v25.pdf`) describes a bounded associative memory that
stores unit-norm vectors in fixed slots, retrieves by cosine similarity and writes by a local
merge-or-spawn rule with no gradient. On class-incremental MNIST (PCA-64 features, 100 slots) the
repository reports SAGE-pc at 86.2% and a storage-matched per-class k-means (NCM-multi) at 90.8%.

The proposal under test, Error-Driven Directed Neuroevolution (EDDN), keeps the memory's capacity,
representation and retrieval fixed and adds an outer loop modelled on directed evolution: identify
misclassified samples, attribute each error to the memory nodes responsible, generate targeted
mutations of those nodes, evaluate competing mutations, keep beneficial ones and reverse harmful
ones, while protecting previously acquired knowledge.

This report (i) establishes, through a literature review, where each EDDN component already exists;
(ii) reproduces the repository's benchmark and the three reported Digits pilots; (iii) implements
EDDN as a separate package and tests it on MNIST and Fashion-MNIST in an offline protocol, in the
repository's class-incremental protocol, under noise and covariate shift, and at five memory
capacities; (iv) isolates the contribution of each mechanism by ablation; and (v) states what, if
anything, is a defensible contribution.

## 2. Related work and novelty (from `docs/literature/`)

Two independent literature searches (prototype/clustering methods; neuroevolution, architecture
search and continual learning) were run with primary sources fetched where the sandbox network
allowed; unverified details are flagged in the review files. The conclusions relevant to novelty:

1. **The partial-update formula `p_new = (1-α) p_old + α x_error` is the LVQ1 attraction step**
   (Kohonen), i.e. the `w+` half of LVQ2.1 without the repulsion and window terms. It is also the
   constant-rate sequential k-means step and the ART weight update. Applying it to the nearest
   correct-class prototype of a misclassified sample is LVQ2.1 minus repulsion. The pilot's finding
   that partial updates beat complete node replacement re-discovers what the prototype-generation
   literature has known since Chang (1974).
2. **Propose-evaluate-keep-or-revert with a single incumbent is the (1+1) evolution strategy**; the
   "mutation acceptance rate" is Rechenberg's 1/5-rule statistic. Fixed-budget random-mutation
   hill climbing over a prototype set with accept/reject on accuracy is Skalak (1994); accuracy-gated
   merge/removal/addition of prototypes is Chang (1974), DROP (Wilson & Martinez 2000) and IPADE
   (Triguero et al. 2010); split/merge/relabel/move operators on prototype populations with local
   quality scores is ENPC (Fernández & Isasi 2004).
3. **Error-driven node insertion** exists in Hart's CNN, Growing Neural Gas (Fritzke 1995, insert at
   the unit with highest accumulated error), Fuzzy ARTMAP match tracking, dynamic LVQ variants, and in
   gradient form in Cascade-Correlation, Splitting Steepest Descent and Firefly.
4. **Validation-based acceptance of structural changes** is standard in neural architecture search
   (NASH, Real et al. 2017, LEMONADE); **budget redistribution across classes** exists in iCaRL's
   uniform split and in demand-driven allocation (Grbovic & Vucetic 2009; CLP 2024).
5. "Directed mutation" already has a different meaning in evolutionary computation (asymmetric,
   self-adapted mutation distributions; Hildebrand 1999, Berlik 2004). Safe Mutations (Lehman et al.
   2018) are explicitly not error-driven. No paper was found that uses protein-engineering directed
   evolution as the organising metaphor for classifier memory adaptation; the metaphor is unclaimed,
   but a metaphor is not a contribution.

**Not found as a whole:** sample-level error attribution to a (wrong-winner, nearest-correct) node pair,
several competing candidate mutations per error, validation-gated acceptance with rollback, a strictly
fixed total capacity with cross-class slot redistribution, and class-incremental evaluation with
explicit forgetting protection, in one gradient-free method. Every individual piece has a 5- to 50-year
precedent. The review's verdict, which this report adopts: any novelty claim must be narrow, enumerated
against Skalak 1994, Chang 1974, ENPC, IPADE, GNG and LVQ2.1/GLVQ, and backed by ablations showing that
each added component matters. The comparison tables are in
`docs/literature/part1_prototype_methods.md` §6 and `part2_neuroevolution_cl.md` §2.

## 3. The implementation (`sage_evolution/`)

**Memory.** `PrototypeMemory` holds `capacity` slots, each a unit-norm key, a class label and a
strength count. Classification is nearest-prototype by cosine (identical to SAGE-pc's read). Slots
are pre-assigned to classes in equal pools, as in SAGE-pc; the only operator that changes the
assignment is `redistribute`, and the total never changes.

**Writers / baselines** (`memory.py`). `sage_pc_write` is a line-for-line port of `SAGEProto.write`
(per_class=True) from `experiments/forgetting_benchmark.py`: merge with the nearest same-class slot if
cosine > θ = 0.6 by an EMA at rate η = 0.3, else spawn into a free slot or evict the lowest-count slot of
the class pool. `ncm_multi_write` ports `NCMMulti` (online per-class k-means). `kmeans_batch` is per-class
Lloyd k-means (scikit-learn) with re-normalised centroids. `lvq1_train` is Kohonen's LVQ1 on unit vectors
(winner moves toward the sample if its label is right, away if wrong, linearly decaying rate).
`glvq_train` is Generalised LVQ (Sato & Yamada 1996), a gradient of a prototype-margin cost but not
back-propagation through a network; it is the standard prototype-learning baseline.

**Evolution engine** (`evolution.py`). One attempt: (1) every `refresh` = 25 attempts a fresh random
batch of 2048 training samples is classified; the misclassified ones form the error pool, and each
slot's usefulness is its number of correct wins on the batch (`util_mode='batch'`) or that plus its
lifetime count (`'lifetime'`); (2) an error (x, c) is drawn; its culprits are the wrong-class winner w
and the nearest correct-class prototype p; (3) `n_candidates` mutations are proposed with the active
operators; (4) each is scored on the *selection set* through an incrementally updated similarity cache
(only the mutated slots' columns are recomputed); (5) the best candidate replaces the parent if it is
better (accuracy, ties broken by mean margin; `strict_acc` and `neutral` modes exist) and, when
protection is on, if no protected class loses more than δ on the selection set; otherwise the state is
restored. `directed=False` gives the random-mutation control: the same operator on a random training
sample and random slots, with the same acceptance test. Operators:

| operator | effect | precedent |
|---|---|---|
| `attract` | p ← unit((1-α)p + αx) | LVQ1 correct-winner step |
| `repel` | w ← unit(w - α(x - w)) | LVQ1 wrong-winner step |
| `attract_repel` | both | LVQ2.1 pair step |
| `attract_centroid` | p moves toward the mean of all current errors attributed to p | batch LVQ |
| `replace` | p ← x | re-seeding |
| `split` | the least useful same-class slot (or a free one) ← x | error-driven insertion (GNG, IPADE) |
| `merge` | merge the two closest same-class slots (count-weighted); freed slot ← x | Chang 1974 |
| `redistribute` | least useful slot of another class is relabelled to c and ← x | budget reallocation |

Forgetting protection has two forms: a per-class no-regression constraint on the selection set (needs
held-out samples of old classes, i.e. a buffer whose bytes are counted), and `frozen` classes whose slots
no operator may modify or re-assign (zero extra memory).

**Cost accounting.** Every run records wall time, the number of 64-d dot products spent (`dots`),
the memory footprint in bytes (slots × (64×4 + 8) plus any buffer), the acceptance rate, the per-class
slot allocation and the inference latency per sample.

## 4. Protocols

* **Datasets.** MNIST and Fashion-MNIST from the canonical IDX files (SHA-256 prefixes of the
  training images: `741c988805d008ac`, `2e487a6c89124f78`), sklearn Digits (1797 × 64).
* **Offline protocol (exp03, exp05, exp07).** Official 60k/10k split; 10k validation images carved
  from the 60k training images (stratified, per seed); PCA-64 fitted on the remaining 50k only; all
  features unit-normalised. The validation set is the selection set for evolution and the
  hyperparameter-selection set for LVQ rates. **The test set is used once per trained model and never
  for any selection.** Online writers see the training data in a seed-dependent random order.
* **Class-incremental protocol (exp04).** The repository's: 2000 train / 400 test images per class,
  PCA-64 fitted on the 20k training subset, 100 slots, 5 tasks × 2 classes, single pass per task; one
  random ordering and data subsample per seed, plus the adversarial ordering 0…9. Evolution variants
  split each task's 4000 images 90/10 into a write/error slice and a held-out selection slice, and keep
  5 held-out samples per past class as a protection buffer (bytes counted; a k-means with the
  equivalent extra slots is included). Metrics follow Lopez-Paz & Ranzato (2017) and Chaudhry et al.
  (2018): ACC, BWT, FWT, forgetting, plus first-task accuracy and macro-F1.
* **Seeds and statistics.** 10 seeds for the full grids, 30 for the key comparison and for the Digits
  pilots. Within a seed every method sees the same split and order, so tests are paired: Wilcoxon
  signed-rank and paired t over seeds, 95% bootstrap CIs of the mean, exact McNemar on paired item-level
  test predictions per seed and pooled.
* **Budgets.** Every evolutionary variant gets 2000 attempts (offline) or 500 per task (incremental).
  LVQ baselines get 3 epochs (exp03) or 20 epochs (exp05) with the rate chosen on validation.

## 5. Reproduction of the repository benchmark (exp01)

`experiments/exp01_original_benchmark.py` runs the repository's `experiments/forgetting_benchmark.py`
unchanged except that `fetch_openml` (host unreachable from the sandbox) is replaced by a loader that
returns the same 70,000 images in the same order from the IDX files, and that outputs go to a scratch
directory. Results (`results/original_repro/`):

| method | MNIST final % (repo) | MNIST final % (this run) | first task (repo / here) | adversarial (repo / here) |
|---|---|---|---|---|
| SGD-MLP | 19.7 | 19.7 | 0.0 / 0.0 | 19.5 / 19.5 |
| Replay | 82.9 | 83.0 | 77.3 / 77.5 | 80.7 / 80.5 |
| NCM | 79.7 | 79.7 | 79.2 / 79.2 | 79.7 / 79.7 |
| NCM-multi | 90.8 | 90.8 | 91.3 / 91.3 | 90.6 / 90.6 |
| SAGE-flat | 55.4 | 55.4 | 98.2 / 98.2 | 66.3 / 66.3 |
| SAGE-pc | 86.2 | 86.2 | 87.1 / 87.1 | 85.7 / 85.7 |
| SAGE-grid | 18.1 | 18.1 | 0.0 / 0.0 | 17.1 / 17.1 |

The McNemar counts on the first ordering (b = 131, c = 277, p = 3.98e-13) are identical to the
repository's, which shows that the data reconstruction is exact. The Digits run reproduces the
repository's digits row as well (SGD-MLP 19.8, Replay 87.4, NCM 87.0, SAGE-flat 85.3, SAGE-grid 35.5).
The torch-based neural baselines differ from the repository only in the third decimal (Replay
83.0 vs 82.9), consistent with a different torch build. **The repository's reported numbers are
independently confirmed.**

## 6. Reproduction of the three Digits pilots (exp02)

The pilot's code, seeds and logs are unavailable, so the protocol was reconstructed from the reported
configuration: Digits, 40 nodes (4 per class), per-class k-means initialisation, 100 mutation attempts,
accept a mutation iff selection-set accuracy improves (ties broken by margin), random control = the same
operator on a random training sample and random same-class node. Exp1 uses complete node replacement
with selection on the training set; Exp2 uses the partial update (α = 0.3) with selection on the
training set; Exp3 uses the partial update with a separate validation set (55/15/30 split). Each was run
with the reported number of seeds and with 30 seeds (`results/exp02_pilot_digits_*`, figure
`results/figures/fig_pilot_digits.png`).

| experiment | n seeds | k-means | random | directed | directed − k-means [95% CI] | Wilcoxon p | wins/losses/ties | directed − random (p) | reported (k-means / random / directed) |
|---|---|---|---|---|---|---|---|---|---|
| Exp1 replacement | 5 | 96.70 | 96.52 | 96.78 | +0.07 [−0.19, 0.33] | 0.75 | 2/1/2 | +0.26 (0.38) | 96.53 / 95.78 / 95.82 |
| Exp1 replacement | 30 | 96.49 | 96.38 | 96.37 | −0.12 [−0.25, 0.01] | 0.11 | 8/17/5 | −0.01 (0.67) | |
| Exp2 partial α 0.3 | 5 | 96.70 | 96.81 | 96.93 | +0.22 [−0.19, 0.67] | 0.69 | 3/2/0 | +0.11 (0.94) | 96.36 / 96.18 / 96.80 |
| Exp2 partial α 0.3 | 30 | 96.49 | 96.38 | 96.69 | +0.20 [0.01, 0.40] | 0.08 | 16/11/3 | +0.31 (0.03) | |
| Exp3 partial, val split | 10 | 96.04 | 95.65 | 96.19 | +0.15 [−0.09, 0.43] | 0.72 | 4/5/1 | +0.54 (0.13) | 96.47 / 96.49 / 96.71 |
| Exp3 partial, val split | 30 | 96.23 | 95.79 | 96.41 | +0.18 [−0.02, 0.38] | 0.12 | 17/10/3 | +0.62 (0.001) | |

Digits test accuracy (%), acceptance by accuracy with margin tie-break; the strict-accuracy acceptance
variant is in `results/analysis.md` and changes nothing qualitatively.

The qualitative pattern of the pilots reproduces: complete replacement (Exp1) gives nothing or slightly
hurts; the partial update (Exp2, Exp3) gives a small positive difference over k-means of the same sign and
size as reported (+0.2 vs +0.44 reported for Exp2; +0.18 vs +0.24 for Exp3; the pilot's 7/2/1 win record
for Exp3 is matched by 17/10/3 here). The effect is, however, not established at the reported sample
sizes: with 5 or 10 seeds the 95% CI spans zero in every case, and with 30 seeds only Exp2 has a CI that
excludes zero (barely: [0.01, 0.40], Wilcoxon p = 0.08). The Digits set has 540 test items, so one item
is 0.19 pp; the reported differences are one to three test items. The pilots are therefore consistent
with a real effect of roughly +0.2 pp and equally consistent with no effect. The larger and consistent
finding is the one the pilots did not emphasise: directed mutations beat *random* mutations under the
same acceptance test when a separate validation set is used (Exp3, +0.6 pp, p = 0.001), because random
attract-mutations accepted on a tiny validation set over-fit it (acceptance rate 0.26 vs 0.06).


## 7. MNIST, offline protocol (exp03)

Ten seeds, 2000 mutation attempts per evolutionary variant, α = 0.3 unless stated, LVQ rates chosen on
validation from {0.01, 0.03, 0.1}, 3 epochs. Figure: `results/figures/fig_mnist_main.png` (dot plots with
95% CIs) and `fig_mnist_alpha_sweep.png`. Full tables with per-class accuracy, McNemar counts and
compute are in `results/analysis.md`; raw rows in `results/exp03_mnist_main_runs.csv`.

| method | 100 slots | 200 slots | 500 slots | note |
|---|---|---|---|---|
| SAGE (online, θ 0.6, η 0.3) | 86.69 ± 0.58 | 90.29 ± 0.36 | 93.11 ± 0.18 | the original mechanism |
| NCM-multi (online k-means) | 91.62 ± 0.24 | 93.20 ± 0.24 | 94.59 ± 0.17 | repo's storage-matched baseline |
| **KMeans (batch, per class)** | **92.13 ± 0.16** | **93.50 ± 0.16** | **94.90 ± 0.13** | reference |
| LVQ1 (from SAGE, 3 epochs) | 91.91 ± 0.11 | 93.43 ± 0.10 | 94.83 ± 0.17 | ties k-means at 200/500 |
| GLVQ (from SAGE, 3 epochs) | 92.13 ± 0.12 | 93.45 ± 0.11 | 94.84 ± 0.17 | ties k-means everywhere |
| SAGE + random mutations + selection | 90.08 ± 0.16 | 91.54 ± 0.22 | 93.31 ± 0.16 | control |
| SAGE + EDDN attract, α 0.05 | 89.67 ± 0.39 | 91.59 ± 0.26 | 93.47 ± 0.17 | |
| SAGE + EDDN attract, α 0.10 | 90.40 ± 0.56 | 92.09 ± 0.17 | 93.64 ± 0.16 | |
| SAGE + EDDN attract, α 0.20 | 90.90 ± 0.26 | 92.29 ± 0.15 | 93.81 ± 0.15 | best α at every capacity |
| SAGE + EDDN attract, α 0.30 | 90.83 ± 0.40 | 92.14 ± 0.18 | 93.71 ± 0.22 | the pilot's α |
| SAGE + EDDN attract, α 0.50 | 89.80 ± 0.36 | 91.44 ± 0.28 | 93.38 ± 0.15 | |
| SAGE + EDDN, accept-all (no rollback) | 90.91 ± 0.43 | 92.03 ± 0.35 | 93.54 ± 0.27 | rollback ablation |
| SAGE + all 7 operators | 91.12 ± 0.30 | 92.22 ± 0.26 | 93.82 ± 0.25 | incl. split/merge/redistribute |
| SAGE + all 7, 4 candidates, per-class no-regression | 90.24 ± 0.46 | 92.44 ± 0.16 | 93.95 ± 0.26 | "Full" |
| KMeans + all 7, 4 candidates, no-regression | 92.60 ± 0.13 | 93.51 ± 0.21 | 94.76 ± 0.17 | evolution on top of k-means |

Mean ± SD of test accuracy (%) over 10 seeds. Every SAGE-initialised evolutionary variant is below
k-means on 10/10 seeds at every capacity (paired Wilcoxon p = 0.002, pooled McNemar p < 1e-30).

What the table says:

1. **Evolution repairs a large part of SAGE's deficit but not all of it.** At 100 slots error-driven
   attract mutations add +4.1 pp to SAGE (86.7 → 90.8) and still trail k-means by 1.3 pp; at 500
   slots the gain is +0.6 pp and the deficit 1.2 pp. The per-class table shows where the deficit sits:
   classes 4, 5, 8 and 9 (the multi-modal digits) are 2–4 pp below k-means after evolution.
2. **Most of the gain is the acceptance loop, not the error targeting.** Random mutations with the same
   accept/reject test reach 90.1 at 100 slots, i.e. 3.4 of the 4.1 pp. The error-directed proposal
   adds 0.7 pp (p = 0.002 vs random). This matches the reviewer concern recorded in the literature
   review: the (1+1)-ES loop on its own already does most of the work.
3. **Rollback does not help in the offline setting.** Accepting every attract mutation (the
   "no rollback" ablation, which is then simply LVQ1's correct-winner step applied to errors) is as good
   as selection (90.91 vs 90.83 at 100 slots; 92.03 vs 92.14 at 200; 93.54 vs 93.71 at 500, none
   significant). Selection costs 10k dot products per attempt and buys nothing here.
4. **The selection set is overfitted.** Validation accuracy of the evolved models exceeds test accuracy
   by 2.2 pp (100 slots), 2.8 pp (200) and 2.7 pp (500), whereas the gap is ≤ 0.1 pp for SAGE, k-means
   and LVQ. The greedy acceptance of 2000 candidates on a 10k-item set selects for validation noise (a
   winner's curse). Section 9 quantifies this with budget curves and tests remedies.
5. **Structural operators help a little; the "Full" configuration helps at larger capacity.** All seven
   operators beat attract-only by +0.3 pp (100 slots) and +0.1 pp (500 slots). Four competing
   candidates with the per-class no-regression constraint are better at 200 and 500 slots
   (+0.2 pp) but worse at 100, where the constraint (δ = 0 on every class) rejects most candidates
   (acceptance rate 0.07 vs 0.12).
6. **Starting from the better memory matters more than the mutation rule.** Evolution on top of the
   k-means memory gives +0.47 pp at 100 slots (10/10 seeds, pooled McNemar p = 9e-15), 0.0 at 200 and
   −0.14 at 500. The only configuration that beats k-means in this experiment therefore starts from
   k-means, and its validation/test gap (1.6 pp) says that part of its validation gain is noise.
7. **LVQ is the cheapest way to close the gap.** Three epochs of LVQ1 or GLVQ from the SAGE memory
   (1–2 s, 15M dot products at 100 slots) reach 91.9–92.1, which is what 2000 evolution attempts
   (8–40 s) do not reach. GLVQ ties k-means at every capacity.


**30-seed confirmation at 100 slots** (`results/exp03_mnist_main_n30_runs.csv`, 30 seeds, each a
different split and write order): SAGE 86.85 ± 0.51, NCM-multi 91.56 ± 0.19, KMeans 92.10 ± 0.15,
LVQ1 91.98 ± 0.16, GLVQ 92.12 ± 0.14, SAGE+Rand 90.14 ± 0.29, SAGE+EDDN α 0.2 91.03 ± 0.42 (95 % CI
[90.88, 91.17]), α 0.3 90.86 ± 0.44, accept-all 90.82 ± 0.37, all-7 operators 91.13 ± 0.29, Full
90.18 ± 0.38, KMeans+Full 92.56 ± 0.17. Every SAGE-initialised evolved variant loses to k-means on 30/30
seeds (Wilcoxon p < 1e-5); KMeans+Full beats k-means on 30/30 (+0.46 pp, 95 % CI of the difference
[0.42, 0.51]); GLVQ ties k-means (p = 0.51). The 10-seed conclusions stand without change.

The α sweep is flat-topped: 0.2 and 0.3 are equivalent, 0.05 is too small to repair SAGE's slots within
2000 attempts, and 0.5 over-fits single samples.


## 8. Class-incremental MNIST (exp04)

Ten random orderings (one per seed, each with its own data subsample) and ten seeds of the adversarial
ordering 0…9; 100 slots; 500 mutation attempts per task. Figure: `results/figures/fig_mnist_incremental.png`.
Rows: `results/exp04_mnist_incremental_runs.csv`; accuracy matrices: `..._accmatrix_mean.json`.

| method | final % (random) | first-task % | BWT | final % (adversarial) | first-task % | bytes |
|---|---|---|---|---|---|---|
| SGD-MLP | 19.66 ± 0.19 | 0.0 | −98.9 | 19.54 | 0.0 | 38 440 |
| Replay (200 raw samples) | 82.53 ± 1.76 | 81.1 | −19.5 | 81.29 | 89.3 | 91 240 |
| SAGE | 86.32 ± 0.46 | 88.7 | −5.5 | 85.91 | 97.5 | 26 400 |
| NCM-multi | 90.55 ± 0.36 | 91.6 | −4.3 | 90.75 | 98.0 | 26 400 |
| **KMeans** | **91.41 ± 0.31** | 92.5 | −3.8 | **91.42** | 98.1 | 26 400 |
| KMeans (+50 slots = buffer bytes) | 92.30 ± 0.31 | 93.5 | −3.4 | 92.38 | 98.4 | 39 600 |
| LVQ1 on each task | 91.18 ± 0.38 | 90.9 | −5.3 | 91.45 | 97.5 | 26 400 |
| SAGE + random mutations | 87.80 ± 0.56 | 86.6 | −6.0 | 87.96 | 96.2 | 26 400 |
| SAGE + EDDN attract | 88.08 ± 0.33 | 87.7 | −6.8 | 88.12 | 96.8 | 26 400 |
| SAGE + all 7 operators, no protection | 63.26 ± 3.56 | 31.7 | −43.4 | 57.01 | 24.0 | 26 400 |
| SAGE + all 7, old classes frozen | 86.97 ± 0.57 | 85.7 | −8.0 | 86.57 | 96.9 | 26 400 |
| SAGE + Full, no protection | 69.06 ± 3.27 | 56.0 | −36.3 | 64.40 | 59.5 | 26 400 |
| SAGE + Full, buffer constraint (5/class) | 74.91 ± 3.69 | 64.4 | −28.5 | 73.91 | 76.8 | 39 250 |
| SAGE + Full, buffer constraint + frozen | 87.17 ± 0.55 | 84.8 | −8.5 | 86.81 | 96.4 | 39 250 |

"Full" = all seven operators, four competing candidates, lifetime utility, class-balanced fitness.
FWT is 0 for every prototype method by construction (a class has no prototypes before its task).

Findings:

1. **The attract-only evolution helps SAGE modestly and does not forget** (+1.8 pp, BWT −6.8 vs −5.5 for
   SAGE; the attract operator only ever touches prototypes of the class being learned). It remains
   3.3 pp below per-class k-means (10/10 orderings) and below LVQ1 run on each task.
2. **Directedness contributes almost nothing here**: random mutations with the same acceptance loop
   reach 87.8 vs 88.1 (p = 0.16 on random orderings).
3. **Any operator that can touch old-class slots is a forgetting engine in the incremental setting.**
   `repel` moves an old prototype away from a new-class sample by a 0.3 step; `redistribute` takes the
   "least useful" slot, and usefulness measured on the current task's data is zero for every old class.
   Without protection the first task drops from 89 % to 32 %. The 5-sample-per-class buffer constraint
   (δ = 0) catches only part of the damage (first task 64 %), because the damage is to regions the five
   samples do not cover; freezing the old classes' slots removes the forgetting entirely (first task 85–86 %)
   but also removes the gain, leaving the method at SAGE's level (87.0–87.2 vs 86.3).
4. The k-means given the buffer's bytes as extra slots (92.3) is better than every evolved variant,
   so the buffer is better spent on prototypes than on protection.

**Selection on the task's write slice instead of the held-out slice** (`results/exp04_mnist_incremental_seltrain_runs.csv`,
same protocol, selection set = the 3600 samples being written + buffer): no better. SAGE+EDDN 87.27 ± 0.68
(vs 88.08 with the held-out slice), SAGE+Rand 88.54 ± 0.45, all-operator variants unchanged
(structural without freezing 54.7, frozen 86.5–86.8). A larger selection set does not cure the incremental
failure because the failure is in *what* is selected for (current-task accuracy), not in selection noise.

5. **Negative BWT for the "cannot forget" methods** (SAGE, k-means, NCM-multi: −3.8 to −5.5) is not
   overwriting; it is interference: the 10-way decision gets harder as more classes' prototypes compete.
   It is the floor any fixed-prototype method pays, and evolution does not lower it.


### 8c. Zero-storage protection by prototype anchors (exp04 with `SE_ANCHOR=1`)

A second attempt at forgetting protection that stores no samples: at the start of each task every
slot learned so far is anchored to a snapshot of its key, and a mutation is rejected if it would
re-label or free an anchored slot or move it to cosine < τ from its anchor (τ = 1 is "frozen"; τ < 1
allows bounded boundary refinement). Tested with the first-generation operators (Full) and the
second-generation ones (v2, Section 9c), MNIST, 100 slots, 10 random orderings (`results/
exp04_mnist_incremental_anchor_runs.csv`):

| method | final % | first task % | forgetting | acceptance |
|---|---|---|---|---|
| SAGE | 86.32 ± 0.46 | 88.7 | 5.5 | – |
| KMeans | 91.41 ± 0.31 | 92.5 | 3.8 | – |
| LVQ1 (per task) | 91.18 ± 0.38 | 90.9 | 5.3 | – |
| SAGE+Full, no protection | 69.06 ± 3.27 | 56.0 | 36.3 | 0.23 |
| SAGE+Full, frozen (τ = 1) | 87.18 ± 0.55 | 84.8 | 8.5 | 0.11 |
| SAGE+Full, anchor τ = 0.9 | 82.47 ± 1.58 | 71.7 | 17.2 | 0.15 |
| SAGE+v2, no protection | 56.96 ± 5.38 | 33.7 | 51.8 | 0.17 |
| SAGE+v2, frozen | 87.07 ± 0.70 | 85.1 | 8.7 | 0.11 |
| SAGE+v2, anchor τ = 0.97 | 86.48 ± 0.70 | 80.5 | 10.1 | 0.09 |
| SAGE+v2, anchor τ = 0.9 | 81.45 ± 1.58 | 68.4 | 19.5 | 0.12 |
| SAGE+v2, anchor τ = 0.8 | 73.11 ± 2.72 | 53.5 | 30.7 | 0.13 |

The adversarial ordering gives the same picture (v2 anchor 0.97: 87.7 final, 95.2 first task; frozen
86.6 / 96.3). **Forgetting is monotone in the slack**: every bit of freedom given to old prototypes is
spent moving them towards the current task, because that is the only direction the current data
rewards; the anchor bounds how far, not whether. The second-generation batch operator, which moves
many prototypes at once, makes the unprotected collapse worse (57 %). Frozen old classes remain the
only safe mode and give +0.8 pp over SAGE, 4.3 pp below per-class k-means. The negative result of
Section 8 therefore holds for both operator generations: without data from old classes, error-driven
prototype evolution cannot be both useful and safe in class-incremental learning.

### 8d. The Cube/Sphere speculation: evolving the address layout of SAGE-grid (exp11)

The repository's SAGE-grid (3-D Fibonacci-sphere addressing with a random Gaussian projection, last
write wins) collapses to 18 % on class-incremental MNIST. The speculation tested here is whether an
evolved address layout can rescue it. `sage_evolution/grid.py` ports the grid write rule exactly
(verified: identical keys and labels to a step-by-step replay; random-projection grid offline = 45 %,
matching the repository's order of magnitude) and adds a (1+4) evolution strategy over the
projection P (64 × 3), the 100 slot positions on the sphere, or both, with fitness = training
accuracy of the grid rewritten from scratch with the candidate layout (500 generations ≈ 2000
rewrites, 7 minutes per layout). Repository MNIST protocol, 5 seeds (`results/exp11_grid_layout_*`):

| layout | offline test % | cell purity % | class-incremental test % | first task % |
|---|---|---|---|---|
| SAGE-pc (embedding-addressed, reference) | 86.08 ± 0.45 | – | 86.08 | 81.6 |
| KMeans (reference) | 91.08 ± 0.66 | – | – | – |
| grid, random projection (repository) | 45.16 ± 2.94 | 19.3 | 16.76 ± 1.14 | 0.0 |
| grid, PCA-3 projection | 51.67 ± 3.62 | 28.6 | 20.02 ± 3.48 | 0.0 |
| grid, evolved projection | 59.27 ± 4.56 | 22.4 | 17.99 ± 1.47 | 0.0 |
| grid, evolved positions | **63.97 ± 2.94** | 21.2 | 17.48 ± 0.96 | 0.0 |
| grid, evolved both | 57.49 ± 2.35 | 21.9 | 18.36 ± 2.56 | 0.0 |
| grid, projection evolved per task (honest incremental) | – | – | 19.01 ± 0.61 | 0.0 |

Three conclusions. (i) **Offline, the layout matters and evolution finds a much better one**: +19 pp
over the repository's random projection (64 vs 45 %), still improving slowly at 500 generations
(curve in `results/figures/fig_grid_layout.png`). Evolving the slot positions beats evolving the
projection: the positions can be crowded into the regions of the 3-D projection where classes are
dense, whereas the projection is stuck with 3 output dimensions. (ii) **The 3-D bottleneck is the
real ceiling**: even the best evolved grid is 22 pp below SAGE-pc and 27 pp below k-means on the same
100 slots, and cell purity stays near 20 %, i.e. most writes into a cell carry a label different from
the cell's final label. Three addressing coordinates cannot separate ten classes of 64-d data; no
layout fixes that. (iii) **Class-incrementally, nothing changes (17–20 %, first task 0 %)**. The
failure there is not the layout at all but the write rule: the latest task overwrites the label of
every cell it touches, and with 3-D addresses every task touches almost every cell. A layout
designed with full knowledge of all classes (the oracle rows) does not help either. The 18 % of the
repository is therefore a property of "last write wins" under coarse addressing, and the cure is the
one the repository already implements in SAGE-pc: address by class-aware prototypes, not by a
fixed geometric grid. The Cube/Sphere idea is not rescued by evolution.

## 9. Ablations and mechanism development (exp05)

Ten seeds, 100 slots, 2000 attempts unless stated. Reference configuration (REF) = SAGE memory,
error-directed `attract` with α 0.3, one candidate, selection on the 10k validation split. Paired tests
vs REF and vs the k-means memory. Full table: `results/analysis.md` §Ablations; rows:
`results/exp05_ablations_runs.csv`; budget curves: `results/exp05_ablations_curves.csv`,
figure `results/figures/fig_budget_curve.png`.

| group | variant | test % | selection-set % | Δ vs REF | Δ vs KMeans |
|---|---|---|---|---|---|
| reference | REF | 90.83 ± 0.40 | 93.05 | – | −1.30 |
| classical | KMeans (init only) | 92.13 ± 0.16 | 91.77 | +1.30 | 0 |
| classical | GLVQ 20 epochs from SAGE | 92.23 ± 0.06 | 92.02 | +1.40 | +0.10 (p 0.09) |
| classical | KMeans + GLVQ 20 epochs | 92.30 ± 0.10 | 92.14 | +1.47 | +0.17 (p 0.01) |
| selection set | train 50k instead of val 10k | 91.70 ± 0.30 | 91.39 | +0.87 | −0.44 |
| selection set | train 50k, confirm on val | 91.31 ± 0.34 | 92.35 | +0.49 | −0.82 |
| selection set | val, minimum gain 0.1 pp | 88.16 ± 0.66 | 88.37 | −2.66 | −3.97 |
| proposal | random sample + slot | 90.08 ± 0.16 | 91.65 | −0.74 | −2.05 |
| proposal | accept-all (no rollback) | 90.91 ± 0.43 | 93.15 | +0.08 (n.s.) | −1.22 |
| fitness | strict accuracy | 90.65 ± 0.34 | 92.94 | −0.17 (n.s.) | −1.48 |
| fitness | GLVQ cost surrogate | 90.03 ± 0.41 | 90.10 | −0.79 | −2.10 |
| fitness | class-balanced accuracy | 90.68 ± 0.41 | 93.07 | −0.15 (n.s.) | −1.45 |
| operators | attract toward error centroid | 91.36 ± 0.48 | 93.32 | +0.53 | −0.77 |
| operators | attract + repel (LVQ2.1-like) | 91.70 ± 0.17 | 93.89 | +0.88 | −0.43 |
| operators | structural only (split/merge/redistribute) | 89.03 ± 0.40 | 89.77 | −1.79 | −3.10 |
| operators | all 7 | 91.12 ± 0.30 | 92.90 | +0.29 (n.s.) | −1.02 |
| operators | all but redistribute | 90.87 ± 0.35 | 92.83 | +0.05 (n.s.) | −1.26 |
| candidates | all 7, 4 candidates | 92.02 ± 0.26 | 94.73 | +1.20 | −0.11 (n.s.) |
| candidates | all 7, 8 candidates | 92.37 ± 0.22 | 95.32 | +1.54 | +0.24 (p 0.01) |
| utility | all 7, lifetime utility | 90.83 ± 0.37 | 92.73 | 0.00 | −1.30 |
| init | NCM-multi memory, attract | 91.92 ± 0.15 | 94.04 | +1.10 | −0.21 |
| init | KMeans memory, attract | 92.04 ± 0.25 | 94.20 | +1.21 | −0.09 (n.s.) |
| init | KMeans, all 7, 4 candidates | 92.96 ± 0.23 | 95.36 | +2.13 | +0.83 |
| **combined** | **SAGE, all 7, 4 candidates, selection on train** | **93.03 ± 0.27** | 92.82 | **+2.20** | **+0.90** (10/10, p 0.002) |
| combined | same, random proposals (control) | 92.13 ± 0.22 | 91.89 | +1.30 | 0.00 (n.s.) |
| combined | same, without redistribute | 92.94 ± 0.19 | 92.76 | +2.11 | +0.81 |
| combined | same, lifetime utility | 92.98 ± 0.20 | 92.73 | +2.15 | +0.85 |
| combined | same, confirm on val | 92.66 ± 0.09 | 93.80 | +1.83 | +0.53 |
| combined | KMeans memory, all 7, 4 candidates, selection on train | **93.68 ± 0.15** | 93.45 | +2.85 | **+1.55** (10/10, p 0.002) |
| combined | KMeans memory, centroid attract, selection on train | 92.85 ± 0.22 | 92.63 | +2.03 | +0.72 |
| α (centroid op) | 0.05 / 0.10 / 0.20 / 0.50 | 89.79 / 90.67 / 91.22 / 91.18 | | | |

Readings, in the order that matters:

1. **The selection set was the problem.** With 2000 greedy acceptances on 10k validation items the
   selection accuracy runs 2.2 pp ahead of test; selecting on the 50k training items instead lifts test
   accuracy by +0.87 pp and brings the selection-set/test gap to 0.2 pp. The budget curves make the
   mechanism visible: with validation selection, validation accuracy keeps climbing to 94.6 % at 8000
   attempts while test accuracy flattens at 91.5 %; with training-set selection both rise together to
   93.5 % / 92.5 %. A confirmation set (accept only if a second set does not worsen) helps less than simply
   using more data for selection, and a minimum-gain threshold starves the search (acceptance 0.01).
   Selection on the training set costs 5× more per attempt (75 s vs 11 s here).
2. **Competing candidates are the second lever.** One → four → eight candidates per generation (all
   operators, validation selection): 91.12 → 92.02 → 92.37, at 4× and 8× the cost. The (1+λ) selection
   among diverse operator proposals is worth more than any single operator choice.
3. **Error-direction matters once the rest is in place.** In the combined configuration the undirected
   control (same operators, same four candidates, same training-set selection) lands exactly on k-means
   (92.13) while the directed version reaches 93.03: +0.9 pp for targeting the wrong-winner / nearest-correct
   pair, 10/10 seeds. In the single-operator reference the same comparison is +0.75 pp.
4. **Rollback is not the active ingredient offline**; accept-all ties REF. Selection matters through
   *choosing among candidates*, not through vetoing single ones. (In the incremental setting, Section 8,
   rollback with a proper constraint is what would be needed, and the data to evaluate it are missing.)
5. **Fitness function**: 0/1 accuracy with a margin tie-break is best; the smooth GLVQ cost is a worse
   selection signal for this search (−0.8 pp), which separates the evolutionary procedure from GLVQ
   proper (GLVQ itself, trained by its gradient, reaches 92.2).
6. **Operators**: repulsion of the wrong winner is the most useful single addition to attract (+0.9 pp,
   i.e. LVQ2.1's pair step beats LVQ1's half step); the centroid variant of attract is a cheaper +0.5 pp.
   Structural operators alone are harmful (−1.8 pp: replacing prototypes with raw samples is a bad move
   unless paired with fine moves); in the mix they contribute through candidate diversity. Redistribution
   of slots between classes, the least-precedented operator, is worth only +0.1 pp offline (n.s.); the
   allocations it produces are sensible (class 1 gives up 2–4 slots, classes 8 and 9 gain) but the
   classifier barely profits. Lifetime utility makes no difference offline.
7. **Initialisation**: the same evolution from the k-means memory is 0.65 pp better than from SAGE's
   (93.68 vs 93.03), and k-means + attract-only already ties k-means. SAGE's online write leaves a
   deficit that 2000 attempts repair only partly; the best practical recipe is k-means (or SAGE followed by
   a GLVQ pass) and then directed evolution with several candidates selected on the training set.

The combined configuration is the "better mutation mechanism" the task asked for if the proposal failed;
Section 9b confirms it on fresh seeds.


### 9b. Confirmation on fresh seeds (exp06)

The configuration selected in Section 9 (all seven operators, four candidates per attempt, selection on
the full training set, 2000 attempts, α = 0.3) was fixed *before* this experiment and re-run on 30 seeds
(100–129) that share nothing with the development seeds 0–29, against the strongest classical baselines.
GLVQ-20 is 20 epochs of GLVQ with the learning rate chosen on the validation split; "+Evo-random" is the
same evolution with undirected proposals. Source: `results/exp06_confirm_mnist_cap100_*`,
`logs/exp06_confirm_mnist_cap100.log`.

**MNIST, 100 slots, 30 fresh seeds (test accuracy %)**

| method | mean | SD | 95% CI | vs k-means (pp) | Wilcoxon p | wins/losses | pooled McNemar (b / c, p) | val % | wall s |
|---|---|---|---|---|---|---|---|---|---|
| SAGE (original write) | 86.85 | 0.41 | [86.71, 86.99] | −5.25 | 1.7e-6 | 0/30 | 6355 / 22116, ≈0 | 86.03 | 0 |
| KMeans (per class) | 92.10 | 0.17 | [92.04, 92.16] | 0 | – | – | – | 91.78 | 0 |
| GLVQ-20 (from SAGE) | 92.18 | 0.09 | [92.14, 92.21] | +0.07 | 0.043 | 18/11 | 7054 / 6830, 0.058 | 91.99 | 51 |
| KMeans+GLVQ-20 | 92.24 | 0.13 | [92.19, 92.28] | +0.13 | 0.0017 | 20/10 | 6179 / 5778, 2.5e-4 | 92.04 | 52 |
| SAGE+Evo-random (control) | 92.15 | 0.24 | [92.07, 92.23] | +0.05 | 0.24 | 17/12 | 9305 / 9158, 0.28 | 91.71 | 164 |
| **SAGE+Evo (directed)** | **92.99** | 0.22 | [92.91, 93.07] | **+0.89** | 1.7e-6 | **30/0** | 11345 / 8682, 3.7e-79 | 92.81 | 165 |
| **KMeans+Evo (directed)** | **93.69** | 0.20 | [93.62, 93.76] | **+1.59** | 1.7e-6 | **30/0** | 9939 / 5165, ≈0 | 93.50 | 155 |

The development-seed estimates (93.03 / 92.13 / 93.68 in Section 9) are reproduced to within 0.05 pp,
so the ablation selection did not overfit to its seeds. Three things are now established for MNIST at
the original benchmark capacity:

1. Directed evolution from the original SAGE memory beats per-class k-means on every one of 30 fresh
   seeds (+0.89 pp; the per-item pooled McNemar test has p < 1e-78). It also beats the best LVQ-family
   baseline we could build with the same prototypes (KMeans+GLVQ-20, 92.24) by 0.75 pp.
2. The *direction* is the cause, not the evolutionary machinery: the undirected control with identical
   operators, candidates, budget and selection set is statistically indistinguishable from k-means
   (+0.05 pp, p = 0.24; pooled McNemar p = 0.28).
3. The gain is additive with a good initialisation: from the k-means memory the same procedure reaches
   93.69, 1.59 pp over k-means, again 30/0. The val/test gap is 0.2 pp in both directed rows, i.e. the
   training-set selection removed the winner's curse seen in Section 7.

The price is compute: ≈160 s of single-core wall per model versus 0.3 s for k-means and ≈50 s for
20 epochs of GLVQ with three learning rates, at identical memory (100 × 64 floats + labels/counters) and
identical inference cost. In Section 7 the proposal as specified (attract-only, α = 0.3, one candidate,
validation-set selection) gave 90.8 at the same capacity: the whole difference between "fails to reach
k-means" and "beats it 30/0" is selection set × candidate count × operator mix, none of which is in the
original proposal.

**Fashion-MNIST, 100 slots, 10 fresh seeds (test accuracy %)**. Source: `results/exp06_confirm_fashion_cap100_*`.

| method | mean | SD | 95% CI | vs k-means (pp) | wins/losses | pooled McNemar p | val % |
|---|---|---|---|---|---|---|---|
| SAGE (original write) | 73.58 | 0.75 | [73.16, 74.02] | −5.71 | 0/10 | ≈0 | 74.20 |
| KMeans (per class) | 79.30 | 0.32 | [79.10, 79.48] | 0 | – | – | 80.01 |
| GLVQ-20 (from SAGE) | 81.15 | 0.15 | [81.06, 81.23] | +1.85 | 10/0 | 1e-64 | 81.77 |
| KMeans+GLVQ-20 | 81.25 | 0.15 | [81.16, 81.34] | +1.96 | 10/0 | 1e-75 | 81.94 |
| SAGE+Evo-random (control) | 80.95 | 0.30 | [80.76, 81.12] | +1.65 | 10/0 | 1e-48 | 81.69 |
| **SAGE+Evo (directed)** | **81.69** | 0.23 | [81.55, 81.82] | **+2.40** | **10/0** | 1e-99 | 82.23 |
| **KMeans+Evo (directed)** | **82.15** | 0.22 | [82.01, 82.28] | **+2.86** | **10/0** | 1e-160 | 82.86 |

Paired contrasts that matter (Wilcoxon over seeds; pooled per-item McNemar):

| contrast | MNIST (30 seeds) | Fashion-MNIST (10 seeds) |
|---|---|---|
| SAGE+Evo − SAGE+Evo-random | +0.84, 30/0, p = 4e-70 | +0.75, 10/0, p = 2e-13 |
| SAGE+Evo − GLVQ-20 | +0.81, 30/0, p = 1e-67 | +0.54, 10/0, p = 9e-8 |
| SAGE+Evo − KMeans+GLVQ-20 | +0.75, 30/0, p = 1e-58 | +0.44, 10/0, p = 1e-5 |
| KMeans+Evo − KMeans+GLVQ-20 | +1.46, 30/0, p < 1e-250 | +0.90, 10/0, p = 3e-19 |
| KMeans+Evo − SAGE+Evo | +0.70, 29/1, p = 9e-55 | +0.46, 10/0, p = 8e-6 |

Fashion-MNIST differs from MNIST in one respect: here *undirected* evolution already beats k-means by
1.65 pp, i.e. on this dataset, where k-means quantisation is a poor classifier (Section 10), any
accepted move of an LVQ-type step helps. The directed version still adds 0.75 pp on top, on every seed,
and is the only prototype method in this study that beats 20 epochs of GLVQ on Fashion-MNIST at 100
slots (by 0.4–0.5 pp; GLVQ in turn beats LVQ1, 80.9, Section 10). A 100-slot evolved memory is still
below a 500-slot LVQ1 memory (82.8, Section 10), so the gain is a better use of a fixed budget, not a
substitute for capacity. The validation/test gap on Fashion is +0.5 to +0.7 pp for every method
including GLVQ, i.e. it is a property of the split, not of the selection.

**MNIST, 20 slots (2 per class), 10 fresh seeds**. Source: `results/exp06_confirm_mnist_cap20_*`.

| method | mean | SD | 95% CI | vs k-means (pp) | wins/losses | pooled McNemar p | val % |
|---|---|---|---|---|---|---|---|
| SAGE (original write) | 66.48 | 2.03 | [65.32, 67.69] | −18.65 | 0/10 | ≈0 | 65.80 |
| KMeans (per class) | 85.13 | 0.11 | [85.07, 85.20] | 0 | – | – | 84.37 |
| GLVQ-20 (from SAGE) | 86.67 | 0.07 | [86.63, 86.71] | +1.54 | 10/0 | 2e-95 | 85.83 |
| KMeans+GLVQ-20 | 86.66 | 0.07 | [86.62, 86.71] | +1.53 | 10/0 | 1e-94 | 85.83 |
| SAGE+Evo-random (control) | 88.34 | 0.49 | [88.03, 88.61] | +3.21 | 10/0 | 2e-241 | 87.64 |
| **SAGE+Evo (directed)** | **88.57** | 0.59 | [88.21, 88.90] | **+3.43** | 10/0 | 2e-247 | 87.88 |
| **KMeans+Evo (directed)** | **89.35** | 0.36 | [89.13, 89.55] | **+4.22** | 10/0 | ≈0 | 88.90 |

Contrasts: SAGE+Evo − GLVQ-20 = +1.89 (10/0, pooled p = 1e-83); KMeans+Evo − KMeans+GLVQ-20 = +2.69
(10/0); but SAGE+Evo − SAGE+Evo-random = **+0.22, 6/4 seeds, Wilcoxon p = 0.7** (pooled per-item
p = 0.02). At two prototypes per class the evolutionary search beats every classical method by a wide
margin (the limited-memory result of Section 12, now with the full operator set: +3.4 pp over k-means
instead of +2.1), but the *direction* of the proposals no longer matters: with only 20 slots an
undirected proposal hits a relevant prototype anyway, and selection among four candidates does the
work. This is consistent with the attribution: error-direction is a way of finding the responsible
prototype, which is a search problem whose difficulty grows with capacity. Here the original SAGE write
itself is catastrophic (66 %: the eviction rule with two slots per class discards most of the class
structure), so any post-processor looks good; the fair baseline is GLVQ, and the evolved memory beats
it by 1.9–2.7 pp at equal capacity.

**MNIST, 500 slots (50 per class), 10 fresh seeds**. Source: `results/exp06_confirm_mnist_cap500_*`.

| method | mean | SD | 95% CI | vs k-means (pp) | wins/losses | pooled McNemar p | val % | wall s |
|---|---|---|---|---|---|---|---|---|
| SAGE (original write) | 93.19 | 0.27 | [93.04, 93.35] | −1.70 | 0/10 | 3e-124 | 92.64 | 0 |
| KMeans (per class) | 94.89 | 0.07 | [94.85, 94.93] | 0 | – | – | 94.86 | 1 |
| GLVQ-20 (from SAGE) | 95.01 | 0.05 | [94.98, 95.04] | +0.12 | 10/0 | 0.034 | 94.98 | 57 |
| KMeans+GLVQ-20 | 94.98 | 0.09 | [94.93, 95.03] | +0.10 | 8/2 | 0.057 | 95.01 | 58 |
| SAGE+Evo-random (control) | 94.15 | 0.16 | [94.06, 94.24] | −0.74 | 0/10 | 7e-28 | 93.95 | 703 |
| SAGE+Evo (directed) | 94.59 | 0.24 | [94.45, 94.73] | **−0.30** | 2/8 | 2e-5 | 94.69 | 680 |
| **KMeans+Evo (directed)** | **95.24** | 0.20 | [95.12, 95.35] | **+0.35** | 10/0 | 3e-11 | 95.20 | 659 |

Contrasts: SAGE+Evo − SAGE+Evo-random = +0.44 (10/0, pooled p = 1e-10); SAGE+Evo − GLVQ-20 = **−0.42
(0/10)**; KMeans+Evo − KMeans+GLVQ-20 = +0.25 (8/1, p = 2e-5); KMeans+Evo − SAGE+Evo = +0.64 (10/0).

**At 500 slots the recipe does not beat the baselines from the SAGE memory.** With the same 2000-attempt
budget, i.e. four attempts per slot instead of twenty, directed evolution closes only 1.4 of SAGE's
1.7 pp deficit to k-means and ends 0.3 pp below it and 0.4 pp below GLVQ, on 8 of 10 seeds. From the
k-means memory it is still the best method (+0.35 pp over k-means, +0.25 over GLVQ, 10/0 and 8/1), and
direction still matters (+0.44 over the control, 10/0), but the margin has shrunk from 1.6 pp at 100
slots. The search is budget-limited, not broken: the acceptance rate over the run is 0.38 (0.28 from k-means), against
0.23 (0.15) at 100 slots and 0.10 (0.06) at 20 slots, so the 500-slot memories were still accepting
improvements at a high rate when stopped. Whether more attempts would overtake GLVQ was not tested; each 500-slot
evolution already costs 11 minutes of single-core time per model against one minute for GLVQ.

**Summary of the confirmation across capacities** (test accuracy minus per-class k-means, pp; all
fresh seeds):

| slots per class | SAGE+Evo | SAGE+Evo-random | KMeans+Evo | best GLVQ-20 | direction matters? |
|---|---|---|---|---|---|
| 2 (20 slots, MNIST) | +3.43 | +3.21 | +4.22 | +1.54 | no (p = 0.7) |
| 10 (100 slots, MNIST, 30 seeds) | +0.89 | +0.05 | +1.59 | +0.13 | yes (30/0) |
| 10 (100 slots, Fashion) | +2.40 | +1.65 | +2.86 | +1.96 | yes (10/0) |
| 50 (500 slots, MNIST) | −0.30 | −0.74 | +0.35 | +0.12 | yes (10/0) |

The gain of the evolutionary post-processor over the classical baselines decreases monotonically with
the number of prototypes per class: it is large where the classifier is capacity-starved and each
prototype's position is decisive, and vanishes where k-means quantisation is already a near-optimal
placement and a fixed mutation budget is spread over many slots. The error-direction is the active
ingredient in the middle of that range; at the low end selection alone suffices, at the high end the
whole procedure is marginal. A claim of the form "directed evolution beats k-means/GLVQ" is therefore
correct only with the capacity stated.


### 9c. Second-generation operators and the SAGE-Evolution methodology (exp10)

The ablations showed that the limiting factor of the recipe is proposal quality: 2000 attempts of
single-pair moves are slow (acceptance 0.38 → 0.1 as the memory improves) and the fixed α = 0.3 is a
compromise between coarse early moves and fine late ones. Two operators were added to address exactly
that, both gradient-free and both using only the training errors of the current error pool:

* **adaptive pair step** (`attract_repel_adaptive`): the LVQ2.1-type move of the nearest correct-class
  prototype towards the error sample and of the wrong winner away from it, with the step α drawn
  log-uniformly in [0.05, 1] per proposal so the (1+λ) selection picks the scale itself.
* **batch pair step** (`batch_pair`): every error in the pool (≤ 2048 samples) moves its own correct
  prototype and wrong winner at once, with a common step η = α·2^U(−2, 1); one proposal therefore
  encodes the whole error gradient of the pool, while the accept/reject test still guards against
  over-shooting. The undirected control uses random samples and random slots with the same batch size.

Evo-v2 = the seven first-generation operators + these two, 4 candidates per attempt, selection on the
training set, 2000 attempts, α = 0.3 base. Fresh seeds 100–104, MNIST, 100 slots, 10k validation
held out, test set used once (`results/exp10_opsv2_mnist_cap100_*`):

| method | test % (mean ± SD) | 95 % CI | vs KMeans | vs GLVQ-20 | wins/losses | pooled McNemar p vs GLVQ | wall s |
|---|---|---|---|---|---|---|---|
| SAGE | 86.92 ± 0.56 | [86.44, 87.32] | −5.19 | −5.26 | 0/5 | ≈ 0 | 0 |
| KMeans | 92.12 ± 0.21 | [91.96, 92.28] | – | −0.06 | 2/3 | 0.53 | 1 |
| GLVQ-20 (from SAGE) | 92.18 ± 0.10 | [92.12, 92.27] | +0.06 | – | – | – | 91 |
| KMeans+GLVQ-20 | 92.21 ± 0.16 | [92.09, 92.35] | +0.09 | +0.03 | 2/2 | 0.64 | 79 |
| Evo-v1 (7 ops, Section 9b recipe) | 93.16 ± 0.18 | [93.02, 93.30] | +1.05 | +0.98 | 5/0 | 4.7e-18 | 256 |
| Evo-v2-random (undirected control) | 92.30 ± 0.11 | [92.22, 92.39] | +0.18 | +0.12 | 4/1 | 0.26 | 563 |
| Evo-v2, 500 attempts | 93.78 ± 0.10 | [93.71, 93.87] | +1.67 | +1.60 | 5/0 | 1.1e-44 | 123 |
| **Evo-v2, 2000 attempts** | **94.51 ± 0.24** | [94.30, 94.69] | **+2.39** | **+2.33** | 5/0 | 4.6e-94 | 449 |
| KMeans+Evo-v2 | 94.46 ± 0.16 | [94.33, 94.58] | +2.34 | +2.28 | 5/0 | 5.5e-95 | 476 |
| GLVQ-20+Evo-v2 | 94.84 ± 0.06 | [94.80, 94.88] | +2.72 | +2.66 | 5/0 | 1.8e-139 | 503 |

Budget curves (mean test / selection accuracy, %):

| attempts | 100 | 200 | 300 | 500 | 1000 | 1500 | 2000 |
|---|---|---|---|---|---|---|---|
| Evo-v1 | 89.7 / 89.4 | 90.5 / 90.5 | 91.0 / 91.2 | 91.8 / 92.1 | 92.5 / 93.1 | 92.9 / 93.6 | 93.2 / 93.8 |
| Evo-v2 | 91.6 / 91.9 | 92.7 / 93.2 | 93.3 / 93.9 | 93.8 / 94.7 | 94.2 / 95.5 | 94.5 / 95.8 | 94.5 / 95.9 |

Reading. (i) The second generation more than doubles the gain of the first: +2.3 pp over GLVQ and
k-means instead of +1.0, on every seed, with macro-F1 moving in step (94.45 vs 92.14). (ii) It is also
four times cheaper for the same quality: 500 attempts of Evo-v2 (2 minutes) already beat 2000
attempts of Evo-v1. (iii) **Direction is the active ingredient**: the undirected control with the same
operators, batch sizes and budget ends at 92.30, i.e. at k-means, 2.2 pp below the directed run.
(iv) The starting memory stops mattering: SAGE (86.9), k-means (92.1) and GLVQ (92.2) initialisations
all end within 0.4 pp of each other, so the evolved solution is determined by the operators and the
data, not by the write rule. (v) The train/test gap of the selection (95.9 vs 94.5 at 2000 attempts)
is 1.4 pp and growing slowly; stopping earlier on a held-out validation set is the obvious guard and
costs ≈ 0.3 pp. (vi) Memory and inference cost are unchanged (100 prototypes), training cost is
7.5 minutes per model on one core against 1.5 minutes for GLVQ with its rate search.

**The SAGE-Evolution methodology, as the evidence supports it.** Start from any prototype memory of
fixed capacity (SAGE's online write rule is sufficient; k-means is not necessary). Maintain a pool of
training errors refreshed every 25 attempts. Each attempt proposes 4 candidate mutations drawn from
the nine operators (single-pair LVQ-type moves with fixed and adaptive step, repel, replace, split,
merge, redistribute, batch pair step), applies the best on the *training* data, keeps it only if
training accuracy does not fall, and protects class coverage (every class keeps ≥ 1 prototype).
Never select on the test set; report the validation accuracy along with the test accuracy. Expect
+1.5 to +2.5 pp over per-class k-means and GLVQ at 10 prototypes per class on MNIST-like data; expect
nothing in the class-incremental setting without stored or frozen old-class data (Sections 8, 8c);
and expect the gain to shrink with capacity (Section 9b) and to vanish on features where GLVQ's
gradient is far stronger than the prototype moves (CIFAR pixels, Section 10b). The remaining
datasets for Evo-v2 (Fashion-MNIST, MNIST at 20 and 500 slots, CIFAR-10 pixels and random-conv
features, CIFAR-100) are in `results/exp10_opsv2_*` as they complete; see Section 9d.

### 9d. Evo-v2 on the other datasets and capacities

EXP10_MORE_PENDING

## 10. Fashion-MNIST (exp03/exp04 with `--dataset fashion`)

Same offline protocol as Section 7, 10 seeds, PCA-64 on Fashion-MNIST (`results/exp03_fashion_main_runs.csv`,
figure `results/figures/fig_fashion_main.png`). Fashion-MNIST has strongly overlapping classes
(shirt / T-shirt / pullover / coat), so a 64-d cosine prototype classifier tops out near 80 %.

| method | 100 slots | 500 slots |
|---|---|---|
| SAGE | 73.77 ± 0.91 | 75.67 ± 0.68 |
| NCM-multi | 78.16 ± 0.53 | 81.44 ± 0.35 |
| KMeans | 79.15 ± 0.32 | 81.92 ± 0.25 |
| LVQ1 | 80.94 ± 0.13 | **82.84 ± 0.19** |
| GLVQ | **80.97 ± 0.25** | 82.67 ± 0.09 |
| SAGE + random mutations | 78.75 ± 0.32 | 79.67 ± 0.53 |
| SAGE + EDDN attract α 0.20 | 79.69 ± 0.28 | 79.64 ± 0.35 |
| SAGE + EDDN attract α 0.30 | 79.35 ± 0.40 | 80.22 ± 0.40 |
| SAGE + EDDN accept-all | 79.31 ± 0.31 | 79.83 ± 0.34 |
| SAGE + all 7 operators | 79.61 ± 0.46 | 80.44 ± 0.33 |
| SAGE + Full | 78.16 ± 0.43 | 79.66 ± 0.47 |
| KMeans + Full | 80.19 ± 0.19 | 82.45 ± 0.21 |

Fashion-MNIST sharpens the MNIST picture. With overlapping classes, discriminative prototype placement
matters more: LVQ1 and GLVQ beat k-means by 1.8 pp at 100 slots and 0.8–0.9 pp at 500. Error-driven
mutation from the SAGE memory gets about a third of that: at 100 slots α = 0.2 is +0.5 pp over k-means
(p = 0.004) and all-operator evolution +0.5 pp, but both are 1.3 pp below LVQ1, and at 500 slots every
SAGE-initialised variant is 1.5–3.6 pp *below* k-means. The validation/test gap of the evolved models is
3–4 pp here (worse than MNIST), because Fashion-MNIST's boundary regions contain many validation items
that single-sample mutations can flip without generalising. Directedness is worth +0.9 pp over random
mutations at 100 slots and +0.6 pp at 500. Evolution on top of k-means is +1.0 pp (100) and +0.5 pp
(500), still below plain LVQ1 from the SAGE memory.

**Class-incremental Fashion-MNIST** (`results/exp04_fashion_incremental_runs.csv`, same protocol as
Section 8, 10 random + 10 adversarial orderings):

| method | final % (random) | first-task % | BWT | final % (adversarial) | first-task % |
|---|---|---|---|---|---|
| SAGE | 73.91 ± 1.07 | 66.8 | −12.0 | 74.12 | 83.8 |
| NCM-multi | 78.01 ± 0.66 | 71.4 | −10.0 | 78.52 | 86.3 |
| **KMeans** | **79.33 ± 0.48** | 72.8 | −9.6 | **79.27** | 86.5 |
| KMeans (+buffer bytes as slots) | 80.14 ± 0.48 | 75.1 | −9.0 | 79.78 | 86.5 |
| Replay (200) | 75.53 ± 1.64 | 64.2 | −24.0 | 75.06 | 82.5 |
| LVQ1 on each task | 77.08 ± 1.05 | 54.2 | −19.0 | 76.55 | 70.6 |
| SAGE + random mutations | 75.77 ± 0.70 | 59.5 | −14.5 | 77.03 | 81.3 |
| SAGE + EDDN attract | 74.93 ± 1.18 | 58.1 | −16.7 | 74.42 | 78.2 |
| SAGE + all 7, no protection | 56.73 ± 5.04 | 15.7 | −47.4 | 44.36 | 30.2 |
| SAGE + all 7, old classes frozen | 72.43 ± 2.21 | 51.4 | −20.3 | 70.72 | 72.1 |
| SAGE + Full, buffer constraint | 62.48 ± 3.46 | 33.2 | −39.8 | 60.57 | 62.1 |
| SAGE + Full, buffer + frozen | 72.44 ± 2.87 | 50.3 | −21.7 | 69.78 | 72.4 |

With overlapping classes the incremental result turns negative for every evolved variant. Even the
attract-only rule, which never modifies an old class's slots, lowers first-task accuracy from 67 % to
58 %: the errors it repairs are new-class samples captured by old-class prototypes, and the repair moves
new-class prototypes *into* the old classes' regions, where they then capture old-class test items.
This is interference, not overwriting, and no slot-level protection (freezing) can stop it; only
old-class data in the selection set could, and five samples per class are not enough. LVQ1 run on each
task shows the same failure (first task 54 %). Per-class k-means, which ignores the other classes
entirely, forgets least (BWT −9.6) and wins by 4–6 pp. **Conclusion for the continual setting: an
error-driven rule that sees only the current task's data trades old-class accuracy for new-class
accuracy by construction; "protection" that works needs old-class data, at which point the same
memory spent on k-means prototypes is worth more.**



## 10b. CIFAR-10 and CIFAR-100 (exp06/exp03/exp04/exp08 with `--dataset cifar10[_rc]`, `cifar100[_rc]`)

The CIFAR archives became downloadable late in the study (the official host was allowed on request;
SHA-256 of both tarballs verified against the published values before unpickling). Two frozen feature
types are used, both fitted without labels on the official training images only and reduced to the
same 64 dimensions as everywhere else in this report:

* **pixels**: PCA-64 of the raw 3072-d pixels, the protocol of every other dataset here;
* **rc** (random-conv): a single layer of 256 k-means filters on whitened 6×6 patches with a soft
  threshold and quadrant sum-pooling (Coates, Ng & Lee 2011), 1024-d, then PCA-64. This is the cheapest
  label-free feature that makes CIFAR a non-trivial prototype problem; no pretrained network was
  reachable from the sandbox.

Absolute accuracies are low for every method on both (nearest-prototype classifiers on 64-d frozen
features of natural images), so the numbers are only meaningful as comparisons between prototype
placement methods at equal memory. That is the comparison this study is about.

### CIFAR-10, pixels, 100 slots, 10 fresh seeds (exp06 protocol, Section 9b)

Source: `results/exp06_confirm_cifar10_cap100_*`.

| method | test % | SD | 95% CI | macro-F1 | vs k-means (pp) | wins/losses | val % | wall s |
|---|---|---|---|---|---|---|---|---|
| SAGE (original write) | 27.65 | 0.72 | [27.25, 28.10] | 27.5 | −3.71 | 0/10 | 27.46 | 0 |
| KMeans (per class) | 31.35 | 0.62 | [31.00, 31.72] | 31.2 | 0 | – | 31.37 | 0 |
| GLVQ-20 (from SAGE) | **42.37** | 0.48 | [42.07, 42.63] | 41.4 | **+11.01** | 10/0 | 42.06 | 44 |
| KMeans+GLVQ-20 | **42.41** | 0.42 | [42.16, 42.65] | 41.4 | **+11.06** | 10/0 | 41.68 | 56 |
| SAGE+Evo-random (control) | 36.24 | 0.41 | [35.99, 36.48] | 35.5 | +4.89 | 10/0 | 35.37 | 130 |
| SAGE+Evo (directed) | 35.95 | 0.37 | [35.73, 36.17] | 35.3 | +4.59 | 10/0 | 35.58 | 152 |
| KMeans+Evo (directed) | 36.40 | 0.46 | [36.11, 36.63] | 35.9 | +5.04 | 10/0 | 35.77 | 118 |

Contrasts: SAGE+Evo − GLVQ-20 = **−6.42 (0/10)**; KMeans+Evo − KMeans+GLVQ-20 = −6.02 (0/10);
SAGE+Evo − SAGE+Evo-random = −0.29 (4/6, Wilcoxon p = 0.13); KMeans+Evo − SAGE+Evo = +0.45 (8/2).

This is the clearest negative result in the study. On overlapping natural-image classes the
evolutionary post-processor does improve both initialisations by 4.6–5 pp within its 2000-attempt
budget, but GLVQ's gradient moves the same 100 prototypes 11 pp in a quarter of the wall time, and the
error-direction contributes nothing: the undirected control is as good (nominally 0.3 pp better).
Everything that made the mechanism competitive on MNIST (Section 9b) is absent here, where the
prototypes need to travel far from their quantisation positions and a handful of accepted LVQ-sized
steps per prototype cannot take them there. Whether the gap is a budget effect or a ceiling is the
question of the budget study below.

### CIFAR-10, pixels, offline comparison with the α sweep (exp03, seeds 0–9)

Source: `results/exp03_cifar10_main_*`; test accuracy %, mean ± SD over 10 seeds.

| method | 100 slots | 500 slots | note |
|---|---|---|---|
| SAGE (online write) | 27.98 ± 0.49 | 30.02 ± 0.46 | |
| NCM-multi | 29.90 ± 0.46 | 32.79 ± 0.46 | |
| **KMeans (per class)** | **31.59 ± 0.57** | **34.83 ± 0.26** | reference |
| LVQ1, 3 epochs | **41.66 ± 0.48** | **44.30 ± 0.51** | rate on validation |
| GLVQ, 3 epochs | 41.66 ± 0.40 | 42.81 ± 0.38 | rate on validation |
| SAGE + random mutations | 33.63 ± 0.36 | 33.38 ± 0.77 | val-set selection |
| SAGE + EDDN attract α 0.05 / 0.10 / 0.20 | 29.85 / 30.98 / 31.81 | 31.06 / 31.41 / 32.14 | |
| SAGE + EDDN attract α 0.30 | 32.73 ± 0.32 | 32.59 ± 0.61 | the proposal |
| SAGE + EDDN attract α 0.50 | 32.30 ± 0.49 | 33.12 ± 0.58 | |
| SAGE + EDDN, accept-all | 32.78 ± 0.35 | 32.77 ± 0.52 | no rollback |
| SAGE + all 7 operators | 33.13 ± 0.34 | 33.09 ± 0.65 | |
| SAGE + Full (4 cand., per-class no-regression) | 29.31 ± 0.41 | 31.30 ± 0.42 | acceptance 0.03 / 0.15 |
| KMeans + Full | 32.03 ± 0.60 | 35.32 ± 0.36 | |

Three things differ from MNIST. (i) Small α now *hurts*: α = 0.05–0.10 ends below k-means at both
capacities, because a 5 % step towards one error sample is accepted on the 10k validation set as often
as a useful one (acceptance 0.2–0.4) and the accepted small steps drift the prototypes without
improving them; α = 0.3–0.5 is best, the opposite of the low-α preference on MNIST. (ii) Random
mutations are as good as or better than error-directed ones (33.6 vs 32.7 at 100 slots). (iii) The
validation/test gap of every evolved model is 4–6 pp (e.g. 37.2 val vs 32.7 test for α = 0.3), twice the
MNIST gap: with 30 % accuracy, 10k validation items and 2000 greedy accept/reject decisions, the
selection set is over-fitted badly, and the per-class no-regression constraint of "Full" rejects 97 %
of proposals and leaves the memory near its starting point. LVQ1 and GLVQ with three epochs are 8–10 pp
above everything evolutionary at both capacities.

CIFAR_MORE_PENDING

## 11. Robustness: noise and covariate shift (exp07)

MNIST, 100 slots, 10 seeds (`results/exp07_robustness_runs.csv`, figure `results/figures/fig_robustness.png`).

**A. Symmetric label noise in the training and validation labels** (test labels clean):

| method | 0 % | 10 % | 20 % | drop at 20 % |
|---|---|---|---|---|
| SAGE | 86.69 | 84.67 | 78.92 | −7.8 |
| NCM-multi | 91.62 | 88.93 | 85.13 | −6.5 |
| KMeans | 92.13 | 91.27 | 89.72 | −2.4 |
| LVQ1 | 91.84 | 91.77 | 91.56 | −0.3 |
| GLVQ | 91.84 | 91.89 | 91.64 | −0.2 |
| SAGE + EDDN attract | 90.83 | 89.82 | 88.59 | −2.2 |
| SAGE + Full | 90.24 | 89.19 | 86.76 | −3.5 |

Selection on a (noisy) validation set makes evolution about as noise-tolerant as k-means and much more
than SAGE's online write (a mislabelled sample is accepted as a mutation only if it helps on 10k
validation items, most of which are correctly labelled). LVQ1 and GLVQ are almost unaffected: their
attract/repel steps on mislabelled items cancel in expectation under a decaying rate.

**B. Gaussian noise added to the test features** (noise vector norm ≈ s, features unit-norm; models trained clean):

| method | s = 0 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|
| SAGE | 86.69 | 82.36 | 68.30 | 38.74 |
| NCM-multi | 91.62 | 87.59 | 72.88 | 40.81 |
| KMeans | 92.13 | 88.15 | 73.72 | 41.23 |
| LVQ1 | 91.84 | 88.03 | 73.78 | 41.37 |
| GLVQ | 91.84 | 87.88 | 73.25 | 40.86 |
| SAGE + EDDN attract | 90.83 | 85.14 | 67.88 | 36.87 |
| SAGE + Full | 90.24 | 84.89 | 67.79 | 36.77 |

Evolved memories are *less* robust to input perturbation than any baseline: at s = 0.2 they lose
23 pp against 18 pp for k-means, and fall below the un-evolved SAGE memory. Error-driven mutation moves
prototypes toward the samples that were hardest, i.e. toward class boundaries, so the resulting
decision regions have smaller margins. LVQ/GLVQ move prototypes toward boundaries too but with a decaying
step averaged over every sample, and keep k-means-like robustness. This is a cost of the mechanism that
the accuracy tables do not show.

**C. Covariate shift with online adaptation.** Phase 1: clean MNIST (half the training set). Phase 2: a
stream of the other half with every image rolled 3 px right and 3 px down, same PCA. Each method adapts
with its own bounded state only (evolution variants additionally keep 50 phase-1 validation samples, bytes
counted); accuracy on the clean and on the shifted test set after phase 2:

| method | clean before | shifted before | clean after | shifted after | harmonic mean |
|---|---|---|---|---|---|
| SAGE (keeps writing) | 86.9 | 14.3 | 84.2 | 57.2 | 68.0 |
| **NCM-multi (keeps averaging)** | 91.3 | 14.4 | 89.6 | 78.2 | **83.5** |
| KMeans, frozen | 91.8 | 15.2 | 91.8 | 15.2 | 26.1 |
| KMeans, refit on phase 2 only | 91.8 | 15.2 | 8.2 | 91.9 | 15.0 |
| LVQ1 (continues) | 91.6 | 15.9 | 86.8 | 78.8 | 82.6 |
| SAGE + EDDN attract (write, then evolve) | 90.3 | 14.1 | 84.6 | 70.2 | 76.6 |
| SAGE + Full (all ops, buffer constraint) | 90.5 | 13.8 | 79.7 | 80.2 | 79.8 |
| SAGE + Full without repel/redistribute | 90.5 | 13.8 | 79.7 | 80.8 | 80.1 |

The v25 paper hypothesised that SAGE's constant-step EMA should adapt better to drift than k-means'
running mean. The test says otherwise: online per-class k-means (NCM-multi) adapts to the shifted stream
*and* keeps the clean accuracy best (89.6 / 78.2), because a running mean with thousands of counts
moves each centroid to the mixture of old and new modes, while SAGE's merge threshold routes most shifted
samples to new slots that evict old ones (57 % shifted, 84 % clean). Evolution on top of SAGE's write
raises shifted accuracy to 70–81 % at a cost of 5 pp clean accuracy, ending below NCM-multi and LVQ1 on
both axes. The structural operators add nothing over attract/split/merge here. Batch k-means cannot adapt
without refitting, and refitting on the new stream alone forgets everything, which is the case for an
online rule; but the online rule that wins is the simplest one.


## 12. Limited memory (exp03 `--caps 20,50`)

Same offline protocol, 10 seeds, 20 slots (2 per class) and 50 slots (5 per class). Rows in
`results/exp03_mnist_main_lowcap_runs.csv`; figure `results/figures/fig_mnist_main_lowcap.png`.

| method | 20 slots | 50 slots |
|---|---|---|
| SAGE | 66.84 ± 1.45 | 81.19 ± 0.93 |
| NCM-multi | 84.92 ± 0.51 | 89.46 ± 0.37 |
| KMeans | 85.00 ± 0.17 | 89.86 ± 0.06 |
| LVQ1 | 85.52 ± 0.14 | 89.73 ± 0.10 |
| GLVQ | 86.69 ± 0.06 | **90.40 ± 0.13** |
| SAGE + random mutations | 86.05 ± 0.43 | 88.90 ± 0.43 |
| SAGE + EDDN attract α 0.10 | 86.73 ± 0.65 | 88.86 ± 0.55 |
| SAGE + EDDN attract α 0.20 | **87.12 ± 0.43** | 89.46 ± 0.47 |
| SAGE + EDDN attract α 0.30 | 86.15 ± 0.48 | 89.15 ± 0.40 |
| SAGE + all 7 operators | 85.98 ± 0.83 | 89.61 ± 0.37 |
| SAGE + Full (4 candidates, no-regression) | 75.22 ± 1.35 | 86.64 ± 0.42 |
| KMeans + Full | 86.31 ± 0.40 | 90.34 ± 0.24 |

At two prototypes per class the picture inverts: every evolved SAGE variant except "Full" beats per-class
k-means (EDDN α 0.2: +2.1 pp, 10/10 seeds, p = 0.002), and the best one also beats GLVQ (+0.4 pp,
p = 0.002). The reason is structural: k-means places prototypes to minimise quantisation error, which with
two centroids per class puts them in the interior of each class; a discriminative rule (LVQ, GLVQ, or
error-driven mutation with selection) moves them toward the class boundaries, which is what a
nearest-prototype classifier needs when it has very few of them. The advantage shrinks as capacity grows
(at 50 slots GLVQ is best and EDDN is 0.4 pp below k-means) and reverses from 100 slots on (Section 7).
The "Full" configuration fails at low capacity because its per-class no-regression constraint with
δ = 0 rejects almost everything (acceptance 0.01): when each class has two prototypes, nearly every
useful move costs some other class at least one validation item.

This is the one regime in which the proposed mechanism does something per-class k-means cannot, and it
is shared with the 30-year-old discriminative prototype rules. A practical reading for SAGE: when the
slot budget is tiny, an LVQ/GLVQ pass or error-driven mutation after the online write is worth 2 pp;
when it is generous, batch k-means or GLVQ is the right tool.


## 13. Cost: memory, compute, latency

Measured in exp03 (offline MNIST, 10 seeds, 4 cores shared with other runs, so wall times are upper
bounds; the dot-product count is hardware-independent). `dots` = number of 64-d inner products spent on
training/selection; LVQ figures include the three-value rate grid searched on validation.

| method | 100 slots: wall s | dots (M) | 500 slots: wall s | dots (M) | memory (bytes, any capacity) | inference latency |
|---|---|---|---|---|---|---|
| SAGE (online) | 0.6 | 0.5 | 0.5 | 2.5 | 26 400 / 132 000 | 0.8 µs / 2.8 µs per sample |
| NCM-multi | 0.9 | 0.5 | 1.0 | 2.5 | same | same |
| KMeans (batch) | 0.6 | ≈ 0 (sklearn) | 0.9 | ≈ 0 | same | same |
| LVQ1, 3 epochs × 3 rates | 4.4 | 45 | 4.5 | 225 | same | same |
| GLVQ, 3 epochs × 3 rates | 10.3 | 45 | 8.5 | 225 | same | same |
| SAGE + EDDN attract, 2000 attempts | 11 | 40 | 45 | 111 | same | same |
| SAGE + all 7 operators | 11 | 46 | 49 | 117 | same | same |
| SAGE + Full (4 candidates) | 44 | 122 | 190 | 196 | same | same |

Memory is identical for every prototype method at equal capacity (capacity × (64 floats × 4 bytes + label +
count)); the evolved memories are the same object as SAGE's, so **inference latency and footprint are
unchanged by evolution**. The Replay baseline of the incremental protocol stores 200 raw 64-d samples
(91 KB, 3.5× a 100-slot memory); the evolution variants with buffer protection add 50 samples (13 KB,
+49 %).

Compute is where evolution is expensive: one attempt costs one 64-d dot product per selection item per
mutated slot (10k for attract) plus an argmax over selection items × slots that the dot count does not
include, so the 2000-attempt budget is 20–50 s of single-core time at 500 slots against 1 s for the
online write and 4 s for LVQ with a rate search. The "Full" configuration (four candidates) is 4× that.
Per accepted mutation (acceptance 0.1–0.3) the cost is 3–10× higher again. Selection on the full training
set (Section 9) multiplies the per-attempt cost by 5.


## 14. Discussion: what EDDN is, what it is not, and what survives

**What EDDN is.** Stripped of the biological vocabulary, the mechanism tested here is a (1+λ) evolution
strategy over a fixed-size prototype set whose mutation proposals are LVQ steps (attract = LVQ1's
correct-winner step, attract+repel = LVQ2.1's pair step) and prototype-generation edits (re-seed,
split, merge, re-allocate), targeted at the prototypes responsible for individual training errors, and
accepted by a 0/1 accuracy fitness on a selection set. Each of those parts has a published precedent
(Section 2). The experiments show that what the parts *do* is also mostly known: the accept/reject loop
on LVQ-like moves recovers what LVQ does, at higher cost, and is beaten by GLVQ unless several competing
candidates are evaluated per generation on a large selection set.

**What does not work, and why.**
* The proposal as specified (single attract mutation, α = 0.3, validation-set selection) improves SAGE
  by 4 pp on MNIST but does not reach per-class k-means at 100–500 slots, and is beaten by 3 epochs of
  LVQ1/GLVQ that cost a tenth of the compute (Sections 7, 10).
* Greedy acceptance on a 10k validation set over-fits it by 2–4 pp; the validation accuracy that the
  method reports during its own operation is not a trustworthy estimate of its test accuracy
  (Section 9, budget curves). Selection on the training data is better *and* leaves the validation set
  free to do its proper job.
* Rollback does nothing offline; the value of selection is in choosing among candidates.
* In the class-incremental protocol every variant that can move or reassign old-class slots is a
  forgetting engine, because the only data available define "useful" and "error" relative to the current
  task. Freezing old classes stops the overwriting but not the interference caused by moving new-class
  prototypes into old-class regions, which on Fashion-MNIST costs the first task 9 pp even for the
  attract-only rule (Sections 8, 10). The 5-sample-per-class buffer cannot see the damage, and the same
  bytes given to k-means as slots are worth more. Per-class k-means, which never looks at other classes,
  forgets least and wins.
* Evolved prototypes sit closer to class boundaries and are measurably less robust to input noise than
  k-means or LVQ prototypes (Section 11B).
* The drift hypothesis of the v25 paper does not hold: online per-class k-means adapts to a covariate
  shift better than SAGE's EMA write, with or without evolution on top (Section 11C).

**What does work.**
* With two prototypes per class, discriminative placement beats quantisation: every error-driven
  variant beats k-means by 1–2 pp, and the best (attract, α 0.2) also beats GLVQ (Section 12).
* The combined configuration found by ablation, all seven operators with four competing candidates
  selected on the training set, beats per-class k-means by +0.9 pp from the SAGE memory and by +1.55 pp
  from the k-means memory at 100 slots, beats 20-epoch GLVQ, and its undirected control lands exactly on
  k-means, so the +0.9 pp is attributable to error-directed proposals (Section 9; confirmed on 30 fresh
  seeds in Section 9b, 30/0 against k-means, GLVQ and the control). On Fashion-MNIST the same recipe beats
  k-means by 2.4 pp and GLVQ by 0.5 pp (10/0); at 20 slots it beats GLVQ by 1.9 pp but the control is as
  good; at 500 slots it falls 0.3 pp short of k-means from the SAGE memory and wins by 0.35 pp only from
  the k-means memory (Section 9b). The benefit shrinks monotonically with prototypes per class. It costs 30–60× the compute of the online write and 3–5× that of GLVQ, changes
  nothing at inference time, and keeps the memory bounded.
* Selection on a validation set is a cheap defence against label noise (Section 11A).

**Does the "directed evolution" framing add anything?** As a description of the loop it is accurate in
the sense of a single-lineage mutate-evaluate-select procedure, but the literature already names that
procedure ((1+λ)-ES, Skalak's hill climbing), and the biological analogy predicts nothing the
experiments needed. The one design choice the framing motivated, several *competing* mutations per
error, is the choice that turned out to matter most, and it is ordinary λ > 1 selection.

**A defensible contribution statement.** Not a new learning paradigm and not a new algorithm. The
defensible claims are: (i) a controlled study showing that, for a bounded cosine prototype memory on
frozen features, error-attributed (1+λ) prototype evolution with training-set selection beats per-class
k-means and GLVQ by about one point at 10 prototypes per class on MNIST (0.5 point over GLVQ on
Fashion-MNIST) and by two points at 2 per class, on every fresh seed, but not at 50 per class within the
same budget (there only the k-means-initialised version wins, by 0.25–0.35 pp); at 10 per class the gain is
attributable to error attribution, because an undirected control at equal compute gives nothing on MNIST
and 0.75 pp less on Fashion-MNIST, while at 2 per class the undirected control is as good, so there the
gain comes from λ > 1 selection over LVQ-type moves rather than from the direction; (ii) a negative
result with a mechanism: validation-gated acceptance over-fits the validation set, and in
class-incremental learning any error-driven prototype rule that sees only the current task trades old
classes for new ones, slot-level protection notwithstanding; (iii) a correction to SAGE's own
positioning: the constant-step EMA does not adapt to drift better than a running mean. Reviewers will
ask for GMLVQ / LVQ2.1 with the same selection set, for an IPADE-style baseline, and for frozen
pretrained features rather than PCA-64; those are listed under limitations.


## 15. Limitations and what was not done

* **Features and datasets.** All image results use PCA-64 features fitted on the training split, as in
  the repository, which caps every method (k-means at 92 % on MNIST, 79 % on Fashion-MNIST, 31 % on
  CIFAR-10 pixels, 42 % on CIFAR-10 random-conv features). CIFAR-10/100 were run only after the host
  became reachable, with fewer protocols than MNIST (Section 10b) and without pretrained features, which
  no reachable host served; frozen pretrained features would be the right setting for natural images
  and would likely change the absolute level of every method but not, on the evidence of Section 10b,
  the ordering between GLVQ and the evolutionary post-processor.
* **Exploration touched test accuracy on one seed.** During development, probe runs on seed 0 printed
  test accuracy alongside selection accuracy (see `logs/` and the session record). The combined
  configuration was fixed before the 10-seed ablation and is confirmed on 30 fresh seeds (100–129) that
  were never used in development (Section 9b), with validation/selection numbers agreeing with test
  within 0.2 pp, so the reported effect is not a product of that leak, but the development process was
  not blind.
* **Missing baselines.** LVQ2.1, GMLVQ, IPADE-style prototype addition, and evolutionary prototype
  selection (Skalak's RMHC with the same budget) were not run; GLVQ and LVQ1 stand in. The strong
  gradient-free continual learners the v25 paper lists as missing (RanPAC, SimpleCIL, FeCAM, analytic
  learning) were not run either; they are feature-space methods whose comparison would need the
  pretrained features above.
* **Budgets.** The 2000-attempt budget and the 3-/20-epoch LVQ budgets were chosen for tractability,
  not matched in dot products; the compute table (Section 13) lets a reader re-weigh the comparison.
  Wall times were measured on four shared cores and are upper bounds.
* **Hyperparameters of the baselines.** SAGE's θ = 0.6, η = 0.3 were kept at the repository values and not
  tuned, as in the v25 paper. k-means used a single initialisation (`n_init=1`) with a fixed seed.
* **Protection buffer size.** Only 5 samples per class were tested in the incremental protocol; a larger
  buffer would catch more damage but costs memory that, by the k-means(+buffer) row, is better spent on
  prototypes. A sweep was not run.
* **Statistics.** Seeds vary split, write order and initialisation jointly; the tests are paired across
  seeds and per-item McNemar tests are pooled across seeds, which treats seeds as independent replicates
  of the same protocol. No correction for the number of comparisons was applied; with p-values of
  0.002 (the minimum for 10 paired seeds) on the main contrasts this does not change any conclusion,
  but the ±0.1–0.2 pp contrasts in the ablation table should be read as suggestive.
* **The pilot reconstruction** is a best-effort reading of the reported configuration; acceptance rule,
  split ratios and the random control's exact form were not specified by the pilot.


## References

See `docs/literature/part1_prototype_methods.md` §8 and `docs/literature/part2_neuroevolution_cl.md` §5
for the full reference lists with URLs.
