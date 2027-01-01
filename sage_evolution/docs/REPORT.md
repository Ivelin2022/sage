# SAGE-Evolution: Error-Driven Directed Evolution of a Bounded, Gradient-Free Prototype Memory

*Experimental report. Version 1, 2027-01-01. All numbers trace to files in `results/` and `logs/`;
the code that produced them is in `sage_evolution/` and `experiments/`. The original SAGE
repository (commit `0ac93fb6`) was not modified.*

## 0. Summary of findings

RESULTS_SUMMARY_PENDING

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

PILOT_TABLE_PENDING

## 7. MNIST, offline protocol (exp03)

MNIST_MAIN_PENDING

## 8. Class-incremental MNIST (exp04)

INCREMENTAL_PENDING

## 9. Ablations and mechanism development (exp05)

ABLATION_PENDING

## 10. Fashion-MNIST (exp03/exp04 with `--dataset fashion`)

FASHION_PENDING

## 11. Robustness: noise and covariate shift (exp07)

ROBUSTNESS_PENDING

## 12. Limited memory (exp03 `--caps 20,50`)

LOWCAP_PENDING

## 13. Cost: memory, compute, latency

COST_PENDING

## 14. Discussion: what EDDN is, what it is not, and what survives

DISCUSSION_PENDING

## 15. Limitations and what was not done

LIMITATIONS_PENDING

## References

See `docs/literature/part1_prototype_methods.md` §8 and `docs/literature/part2_neuroevolution_cl.md` §5
for the full reference lists with URLs.
