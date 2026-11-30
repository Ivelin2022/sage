# SAGE-Sphere - Findings Log

Running log, appended at the end of every stage. Negative results are recorded
honestly - a closed-negative (cf. Test 9E) is a valid outcome.

## Stage 0 environment (pre-run)

- Ollama up with `nomic-embed-text:latest` pulled (confirmed).
- Seed cache: `../analogy_cache/nomic_cache.json` = 358 real analogy-benchmark
  words (capitals, countries, family relations), 768-D nomic vectors.
- GloVe 6B 50d present (`../data/glove.6B.50d.txt`) - used to extend vocab to
  ~3000 frequency-ordered words.
- Reference script `../SAGE_SPHERE_*` / `anisotropy_diagnostic.py` reviewed:
  math correct; adapted into `experiments/stage0_anisotropy.py` (cache reuse,
  histogram plot, results/ + findings output, utf-8, Agg dark theme).
- NOTE for Stage 6: brief says "reuse existing Qiskit/AerSimulator oracle
  circuit" but no Qiskit circuit exists in the cube codebase - only the
  SAGEDivided geometry (x=0 partition). Stage 6 oracle is build-from-scratch.

## Stage 0 - Anisotropy diagnostic

- model: nomic-embed-text | words: 358 | dims: 768 | pairs: 9969
- mean cosine: 0.4237 | mean |cos|: 0.4237 | std: 0.0702
- mean-vector norm: 0.6528 | top-1 PC: 5.9% | top-5 PC: 16.3%
- **VERDICT: HIGH** (mean|cos| = 0.4237)
- Severe anisotropy - composition failure (8A/9C) confirmed to live in the EMBEDDINGS. Stage 2 REQUIRED; sphere fixes the metric, NOT composition; graph traversal is the fix.

## Stage 0 - Anisotropy diagnostic

- model: nomic-embed-text | words: 3000 | dims: 768 | pairs: 9995
- mean cosine: 0.4337 | mean |cos|: 0.4337 | std: 0.0547
- mean-vector norm: 0.6585 | top-1 PC: 2.3% | top-5 PC: 7.8%
- **VERDICT: HIGH** (mean|cos| = 0.4337)
- Severe anisotropy - composition failure (8A/9C) confirmed to live in the EMBEDDINGS. Stage 2 REQUIRED; sphere fixes the metric, NOT composition; graph traversal is the fix.

## Stage 1 - Fibonacci-sphere substrate

- 3000 words placed on 4096-point S^2 lattice (cube reference 16^3).
- **GATE (storage integrity): top-1 self-retrieval = 100.00% -> PASS.** Exact 768-D cosine is position-independent, so no-regression vs the cube holds BY CONSTRUCTION (retrieval never uses grid coordinates); the falsifiable check is that placement preserved the payloads.
- Position semantics (Spearman vs 768-D cosine): continuous PCA-3D direction r=+0.269 (clean, PRIMARY); snapped sphere r=+0.269 and snapped cube r=+0.230 are confounded references (different metric + lattice resolution), NOT a controlled 'sphere beats cube' claim. The continuous number is how much 768-D angular structure survives the 768->3 projection.
- Collisions: 1921/4096 points used, 729 collided, max bucket 9, 60.3% of items collided.
- Positional recall@10 vs exact neighbours (self excluded): 10.2% - coarse 3-D routing is lossy; retrieval uses the full 768-D payload, NOT the 3-D position.
- DESIGN NOTE: grid is 3-D (visualizable), payload is 768-D (exact retrieval). place() snaps a gradient-free PCA 768->3 projection onto the nearest lattice point. FLAG for Stage 3: build the kNN graph in FULL 768-D cosine, using 3-D positions only for viz/partition, since top-3 PCA captures only ~8% of variance.

## Stage 2 - Isotropy preprocessing (All-but-the-Top)

- Swept D in [0, 1, 2, 3, 5, 7, 10] on 3000 words (D=0 = untreated baseline).
- Raw mean|cos| = 0.4331. **Best D = 1 -> mean|cos| = 0.0480 (88.9% drop), neighbour Jaccard vs raw = 0.722, continuous-3D Spearman = +0.321.**
- **GATE: PASS** (require >=10% mean|cos| drop AND Jaccard >= 0.50).
- Re-run Stage 0 diagnostic on processed embeddings: mean|cos| 0.4331 -> 0.0480. Anisotropy reduced as expected.
- Downstream: continuous-3D correlation moved +0.269 -> +0.321 vs the Stage 1 raw baseline (+0.269); isotropy helps the 3-D projection.
- Saved processed embeddings to data/embeddings_isotropic.npz (D=1); downstream stages use these.
- NOTE: neighbour-Jaccard-vs-raw is a SCRAMBLE check (isotropy is meant to shift some neighbourhoods), NOT a quality score. Whether isotropy HELPS composition is decided at Stage 4 (analogy on raw vs isotropic); both embedding sets are kept (raw cache + isotropic).

## Stage 3 - kNN-relation graph

- Built in FULL 768-D cosine (per Stage 1 flag) on ISOTROPIC embeddings; raw compared. 3000 words, k in [10, 20, 50].
- **GATE: PASS** (>=70% within <=2 hops) - chosen isotropic k=10: 1-hop = 96.5%, <=2-hop = 98.5%, <=3-hop = 99.6%.
- Connectivity: giant component 100.0% of nodes, 1 components, mean degree 12.9.
- Edge labelling (Hebbian co-occurrence): 250/259 benchmark triples are DIRECT edges (96.5%), 226 labelled edges.
- Per-relation 1-hop coverage (chosen config):
    - capital-common-countries       23 pairs | 1hop 100% <=2hop 100%
    - capital-world                 116 pairs | 1hop 93% <=2hop 97%
    - family                         23 pairs | 1hop 96% <=2hop 100%
    - gram3-comparative              10 pairs | 1hop 100% <=2hop 100%
    - gram5-present-participle       15 pairs | 1hop 100% <=2hop 100%
    - gram6-nationality-adjective    22 pairs | 1hop 100% <=2hop 100%
    - gram7-past-tense               40 pairs | 1hop 100% <=2hop 100%
    - gram8-plural                   10 pairs | 1hop 100% <=2hop 100%
- Saved chosen kNN to data/stage3_knn.npz for Stage 4. NOTE: <=3-hop coverage is inflated by small-world connectivity; 1-hop (partner is a nearest neighbour) is the signal that matters for typed traversal.

## Stage 4 - Dijkstra traversal (GO/NO-GO)

- Leakage-safe: dir_R from TRAIN pairs only; analogy questions from TEST pairs (4 distinct words); multi-hop countries split train/test. K_CAND=50.
- **VERDICT (isotropic): NO-GO.** Gated on CLEAN same-pool comparisons.
- Analogy Hits@1 micro (isotropic): A arith-glob=85.1%, Aknn arith-kNN=85.5%, A' proto-glob=74.0%, B proto-kNN=85.2%. Macro B=90.9%. answer-in-kNN(c)=100.0%.
  - **CLEAN gate (B vs Aknn, same pool): -0.3** (relation mechanism, not pool size). Context brief (B vs A): +0.1.
- Analogy Hits@1 micro (raw): A=86.0%, Aknn=86.1%, A'=74.4%, B=85.1%.
- Multi-hop (isotropic): A arith=61.8%, Bg reground-global=38.2%, B reground-kNN=70.6%; hop-1 country=73.5%, cont-in-kNN=73.5%.
  - **CLEAN gate (Bg vs A, isolates re-grounding): -23.5.**
- Multi-hop (raw): A=58.8%, Bg=35.3%, B=64.7%.
- GATE: GO = re-grounding beats arith on multi-hop by >=5 AND B>=Aknn on analogy; NO-GO = loses by 5; else TIE. Stop and analyse honestly; Stage 1 substrate still stands.

## Stage 4b - Hybrid follow-up (multi-hop)

- Same leakage-safe split as Stage 4. Methods isolate restriction vs greedy commitment. K_CAND=50, beam=5.
- Multi-hop (isotropic): A arith-global=61.8%, A_r2 arith-2hop=61.8%, B greedy-kNN=70.6%, Beam beam-kNN=64.7%.
- Multi-hop (raw): A=58.8%, A_r2=58.8%, B=64.7%, Beam=70.6%.
- A_r2 - A = +0.0 (restriction on PLAIN arithmetic); Beam - B = -5.9 (soft vs greedy).
- **HYBRID MIXED: B (greedy traversal) is best (+8.8 vs A); restricted arithmetic alone does NOT help (A_r2 +0.0) - gain entangled with re-grounding**

## Stage 4c - Powered multi-hop (valid significance)

- 116 chains; ONE prototype on 35 train countries, held-out test on the rest (valid independence, unlike k-fold). 10000 bootstrap resamples.
- **VERDICT (isotropic, held-out n=81): TIE / NOT SIGNIFICANT (cannot reject A == B).**
- Isotropic held-out: A(arith)=55.6%, B(traversal)=55.6%, B-A=+0.0 pp; McNemar p=1.0000 (discordant A>B=18, B>A=18); bootstrap 95% CI [-13.6, +14.8] pp. Descriptive 5-fold CV: A=62.9%, B=52.6%.
- Raw held-out: A=66.7%, B=51.9%, B-A=-14.8 pp; McNemar p=0.0357; CI [-27.2, -2.5].
- McNemar tests discordant pairs; the bootstrap CI is on the marginal accuracy difference - distinct estimands, GO requires BOTH. Single-hop analogy remains a solid null (Stage 4: B~=Aknn~=85%).

## Binding memory - multi-hop (new direction after traversal NO-GO)

- FHRR bind/unbind + geometric cleanup (= sphere nearest-neighbour). Synthetic KB, N=500 entities, ideal random vectors. Swept D in [512, 1024, 2048], R in [1, 2, 4, 8, 16, 32].
- **PROMISING: cleanup-chained binding holds 2-hop up to R=32 facts/entity at D=2048 (2-hop=100.0% vs traversal 62%).**
- Mechanism: cleanup re-grounds each hop on a clean entity, so noise does NOT compound - the property greedy traversal lacked. 2-hop ~ (1-hop)^2.
- NOTE: this is the IDEAL case (near-orthogonal random vectors). Follow-up: repeat on the real isotropic embeddings (correlated -> lower capacity), and if capacity-limited, add a resonator-network cleanup.

## Binding memory on REAL embeddings (HRR, stress-tested)

- HRR circular-convolution binding, frequency-unitary roles, + cleanup. N=500, D=768, R up to 256. Three conditions: ideal (Gaussian), shuffled (column-permuted real = correlation removed, marginals matched), real.
- **Capacity (largest R with 2-hop >= 70%): real=32, shuffled=32, ideal=32 -> binding WORKS up to R=32 facts/entity on real embeddings.**
- Correlation cost (real vs SHUFFLED at R=32, matched marginals) = 2.4 pp.
- Honest framing: unitary roles whiten the unbinding noise, so correlation costs the CLEANUP step (disambiguating among correlated neighbours), NOT binding capacity; the real-vs-shuffled control isolates exactly that. R=1 recovery is algebraically exact (uninformative).

## Agent memory benchmark (bounded self-managing memory vs vector DB)

- Stream of 4000 fact-updates over 500 keys (avg 8.0 updates/key); query current value, fuzzy keys, D=768. Budget sweep [128, 256, 500, 1000].
- At budget B=500 (=#keys): SAGE-flat=100.0%, DB-dedup=100.0%, DB-fifo=63.2%, SAGE-grid=7.8%; DB-unbounded=100.0% at 4000 entries (vs SAGE's 500).
- **SAGE-flat vs DB-fifo (consolidation vs naive evict) = +36.8 pp; SAGE-flat vs DB-dedup (smart bounded store, exact last value) = +0.0 pp (near-TIE; dedup may slightly lead - SAGE has no edge over a good store); SAGE-flat vs SAGE-grid (3-D geometry) = +92.2 pp.**
- [ADDED 2026-11-30] Cells with budget below #keys: B=128 SAGE-flat 25.6 / DB-dedup 26.0 / DB-fifo 22.8; B=256 51.2 / 51.4 / 40.8. SAGE-flat accuracy equals B/500 exactly: it keeps one slot per key and consolidates nothing beyond that. The B=500 headline cannot separate methods (any dedup store scores 100% there).
- HONEST CONCLUSION: SAGE-flat beats NAIVE vector-DB usage (unbounded bloat / FIFO wasting budget on duplicate writes) but TIES a well-designed bounded dedup store (DB-dedup) - because SAGE-flat IS one. The 3-D geometry contributes NOTHING (SAGE-grid collapses via collisions). Defensible claim: the right DESIGN is bounded + self-consolidating + decaying; SAGE is a valid instance, the geometry is not load-bearing.

## STRATEGIC SYNTHESIS (2026-06-18) - what the whole arc established

- **Geometry (3-D/sphere) = decoration.** Positional routing recovers 10% of exact-cosine; 3-D holds ~8% variance; SAGE-grid memory 7.8% vs flat 100%. Confirmed vs baseline.
- **Reasoning = dead.** Traversal ties arithmetic (Stage 4c NO-GO, p=1.0); binding ties a dict.
- **Memory = a good DESIGN, not magic.** SAGE-flat == bounded dedup store (tie); beats naive vector-DB usage (+37pp vs FIFO, 8x less footprint than unbounded).
- **One untested real edge:** gradient-free no-forgetting - beats NEURAL nets (SGD/EWC) structurally, ties simple non-parametric (NCM/Hopfield). NEXT EXPERIMENT: the never-run forgetting + adversarial-ordering benchmark (the cube guide's "geometry proof" + "forgetting benchmark", finally run).
- **Process:** /code-review caught every overclaim (tautological gate, confounded comparisons, k-fold dependence, no-baseline demos) before it was believed. Keep doing that.

## Forgetting + order-robustness benchmark (continual learning) [canonical]

- sklearn digits, class-incremental (5 tasks x 2 classes), SGD 8 epochs/task (honest forgetting; an earlier strawman SGD that single-passed and collapsed to ~chance was caught by /code-review and fixed), 7 orderings incl. adversarial. Frozen features (D=64).
- Final acc (mean+/-std) / first-task acc (forgetting): SGD-MLP 19.8/0.0, Replay 87.4/81.8, NCM 87.0/84.5, SAGE-flat 85.3/84.1, SAGE-grid 35.5/6.2.
- SAGE-flat vs SGD-MLP (neural net): final +65.6 pp, first-task +84.1 pp, order-std 1.3 vs 0.2 [CORRECTED 2026-11-30: SGD's lower spread comes from collapsing to ~20% on every ordering, so this is NOT evidence that SAGE is more robust. Worst (adversarial) ordering: SAGE-flat 83.7 vs SGD-MLP 19.4]. vs NCM (simple no-forget): -1.7 pp (~TIE). vs SAGE-grid (3-D geometry): +49.8 pp.
- HONEST: SAGE joins the no-forget, gradient-free, order-robust cluster (with NCM) and beats the NEURAL methods that forget - its one real structural edge, benchmarked. Ties NCM (no edge over the simplest no-forget method); geometry hurts (SAGE-grid). NOTE: SGD forgets as a CLIFF (all-but-last-task -> 0%), not a graded gradient.

## Forgetting + order-robustness benchmark (continual learning) [mnist] -- AUTHORITATIVE (consolidated; supersedes the 4 stale [mnist] appends)

- real MNIST via fetch_openml, PCA-64 frozen features (fit on TRAIN only = leakage-safe), 20000 train / 4000 test, class-incremental (5 tasks x 2 classes), 7 orderings incl. adversarial. SGD 8 epochs/task; NCM/NCM-multi/SAGE single pass. CODE-REVIEWED (the verdict AND the baselines).
- Final acc (mean+/-std) / first-task acc: SGD-MLP 19.7/0.0, Replay 82.9/77.3, NCM 79.7/79.2, NCM-multi 90.8/91.3, SAGE-flat 55.4/98.2, SAGE-pc 86.2/87.1, SAGE-grid 18.1/0.0. order-std (robustness): NCM 0.0, NCM-multi 0.3, SAGE-pc 0.4, Replay 1.7, SAGE-flat 6.0.
- THE ARC (three runs, each /code-reviewed):
  1. SAGE-flat collapsed to 55.4% (loses NCM -24.3pp). /code-review: BUG not ceiling -- global argmin(cnt) eviction with NO decay (the lib core/agent_memory.py:66 decays strength) -> early-task slots un-evictable -> later classes STARVED. SLOT CENSUS proved it: first task (classes 5,9) took 91/100 slots; classes 2,3,4 got ZERO slots / 0% recall.
  2. SAGE-pc (per-class slot pools = 10 slots/class, evict only within class) FIXED allocation -> 86.2% (+30.9 vs flat); census shows every class exactly 10 slots, balanced recall. So the flat collapse WAS cross-class slot starvation -- CONFIRMED.
  3. SAGE-pc beats single-mean NCM (+6.5) but at 10x its storage. The storage-MATCHED strong baseline NCM-multi (online per-class k-means, same 10 protos/class) = 90.8%, BEATING SAGE-pc.
- DECISIVE (storage-matched, significance-tested): NCM-multi BEATS SAGE-pc by 4.6pp, on 7/7 orderings (sign-test p=0.016), per-item McNemar p=3.98e-13 (discordant b=131 pc>nm, c=277 nm>pc). NCM-multi vs single-NCM = +11.1pp -> the gain over single-NCM is MULTI-PROTOTYPE-ness, NOT SAGE's mechanism. SAGE-pc also forgets MORE than NCM-multi (first-task 87.1 vs 91.3).
- HONEST VERDICT (SETTLED, code-reviewed): **the digits-scale "SAGE ties NCM" win does NOT survive at MNIST scale.** Consistent with the whole project -- SAGE = a good DESIGN, not magic: a well-built standard method (online per-class k-means / NCM-multi) BEATS it at equal storage, and SAGE's cosine-merge + EMA + count-eviction adds complexity that slightly HURTS vs plain k-means. WHAT SURVIVES (structural, NOT SAGE-specific): gradient-free, bounded, MULTI-prototype continual memory beats neural nets on catastrophic forgetting (SAGE-pc & NCM-multi crush SGD +66-71, beat Replay +3-8) and is order-robust -- but the BEST instance of that niche is plain per-class k-means, simpler AND better than SAGE. SAGE-flat (single global pool) and single-mean NCM both lose to the multi-proto methods because MNIST classes are multi-modal.
- Caveat: SAGE-pc's merge=0.6/lr=0.3 are untuned for MNIST; a sweep could narrow the 4.6pp gap, but 7/7 + McNemar p=4e-13 make a reversal-to-WIN unlikely. SAGE-grid (3-D geometry) collapses to 18.1% as in every prior benchmark -- geometry remains decoration.

## Kill-shot A - noisy multi-hop VSA bind-chain vs kNN-table cleanup chain

- Real nomic atoms (N=32, D=768), INDEPENDENT random unitary roles (fix: embedding-derived roles broke VSA to chance), random successor map, noisy vector cue each hop (sigma [0.0, 0.25, 0.5, 0.75, 1.0]), H in [1, 2, 4]. VSA sigma=0 1-hop recovery=96.9% (sanity). cleanup=kNN identical for both; VSA adds bind-superpose (one 6144-B bundle) vs explicit dict (128 B).
- **VERDICT: FALSIFIED.** Best VSA-minus-(kNN-table) margin = +0.4 pp across all (H,sigma). Explicit-table + kNN-cleanup matches/beats the VSA chain everywhere at smaller footprint; bind-superpose only adds crosstalk, cleanup=kNN is shared. The load-bearing-geometry claim dies. (Whitened column shows anisotropy is addressed by classical whitening, not VSA.)

## Kill-shot C - SAGE Hebbian Relation Bank vs MATCHED online spherical k-means (offset clustering)

- Label-free relation DISCOVERY: cluster (b-a) offsets of 259 word pairs into 8 gold relation types (nomic, D=768). ARI vs gold, 15-seed dist. Decisive baseline = online spherical k-means (the algorithm HebbBank IS); sklearn KMeans/MiniBatch/Ward for context.
- ARI mean+/-std: SAGE-bank 0.512+/-0.068, online-sph-kmeans 0.544+/-0.043, kmeans-euclid 0.460+/-0.064, minibatch 0.446+/-0.059, agglom 0.576.
- DECISIVE: SAGE-bank vs matched online-spherical, paired diff -0.032, 95% CI [-0.107, +0.061]. SAGE-bank vs best standard -0.064. Syn vs sem ARI 1.000 vs 0.274.
- **VERDICT: FALSIFIED.** SAGE-bank TIES the matched online-spherical k-means (it IS that algorithm); its edge over batch/euclidean k-means is just the online+spherical recipe, both standard. No SAGE mechanism -> NO-GO. ARI-syn >> ARI-sem matches DiffVec 2016 (offsets cluster morphology, not lexical semantics).

## Kill-shot B - fixed-footprint VSA superposition vs hash-vote (equal bytes)

- Task: store K key->value-id facts (V=256), retrieve by key, at a FIXED byte budget. VSA tested at BOTH 8 B/dim (complex bundle) and 4 B/dim (phase-only, charitable) vs HashVote (best d in [1, 2, 4, 8] hashed rows, majority vote) - the strong classical fixed-footprint KV (stores no keys). Paired RNG, 20 trials, mean+/-std; SURVIVES needs >2pp AND >2 s.e.
- Budgets [2048, 8192] B; K swept [5, 10, 20, 40, 80, 160, 320].
- **VERDICT: FALSIFIED.** No cell reached significance [CORRECTED 2026-11-30: the printed '-990.0 pp' was the code's -9.9 placeholder x100, shown when no cell is significant]; best raw margin = +0.7 pp. HashVote (fixed bytes, no key store, best-of-d) matches/beats BOTH VSA encodings everywhere; the 'a dict can't hold K facts in fixed bytes' claim dies to a hash table. Superposition is dominated, consistent with Kleyko/Frady/Sommer 2022.

## SAGE investigation - CLOSING SUMMARY (all arms falsified, 2026-06-18)

Three "ranked fix" kill-shots, each at EQUAL resource vs its strongest classical baseline, all /code-reviewed. The review caught verdict-MANUFACTURING bugs in ALL THREE before any verdict was trusted: a fake FALSIFIED in A (embedding-correlated roles broke VSA to chance), a fake SURVIVES in C (weak batch-Euclidean baseline + single-run cherry-pick), and a multiple-comparisons/byte-handicap risk in B - all fixed, then re-run.

- **Kill-shot A (noisy multi-hop bind-chain): FALSIFIED.** With a FAIR VSA (independent random unitary roles, 96.9% recovery at sigma=0), the explicit-table + kNN-cleanup chain matches/beats it at EVERY (H,sigma); best VSA margin +0.4pp, at 48x smaller footprint. cleanup=kNN is shared; bind-superpose only ADDS crosstalk. Where geometry helps cleanup, classical WHITENING fixes it (raw 38.7% -> whitened 82.4% at H=4/sigma=0.25), not VSA.
- **Kill-shot B (fixed-footprint superposition): FALSIFIED.** HashVote (best-of-d, fixed bytes, stores no keys) crushes BOTH VSA encodings (charitable 4 B/dim phase-only AND honest 8 B/dim complex) past K~40; at K=320/B=2048 VSA 6.9-12.9% vs HashVote 87.6%. Best raw margin +0.7pp, not significant. The sqrt(K) crosstalk collapse = Kleyko/Frady/Sommer 2022.
- **Kill-shot C (Relation Bank): FALSIFIED.** SAGE-bank (ARI 0.512+/-0.068, 15 seeds) TIES the MATCHED online-spherical k-means (0.544+/-0.043; paired CI [-0.107,+0.061] straddles 0), and sits below agglomerative (0.576). SAGE-bank IS online spherical k-means; its edge over sklearn batch/Euclidean k-means is just the online+spherical recipe, both standard. Syntactic ARI 1.000 vs semantic 0.274 = textbook DiffVec-2016 (offsets cluster morphology, not lexical semantics).

**VERDICT FOR THE WHOLE SAGE PROGRAM:** every arm - 3-D geometry, reasoning/traversal, memory (dedup + continual forgetting), and now VSA binding / superposition / relation-discovery - TIES or LOSES to a well-built standard baseline once that baseline is actually constructed (dict, k-means/NCM-multi, hash-vote, kNN-table, online spherical k-means). SAGE = good engineering of standard ideas; it has NO benchmarked structural edge a classical method lacks. The genuine deliverable is the PROCESS: a disciplined, adversarial, baseline-anchored falsification of a gradient-free Hebbian/VSA memory, in which multi-agent /code-review caught EVERY overclaim - in BOTH directions (fake wins AND fake losses) - before it was believed. NEXT: write up the falsification arc; do not build further SAGE arms without a NEW structural hypothesis that NAMES what a classical method structurally cannot do (none of geometry/reasoning/memory/binding qualified).

## LLM-memory frame - structural niche hunt (5-agent research, 2026-06-18)

User reframe: "the memory is for AI / LLM models." Ran a 5-agent web-research brainstorm (LLM long-term memory landscape; gradient-free test-time niches; Hopfield/attention equivalence; neuromorphic cost model; adversarial triage). Convergent, cited result: **the LLM reframe opens NO new structural niche.**

- WHAT SAGE PROVABLY IS (citations): its READ is transformer attention (Ramsauer 2020, "Hopfield Networks is All You Need"); its merge-WRITE is the delta-rule fast-weight write (Schlag/Irie/Schmidhuber 2021, "Linear Transformers Are Secretly Fast Weight Programmers"); its decay is palimpsest Hopfield (Storkey). No new mechanism. [CORRECTED 2026-11-30: this line previously said a dense modern Hopfield layer has exponential capacity 'at equal bytes' and so strictly dominates SAGE. That is wrong. A modern Hopfield net stores each pattern as one row (N patterns = N x d numbers, the same as N SAGE slots); its exponential capacity counts how many well-separated patterns fit in d dimensions, not bytes. SAGE's argmax/softmax read IS a one-step modern Hopfield retrieval, with capacity set by slot count and pattern separation (spherical-code bound; Hu, Wu & Liu, NeurIPS 2024).] For LLM memory, SAGE = RAG with a merge-upsert instead of append.
- PROPERTY LATTICE FULLY COVERED: gradient-free+associative = RAG & attention/Hopfield; bounded+consolidating = online k-means / bounded dedup store (SAGE already TIES this, agent_memory + MNIST); continual gradient-free write = RAG. No orphaned cell. The closest-to-orphan (superimposed/key-free) is owned by modern Hopfield (better capacity).
- NICHES CHECKED, ALL COLLAPSE: edge/no-backprop -> a cache suffices; privacy/unlearning -> vector DB deletes rows too, and merge-for-no-raw-text DESTROYS clean per-fact deletion (properties fight); one-shot binding -> KV-cache IS gradient-free Hebbian binding (TTT=linear attention=fast weights, formal); continual personalization -> the already-banked win (beats GRADIENT methods, TIES prototype stores).
- HARDWARE: ties NCM. The "Hebbian write needs no division, NCM's mean does" premise is REFUTED - analog conductance decay implements running means for free. SAGE wins only over backprop memory, shared by all gradient-free methods.
- P(real structural LLM-memory niche) ~= 0.06. Skeptic's warning: do not gerrymander a niche by stacking qualifiers until only SAGE fits (the failure mode behind every prior overclaim). The matched-consolidation test has ALREADY been run twice (both ties).
- NET: no arm six. The deliverable is the falsification writeup, now strengthened by placing SAGE precisely in the associative-memory family (attention/Hopfield/fast-weights at lower capacity). Key papers: Titans 2501.00663; TTT 2407.04620; Hopfield-is-attention 2008.02217; Fast-Weight-Programmers 2102.11174; Larimar 2403.11901; Gated DeltaNet 2412.06464; in-memory associative memory Nat.Commun. 2026 (2505.12960); exact-gradient-AIMC 2406.12774.

## Papers assessment + honest v2 drafts (2026-06-18)

Reviewed the user's PUBLISHED v1 preprints in `PAPERS/` against the whole investigation. Outcome: v1 OVERCLAIMS and is missing the key baselines.
- **Main paper** (`sage_arxiv_paper_final.pdf`, "Memory for All"): headline "the geometry computes; weights not needed" CONTRADICTS its own discussion (geometry = addressing layer). Compares SAGE only to MLPs/neural nets, NEVER to NCM/k-means/dedup-store (the real competitors that tie/beat it). "0.000% sparsity / infinite efficiency" is misleading (retrieval scans all N^3 slots). "100% rollout" = an explicit dictionary (conceded). Analogy 58.3% = GloVe's own arithmetic, degraded by the cube. A reviewer rejects on the missing NCM baseline alone.
- **Drone paper** (`sage_drone_paper_final.pdf`): much healthier (explicit proof-of-concept + honest 6-gap analysis; graceful-degradation is structurally true). Fixable: "RAG can't / only SAGE can do this" is FALSE (any local vector-store fallback gives zero defaults) -> add the local-store baseline; drop "geometry computes".
- **`LLI-CAMS...Dreaming...pdf` is NOT the user's** (Cleilson Elias de Sousa, UFRJ) -- a separate memory-for-AI framework; leave it.
- DELIVERED honest v2 full manuscripts: `PAPERS/sage_arxiv_v2_full.md` (main, baseline-augmented Table 1 with today's numbers: SAGE beats neural nets, ties NCM, loses to per-class k-means 86.2 vs 90.8 McNemar p=4e-13; geometry decorative; sparsity withdrawn; positioned as attention/Hopfield/delta-rule family), `PAPERS/sage_drone_v2_full.md` (local-store baseline + Gap 7), and `PAPERS/sage_v2_honest_revision.md` (claim-by-claim corrections + arXiv changelog). The v2 = modest, defensible, integrity-preserving (a researcher who tested their own idea and reported it straight). Next: exact numbers from results/*.json, regenerate figures, convert to Word/LaTeX.

## Test 11 -- Resonator factorization (pre-registered)
- Task: factor s = e1(*)e2(*)e3, disjoint codebooks, no superposition. D=768 (real phasors: effective dof ~D/2), T_max=100, 200 trials/cell.
- [ideal|N=50] res=43.0% icm=4.5% greedy=4.5% subset=0.0% | res-icm=+38.5pp CI[+31.5,+45.5] McNemar p=2.75e-21 | iters res=12.2
- [ideal|N=100] res=7.0% icm=1.0% greedy=1.0% subset=0.0% | res-icm=+6.0pp CI[+2.5,+10.0] McNemar p=1.83e-03 | iters res=18.3
- [ideal|N=200] res=0.0% icm=0.0% greedy=0.0% subset=0.0% | res-icm=+0.0pp CI[+0.0,+0.0] McNemar p=1.00e+00 | iters res=16.7
- [ideal|N=500] res=0.0% icm=0.0% greedy=0.0% subset=0.0% | res-icm=+0.0pp CI[+0.0,+0.0] McNemar p=1.00e+00 | iters res=14.0
- [real_raw|N=50] res=0.0% icm=99.5% greedy=99.0% subset=0.5% | res-icm=-99.5pp CI[-100.0,-98.5] McNemar p=2.49e-60 | iters res=4.1
- [real_raw|N=100] res=0.0% icm=100.0% greedy=99.5% subset=0.0% | res-icm=-100.0pp CI[-100.0,-100.0] McNemar p=1.24e-60 | iters res=4.0
- [real_raw|N=200] res=0.0% icm=98.0% greedy=96.0% subset=0.0% | res-icm=-98.0pp CI[-99.5,-96.0] McNemar p=1.99e-59 | iters res=4.0
- [real_raw|N=500] res=0.0% icm=96.5% greedy=94.5% subset=0.0% | res-icm=-96.5pp CI[-99.0,-94.0] McNemar p=1.59e-58 | iters res=4.0
- [real_iso|N=50] res=32.5% icm=9.0% greedy=8.0% subset=1.0% | res-icm=+23.5pp CI[+17.0,+30.5] McNemar p=1.75e-10 | iters res=11.7
- [real_iso|N=100] res=4.0% icm=1.5% greedy=1.0% subset=0.0% | res-icm=+2.5pp CI[-0.5,+5.5] McNemar p=2.27e-01 | iters res=13.7
- [real_iso|N=200] res=0.0% icm=0.0% greedy=0.0% subset=0.0% | res-icm=+0.0pp CI[+0.0,+0.0] McNemar p=1.00e+00 | iters res=13.9
- [real_iso|N=500] res=0.0% icm=0.0% greedy=0.0% subset=0.0% | res-icm=+0.0pp CI[+0.0,+0.0] McNemar p=1.00e+00 | iters res=13.2
- **VERDICT (computed vs pre-registered gate): IMPLEMENTATION SUSPECT (ideal N=100 below 90%) -- debug before verdict**

## Test 11 -- Resonator factorization (pre-registered)
- Task: factor s = e1(*)e2(*)e3, disjoint codebooks, no superposition. D=768 (real phasors: effective dof ~D/2), T_max=100, 200 trials/cell.
- [ideal|N=50] res=30.0% icm=9.0% greedy=9.0% subset=0.5% | res-icm=+21.0pp CI[+15.0,+27.5] McNemar p=4.46e-10 | iters res=13.2
- [ideal|N=100] res=1.0% icm=1.5% greedy=1.5% subset=0.0% | res-icm=-0.5pp CI[-3.0,+1.5] McNemar p=1.00e+00 | iters res=15.5
- [ideal|N=200] res=0.0% icm=0.0% greedy=0.0% subset=0.0% | res-icm=+0.0pp CI[+0.0,+0.0] McNemar p=1.00e+00 | iters res=13.3
- [ideal|N=500] res=0.0% icm=0.0% greedy=0.0% subset=0.0% | res-icm=+0.0pp CI[+0.0,+0.0] McNemar p=1.00e+00 | iters res=12.6
- [real_raw|N=50] res=0.0% icm=99.5% greedy=99.0% subset=0.5% | res-icm=-99.5pp CI[-100.0,-98.5] McNemar p=2.49e-60 | iters res=4.1
- [real_raw|N=100] res=0.0% icm=100.0% greedy=99.5% subset=0.0% | res-icm=-100.0pp CI[-100.0,-100.0] McNemar p=1.24e-60 | iters res=4.0
- [real_raw|N=200] res=0.0% icm=98.0% greedy=96.0% subset=0.0% | res-icm=-98.0pp CI[-99.5,-96.0] McNemar p=1.99e-59 | iters res=4.0
- [real_raw|N=500] res=0.0% icm=96.5% greedy=94.5% subset=0.0% | res-icm=-96.5pp CI[-99.0,-94.0] McNemar p=1.59e-58 | iters res=4.0
- [real_iso|N=50] res=29.5% icm=9.5% greedy=8.0% subset=1.0% | res-icm=+20.0pp CI[+13.0,+27.0] McNemar p=1.62e-07 | iters res=11.8
- [real_iso|N=100] res=3.5% icm=2.0% greedy=1.5% subset=0.5% | res-icm=+1.5pp CI[-1.5,+5.0] McNemar p=5.49e-01 | iters res=12.8
- [real_iso|N=200] res=0.0% icm=0.0% greedy=0.0% subset=0.0% | res-icm=+0.0pp CI[+0.0,+0.0] McNemar p=1.00e+00 | iters res=14.2
- [real_iso|N=500] res=0.0% icm=0.0% greedy=0.0% subset=0.0% | res-icm=+0.0pp CI[+0.0,+0.0] McNemar p=1.00e+00 | iters res=13.1
- **VERDICT (computed vs pre-registered gate): IMPLEMENTATION SUSPECT (ideal N=100 below 90%) -- debug before verdict**

## Test 12 -- Anisotropy vs factorization (real embeddings)
- Question: does embedding anisotropy ENABLE greedy 3-factor FHRR factorization, and does All-but-the-Top destroy it?
- Predictions registered before running: P1 monotone fall with n_pc; P2 tracks mean|cos|; P3 greedy within 5pp of ICM; P4 resonator flat.
- Controls: C1 distinct_frac, C2 top1-top2 margin, C3 selected-pair cosine; matched-resource baselines table_bytes (3N of N^3 composites at equal bytes) and enum_flops (ICM's FLOP budget).
- [npc=0|N=50 |cos|=0.433] grd=100.0% icm=100.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.531 selcos=0.420 it=1.0
- [npc=0|N=100 |cos|=0.433] grd=100.0% icm=100.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.519 selcos=0.419 it=1.0
- [npc=1|N=50 |cos|=0.048] grd=0.0% icm=0.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.811 selcos=0.039 it=4.9
- [npc=1|N=100 |cos|=0.048] grd=0.0% icm=0.0% res=37.5% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.778 selcos=0.042 it=4.5
- [npc=5|N=50 |cos|=0.047] grd=0.0% icm=0.0% res=25.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.833 selcos=0.050 it=4.4
- [npc=5|N=100 |cos|=0.047] grd=0.0% icm=0.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.802 selcos=0.052 it=4.4
- **VERDICT (computed): CONFIRMED -- anisotropy enables greedy factorization; isotropization destroys it. ICM beats both matched-resource baselines by >10pp at: npc=0|N=50, npc=0|N=100. P1=True P3=True P4=True**

## Test 12 -- Anisotropy vs factorization (real embeddings)
- Question: does embedding anisotropy ENABLE greedy 3-factor FHRR factorization, and does All-but-the-Top destroy it?
- Predictions registered before running: P1 monotone fall with n_pc; P2 tracks mean|cos|; P3 greedy within 5pp of ICM; P4 resonator flat.
- Controls: C1 distinct_frac, C2 top1-top2 margin, C3 selected-pair cosine; matched-resource baselines table_bytes (3N of N^3 composites at equal bytes) and enum_flops (ICM's FLOP budget).
- [npc=0|N=50 |cos|=0.433] grd=100.0% icm=100.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.530 selcos=0.417 it=1.0
- [npc=0|N=100 |cos|=0.433] grd=95.0% icm=100.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.496 selcos=0.431 it=1.1
- [npc=0|N=200 |cos|=0.433] grd=100.0% icm=100.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.461 selcos=0.448 it=1.0
- [npc=0|N=500 |cos|=0.433] grd=100.0% icm=100.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.416 selcos=0.434 it=1.0
- [npc=1|N=50 |cos|=0.048] grd=2.5% icm=5.0% res=10.0% | tbl=0.0% enum=0.0% | distinct=0.97 margin=0.797 selcos=0.045 it=4.5
- [npc=1|N=100 |cos|=0.048] grd=0.0% icm=0.0% res=5.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.787 selcos=0.047 it=4.6
- [npc=1|N=200 |cos|=0.048] grd=0.0% icm=0.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.718 selcos=0.048 it=4.5
- [npc=1|N=500 |cos|=0.048] grd=0.0% icm=0.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.649 selcos=0.048 it=4.5
- [npc=2|N=50 |cos|=0.048] grd=10.0% icm=10.0% res=27.5% | tbl=0.0% enum=2.5% | distinct=1.00 margin=0.815 selcos=0.041 it=4.1
- [npc=2|N=100 |cos|=0.048] grd=2.5% icm=5.0% res=2.5% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.766 selcos=0.048 it=4.5
- [npc=2|N=200 |cos|=0.048] grd=0.0% icm=2.5% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.730 selcos=0.047 it=4.6
- [npc=2|N=500 |cos|=0.048] grd=2.5% icm=2.5% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.645 selcos=0.044 it=4.5
- [npc=5|N=50 |cos|=0.047] grd=0.0% icm=0.0% res=22.5% | tbl=0.0% enum=2.5% | distinct=1.00 margin=0.815 selcos=0.040 it=4.5
- [npc=5|N=100 |cos|=0.047] grd=2.5% icm=5.0% res=2.5% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.795 selcos=0.050 it=4.5
- [npc=5|N=200 |cos|=0.047] grd=0.0% icm=0.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.708 selcos=0.048 it=4.7
- [npc=5|N=500 |cos|=0.047] grd=0.0% icm=0.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.664 selcos=0.045 it=4.7
- [npc=10|N=50 |cos|=0.046] grd=2.5% icm=5.0% res=25.0% | tbl=0.0% enum=2.5% | distinct=1.00 margin=0.842 selcos=0.048 it=4.4
- [npc=10|N=100 |cos|=0.046] grd=0.0% icm=0.0% res=2.5% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.780 selcos=0.049 it=4.7
- [npc=10|N=200 |cos|=0.046] grd=0.0% icm=0.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.749 selcos=0.043 it=4.6
- [npc=10|N=500 |cos|=0.046] grd=0.0% icm=0.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.674 selcos=0.039 it=4.8
- [npc=20|N=50 |cos|=0.046] grd=2.5% icm=2.5% res=27.5% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.833 selcos=0.044 it=4.5
- [npc=20|N=100 |cos|=0.046] grd=0.0% icm=0.0% res=7.5% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.813 selcos=0.042 it=4.7
- [npc=20|N=200 |cos|=0.046] grd=0.0% icm=0.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.777 selcos=0.054 it=4.8
- [npc=20|N=500 |cos|=0.046] grd=0.0% icm=0.0% res=0.0% | tbl=0.0% enum=0.0% | distinct=1.00 margin=0.644 selcos=0.040 it=4.7
- **VERDICT (computed): CONFIRMED -- anisotropy enables greedy factorization; isotropization destroys it. ICM beats both matched-resource baselines by >10pp at: npc=0|N=50, npc=0|N=100, npc=0|N=200, npc=0|N=500. P1=True P3=True P4=True**

## Test 13 -- Superposition capacity under anisotropy
- Decides whether Test 12's carrier mechanism survives the operation SAGE actually performs: querying a memory of K superposed facts.
- PRIMARY metric: cued retrieval (object | subject, relation). SECONDARY: uncued full-triple recovery. Chance levels reported.
- Predictions registered before running: P1 accuracy falls with K; P2 (CRUX) anisotropy HURTS superposition, reversing Test 12; P3 overlap < disjoint; P4 matched-bytes table beats FHRR at every K.
- [npc=0|disjoint|N=200|K=1 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=100.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.447 distinct=1.00
- [npc=0|disjoint|N=200|K=3 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=90.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.380 distinct=1.00
- [npc=0|disjoint|N=200|K=8 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=20.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.205 distinct=1.00
- [npc=0|disjoint|N=200|K=20 |cos|=0.433] cued=80.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.045 distinct=1.00
- [npc=0|disjoint|N=200|K=32 |cos|=0.433] cued=30.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.016 distinct=1.00
- [npc=0|overlap|N=200|K=1 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=40.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.497 distinct=1.00
- [npc=0|overlap|N=200|K=3 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=40.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.364 distinct=1.00
- [npc=0|overlap|N=200|K=8 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=20.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.172 distinct=1.00
- [npc=0|overlap|N=200|K=20 |cos|=0.433] cued=80.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.056 distinct=1.00
- [npc=0|overlap|N=200|K=32 |cos|=0.433] cued=30.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.028 distinct=1.00
- [npc=1|disjoint|N=200|K=1 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.744 distinct=1.00
- [npc=1|disjoint|N=200|K=3 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.717 distinct=1.00
- [npc=1|disjoint|N=200|K=8 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.611 distinct=1.00
- [npc=1|disjoint|N=200|K=20 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.493 distinct=1.00
- [npc=1|disjoint|N=200|K=32 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.356 distinct=1.00
- [npc=1|overlap|N=200|K=1 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.701 distinct=1.00
- [npc=1|overlap|N=200|K=3 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.665 distinct=1.00
- [npc=1|overlap|N=200|K=8 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=10.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.625 distinct=1.00
- [npc=1|overlap|N=200|K=20 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.508 distinct=1.00
- [npc=1|overlap|N=200|K=32 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.433 distinct=1.00
- **VERDICT (computed): REACHES WALL -- cued retrieval >=70% at K>=32. ONLY the ISOTROPIC condition reaches it (npc=1|disjoint|N=200|K=32, npc=1|overlap|N=200|K=32). The Test 12 carrier mechanism does NOT survive superposition: anisotropy helps single-composite factorization and hurts memory capacity. These are opposing regimes.  || P1=True P2(crux, iso>raw)=True [raw_wins=0 iso_wins=4 ties=6] P3=False P4=True**

## Test 13 -- Superposition capacity under anisotropy
- Decides whether Test 12's carrier mechanism survives the operation SAGE actually performs: querying a memory of K superposed facts.
- PRIMARY metric: cued retrieval (object | subject, relation). SECONDARY: uncued full-triple recovery. Chance levels reported.
- Predictions registered before running: P1 accuracy falls with K; P2 (CRUX) anisotropy HURTS superposition, reversing Test 12; P3 overlap < disjoint; P4 matched-bytes table beats FHRR at every K.
- [npc=0|disjoint|N=200|K=1 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=100.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.455 distinct=1.00
- [npc=0|disjoint|N=200|K=2 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=100.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.411 distinct=1.00
- [npc=0|disjoint|N=200|K=3 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=90.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.365 distinct=1.00
- [npc=0|disjoint|N=200|K=5 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=70.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.294 distinct=1.00
- [npc=0|disjoint|N=200|K=8 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=56.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.190 distinct=1.00
- [npc=0|disjoint|N=200|K=12 |cos|=0.433] cued=98.3% (chance 0.50%) uncued=20.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.128 distinct=0.98
- [npc=0|disjoint|N=200|K=20 |cos|=0.433] cued=71.7% (chance 0.50%) uncued=3.3% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.055 distinct=0.93
- [npc=0|disjoint|N=200|K=32 |cos|=0.433] cued=36.7% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.029 distinct=0.93
- [npc=0|disjoint|N=200|K=50 |cos|=0.433] cued=18.3% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.027 distinct=0.83
- [npc=0|disjoint|N=500|K=1 |cos|=0.433] cued=100.0% (chance 0.20%) uncued=93.3% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.436 distinct=1.00
- [npc=0|disjoint|N=500|K=2 |cos|=0.433] cued=100.0% (chance 0.20%) uncued=91.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.363 distinct=1.00
- [npc=0|disjoint|N=500|K=3 |cos|=0.433] cued=100.0% (chance 0.20%) uncued=71.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.315 distinct=1.00
- [npc=0|disjoint|N=500|K=5 |cos|=0.433] cued=100.0% (chance 0.20%) uncued=46.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.261 distinct=1.00
- [npc=0|disjoint|N=500|K=8 |cos|=0.433] cued=100.0% (chance 0.20%) uncued=23.3% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.177 distinct=1.00
- [npc=0|disjoint|N=500|K=12 |cos|=0.433] cued=95.0% (chance 0.20%) uncued=10.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.108 distinct=1.00
- [npc=0|disjoint|N=500|K=20 |cos|=0.433] cued=66.7% (chance 0.20%) uncued=1.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.038 distinct=0.97
- [npc=0|disjoint|N=500|K=32 |cos|=0.433] cued=21.7% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.017 distinct=0.98
- [npc=0|disjoint|N=500|K=50 |cos|=0.433] cued=5.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.015 distinct=0.75
- [npc=0|overlap|N=200|K=1 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=18.3% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.460 distinct=1.00
- [npc=0|overlap|N=200|K=2 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=20.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.410 distinct=1.00
- [npc=0|overlap|N=200|K=3 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=15.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.361 distinct=1.00
- [npc=0|overlap|N=200|K=5 |cos|=0.433] cued=100.0% (chance 0.50%) uncued=26.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.271 distinct=1.00
- [npc=0|overlap|N=200|K=8 |cos|=0.433] cued=98.3% (chance 0.50%) uncued=10.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.173 distinct=1.00
- [npc=0|overlap|N=200|K=12 |cos|=0.433] cued=98.3% (chance 0.50%) uncued=8.3% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.119 distinct=1.00
- [npc=0|overlap|N=200|K=20 |cos|=0.433] cued=70.0% (chance 0.50%) uncued=3.3% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.058 distinct=1.00
- [npc=0|overlap|N=200|K=32 |cos|=0.433] cued=40.0% (chance 0.50%) uncued=1.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.023 distinct=0.92
- [npc=0|overlap|N=200|K=50 |cos|=0.433] cued=10.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.018 distinct=0.98
- [npc=0|overlap|N=500|K=1 |cos|=0.433] cued=100.0% (chance 0.20%) uncued=18.3% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.416 distinct=1.00
- [npc=0|overlap|N=500|K=2 |cos|=0.433] cued=100.0% (chance 0.20%) uncued=20.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.389 distinct=1.00
- [npc=0|overlap|N=500|K=3 |cos|=0.433] cued=100.0% (chance 0.20%) uncued=15.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.303 distinct=1.00
- [npc=0|overlap|N=500|K=5 |cos|=0.433] cued=98.3% (chance 0.20%) uncued=15.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.237 distinct=1.00
- [npc=0|overlap|N=500|K=8 |cos|=0.433] cued=100.0% (chance 0.20%) uncued=10.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.157 distinct=1.00
- [npc=0|overlap|N=500|K=12 |cos|=0.433] cued=96.7% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.105 distinct=1.00
- [npc=0|overlap|N=500|K=20 |cos|=0.433] cued=63.3% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.042 distinct=1.00
- [npc=0|overlap|N=500|K=32 |cos|=0.433] cued=21.7% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.023 distinct=1.00
- [npc=0|overlap|N=500|K=50 |cos|=0.433] cued=1.7% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.018 distinct=0.97
- [npc=1|disjoint|N=200|K=1 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.737 distinct=1.00
- [npc=1|disjoint|N=200|K=2 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.723 distinct=1.00
- [npc=1|disjoint|N=200|K=3 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=1.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.711 distinct=1.00
- [npc=1|disjoint|N=200|K=5 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=1.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.678 distinct=1.00
- [npc=1|disjoint|N=200|K=8 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=5.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.624 distinct=1.00
- [npc=1|disjoint|N=200|K=12 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=1.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.609 distinct=1.00
- [npc=1|disjoint|N=200|K=20 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.514 distinct=1.00
- [npc=1|disjoint|N=200|K=32 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.384 distinct=1.00
- [npc=1|disjoint|N=200|K=50 |cos|=0.048] cued=85.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.282 distinct=1.00
- [npc=1|disjoint|N=500|K=1 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.663 distinct=1.00
- [npc=1|disjoint|N=500|K=2 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.608 distinct=1.00
- [npc=1|disjoint|N=500|K=3 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=1.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.654 distinct=1.00
- [npc=1|disjoint|N=500|K=5 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.595 distinct=1.00
- [npc=1|disjoint|N=500|K=8 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.579 distinct=1.00
- [npc=1|disjoint|N=500|K=12 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.526 distinct=1.00
- [npc=1|disjoint|N=500|K=20 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.441 distinct=1.00
- [npc=1|disjoint|N=500|K=32 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.318 distinct=1.00
- [npc=1|disjoint|N=500|K=50 |cos|=0.048] cued=78.3% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.226 distinct=1.00
- [npc=1|overlap|N=200|K=1 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=1.7% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.744 distinct=1.00
- [npc=1|overlap|N=200|K=2 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.692 distinct=1.00
- [npc=1|overlap|N=200|K=3 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.706 distinct=1.00
- [npc=1|overlap|N=200|K=5 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.666 distinct=1.00
- [npc=1|overlap|N=200|K=8 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.659 distinct=1.00
- [npc=1|overlap|N=200|K=12 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.606 distinct=1.00
- [npc=1|overlap|N=200|K=20 |cos|=0.048] cued=100.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.508 distinct=1.00
- [npc=1|overlap|N=200|K=32 |cos|=0.048] cued=91.7% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.386 distinct=1.00
- [npc=1|overlap|N=200|K=50 |cos|=0.048] cued=90.0% (chance 0.50%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.291 distinct=1.00
- [npc=1|overlap|N=500|K=1 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.673 distinct=1.00
- [npc=1|overlap|N=500|K=2 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.592 distinct=1.00
- [npc=1|overlap|N=500|K=3 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.620 distinct=1.00
- [npc=1|overlap|N=500|K=5 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.603 distinct=1.00
- [npc=1|overlap|N=500|K=8 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.561 distinct=1.00
- [npc=1|overlap|N=500|K=12 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.512 distinct=1.00
- [npc=1|overlap|N=500|K=20 |cos|=0.048] cued=100.0% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.394 distinct=1.00
- [npc=1|overlap|N=500|K=32 |cos|=0.048] cued=98.3% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.321 distinct=1.00
- [npc=1|overlap|N=500|K=50 |cos|=0.048] cued=78.3% (chance 0.20%) uncued=0.0% | tbl_bytes=100.0% (cap 2048 facts) | margin=0.221 distinct=1.00
- **VERDICT (computed): REACHES WALL -- cued retrieval >=70% at K>=32. ONLY the ISOTROPIC condition reaches it (npc=1|disjoint|N=200|K=32, npc=1|disjoint|N=200|K=50, npc=1|disjoint|N=500|K=32, npc=1|disjoint|N=500|K=50, npc=1|overlap|N=200|K=32, npc=1|overlap|N=200|K=50, npc=1|overlap|N=500|K=32, npc=1|overlap|N=500|K=50). The Test 12 carrier mechanism does NOT survive superposition: anisotropy helps single-composite factorization and hurts memory capacity. These are opposing regimes.  || P1=True P2(crux, iso>raw)=True [raw_wins=0 iso_wins=12 ties=24] P3=True P4=True**

## Test 14 -- Partial anisotropy alpha sweep
- Tests 12 and 13 only sampled the endpoints (n_pc=0 vs 1), which is a cliff: one PC carries nearly all anisotropy (|cos| 0.433 -> 0.048). This sweeps the common component by a scale factor alpha instead of removing it.
- Question: does an alpha exist where factorization AND cued memory at K=32 are both >=70%? P4 deliberately UNREGISTERED so neither outcome can be claimed as expected.
- [alpha=0.00 |cos|=0.048] factorization=0.0% | cued@K8=100.0% cued@K32=100.0% | min(fact,K32)=0.0%
- [alpha=0.20 |cos|=0.052] factorization=8.3% | cued@K8=100.0% cued@K32=100.0% | min(fact,K32)=8.3%
- [alpha=0.50 |cos|=0.162] factorization=75.0% | cued@K8=100.0% cued@K32=100.0% | min(fact,K32)=75.0%
- [alpha=1.00 |cos|=0.433] factorization=100.0% | cued@K8=100.0% cued@K32=58.3% | min(fact,K32)=58.3%
- **VERDICT (computed): SWEET SPOT FOUND -- the trade-off is TUNABLE. Both metrics >=70% at: alpha=0.50 (fact 0.75 / cued 1.00, |cos| 0.162). SAGE gains one preprocessing knob instead of an either/or.  || P1=True P2=True P3=True**

## Test 14 -- Partial anisotropy alpha sweep
- Tests 12 and 13 only sampled the endpoints (n_pc=0 vs 1), which is a cliff: one PC carries nearly all anisotropy (|cos| 0.433 -> 0.048). This sweeps the common component by a scale factor alpha instead of removing it.
- Question: does an alpha exist where factorization AND cued memory at K=32 are both >=70%? P4 deliberately UNREGISTERED so neither outcome can be claimed as expected.
- [alpha=0.00 |cos|=0.048] factorization=0.0% | cued@K8=100.0% cued@K32=100.0% | min(fact,K32)=0.0%
- [alpha=0.20 |cos|=0.052] factorization=8.3% | cued@K8=100.0% cued@K32=100.0% | min(fact,K32)=8.3%
- [alpha=0.50 |cos|=0.162] factorization=75.0% | cued@K8=100.0% cued@K32=100.0% | min(fact,K32)=75.0%
- [alpha=1.00 |cos|=0.433] factorization=100.0% | cued@K8=100.0% cued@K32=58.3% | min(fact,K32)=58.3%
- **VERDICT (computed): SWEET SPOT FOUND -- the trade-off is TUNABLE. Both metrics >=70% at: alpha=0.50 (fact 0.75 / cued 1.00, |cos| 0.162). SAGE gains one preprocessing knob instead of an either/or.  || P1=True P2=True P3=True**

## Test 14 -- Partial anisotropy alpha sweep
- Tests 12 and 13 only sampled the endpoints (n_pc=0 vs 1), which is a cliff: one PC carries nearly all anisotropy (|cos| 0.433 -> 0.048). This sweeps the common component by a scale factor alpha instead of removing it.
- Question: does an alpha exist where factorization AND cued memory at K=32 are both >=70%? P4 deliberately UNREGISTERED so neither outcome can be claimed as expected.
- [alpha=0.00 |cos|=0.048] factorization=0.0% | cued@K8=100.0% cued@K20=100.0% cued@K32=95.6% | min(fact,K32)=0.0%
- [alpha=0.05 |cos|=0.048] factorization=2.2% | cued@K8=100.0% cued@K20=100.0% cued@K32=98.9% | min(fact,K32)=2.2%
- [alpha=0.10 |cos|=0.048] factorization=0.0% | cued@K8=100.0% cued@K20=100.0% cued@K32=96.7% | min(fact,K32)=0.0%
- [alpha=0.15 |cos|=0.049] factorization=2.2% | cued@K8=100.0% cued@K20=100.0% cued@K32=98.9% | min(fact,K32)=2.2%
- [alpha=0.20 |cos|=0.053] factorization=2.2% | cued@K8=100.0% cued@K20=100.0% cued@K32=97.8% | min(fact,K32)=2.2%
- [alpha=0.30 |cos|=0.073] factorization=14.4% | cued@K8=100.0% cued@K20=100.0% cued@K32=97.8% | min(fact,K32)=14.4%
- [alpha=0.40 |cos|=0.110] factorization=28.9% | cued@K8=100.0% cued@K20=100.0% cued@K32=96.7% | min(fact,K32)=28.9%
- [alpha=0.50 |cos|=0.163] factorization=63.3% | cued@K8=100.0% cued@K20=100.0% cued@K32=94.4% | min(fact,K32)=63.3%
- [alpha=0.60 |cos|=0.219] factorization=83.3% | cued@K8=100.0% cued@K20=97.8% cued@K32=84.4% | min(fact,K32)=83.3%
- [alpha=0.80 |cos|=0.328] factorization=93.3% | cued@K8=100.0% cued@K20=90.0% cued@K32=55.6% | min(fact,K32)=55.6%
- [alpha=1.00 |cos|=0.433] factorization=97.8% | cued@K8=100.0% cued@K20=64.4% cued@K32=31.1% | min(fact,K32)=31.1%
- **VERDICT (computed): SWEET SPOT FOUND -- the trade-off is TUNABLE. Both metrics >=70% at: alpha=0.60 (fact 0.83 / cued 0.84, |cos| 0.219). SAGE gains one preprocessing knob instead of an either/or.  || P1=True P2=True P3=True**

## Test 15 -- Held-out validation of the alpha optimum
- Addresses three weaknesses in Test 14: in-sample alpha selection, coarse grid across the cliff, and no uncertainty on the optimum.
- Protocol: disjoint FIT/HELD split; mean + top-1 PC learned on FIT ONLY and applied to both; paired design (identical index selections across alphas); 2000-resample bootstrap on alpha*.
- Criteria registered before running: S1 transfer (HELD >=70% on both at alpha*_FIT); S2 |alpha*_FIT - alpha*_HELD| <= 0.10; S3 bootstrap CI span <= 0.20.
- [FIT alpha=0.40 |cos|=0.111] fact=62.5% cued@K32=100.0% min=62.5%
- [FIT alpha=0.55 |cos|=0.190] fact=91.7% cued@K32=100.0% min=91.7%
- [FIT alpha=0.70 |cos|=0.277] fact=100.0% cued@K32=87.5% min=87.5%
- [FIT alpha=1.00 |cos|=0.433] fact=100.0% cued@K32=41.7% min=41.7%
- [HELD alpha=0.40 |cos|=0.112] fact=33.3% cued@K32=91.7% min=33.3%
- [HELD alpha=0.55 |cos|=0.191] fact=75.0% cued@K32=83.3% min=75.0%
- [HELD alpha=0.70 |cos|=0.274] fact=95.8% cued@K32=62.5% min=62.5%
- [HELD alpha=1.00 |cos|=0.433] fact=100.0% cued@K32=41.7% min=41.7%
- **VERDICT (computed): VALIDATED -- alpha* transfers. FIT alpha*=0.55 -> HELD fact 0.750 / cued 0.833; HELD alpha*=0.55; bootstrap 95% CI [0.55, 0.70]. Report the optimum as alpha ~ 0.55.  || S1=True S2=True S3=True**

## Test 15 -- Held-out validation of the alpha optimum
- Addresses three weaknesses in Test 14: in-sample alpha selection, coarse grid across the cliff, and no uncertainty on the optimum.
- Protocol: disjoint FIT/HELD split; mean + top-1 PC learned on FIT ONLY and applied to both; paired design (identical index selections across alphas); 2000-resample bootstrap on alpha*.
- Criteria registered before running: S1 transfer (HELD >=70% on both at alpha*_FIT); S2 |alpha*_FIT - alpha*_HELD| <= 0.10; S3 bootstrap CI span <= 0.20.
- [FIT alpha=0.30 |cos|=0.072] fact=19.2% cued@K32=96.7% min=19.2%
- [FIT alpha=0.40 |cos|=0.112] fact=43.3% cued@K32=94.2% min=43.3%
- [FIT alpha=0.45 |cos|=0.139] fact=56.7% cued@K32=93.3% min=56.7%
- [FIT alpha=0.50 |cos|=0.163] fact=65.8% cued@K32=90.0% min=65.8%
- [FIT alpha=0.55 |cos|=0.195] fact=75.8% cued@K32=87.5% min=75.8%
- [FIT alpha=0.60 |cos|=0.220] fact=85.0% cued@K32=85.0% min=85.0%
- [FIT alpha=0.65 |cos|=0.248] fact=92.5% cued@K32=83.3% min=83.3%
- [FIT alpha=0.70 |cos|=0.277] fact=95.8% cued@K32=78.3% min=78.3%
- [FIT alpha=0.75 |cos|=0.308] fact=99.2% cued@K32=73.3% min=73.3%
- [FIT alpha=0.85 |cos|=0.359] fact=98.3% cued@K32=60.0% min=60.0%
- [FIT alpha=1.00 |cos|=0.433] fact=98.3% cued@K32=42.5% min=42.5%
- [HELD alpha=0.30 |cos|=0.072] fact=15.8% cued@K32=97.5% min=15.8%
- [HELD alpha=0.40 |cos|=0.112] fact=35.0% cued@K32=95.0% min=35.0%
- [HELD alpha=0.45 |cos|=0.136] fact=55.8% cued@K32=93.3% min=55.8%
- [HELD alpha=0.50 |cos|=0.164] fact=68.3% cued@K32=92.5% min=68.3%
- [HELD alpha=0.55 |cos|=0.188] fact=83.3% cued@K32=90.8% min=83.3%
- [HELD alpha=0.60 |cos|=0.216] fact=89.2% cued@K32=87.5% min=87.5%
- [HELD alpha=0.65 |cos|=0.246] fact=91.7% cued@K32=80.0% min=80.0%
- [HELD alpha=0.70 |cos|=0.274] fact=98.3% cued@K32=75.8% min=75.8%
- [HELD alpha=0.75 |cos|=0.301] fact=100.0% cued@K32=64.2% min=64.2%
- [HELD alpha=0.85 |cos|=0.359] fact=100.0% cued@K32=55.0% min=55.0%
- [HELD alpha=1.00 |cos|=0.437] fact=100.0% cued@K32=43.3% min=43.3%
- **VERDICT (computed): VALIDATED -- alpha* transfers. FIT alpha*=0.60 -> HELD fact 0.892 / cued 0.875; HELD alpha*=0.60; bootstrap 95% CI [0.55, 0.60]. Report the optimum as alpha ~ 0.60.  || S1=True S2=True S3=True**


## Test 16 - Coupled-Wave Substrate (cube vs sphere)

**NO-GO (propagation) - even the ORACLE graph gains only +0.0pp. Fixed coupling buys nothing over cosine at any graph. Wave propagation closed permanently.**

[NOTE 2026-11-30] The ORACLE graph is a best-case condition, not a power check: it shows even a clean true-kNN graph adds nothing, but no condition fed in coupling information that the cosine scores lack, so instrument sensitivity was not demonstrated separately.

```
CUBE   WAVE      sigma=4.22  tau*=0.5  cosine= 91.5%  best= 91.5%  gap= +0.0pp CI[-1.5,+1.5]  shuf= +0.7pp  [no]
CUBE   WAVE      sigma=5.10  tau*=0.4  cosine= 69.8%  best= 68.8%  gap= -1.0pp CI[-2.7,+0.5]  shuf= +0.5pp  [no]
CUBE   WAVE      sigma=5.96  tau*=0.0  cosine= 52.0%  best= 52.0%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.2pp  [no]
CUBE   WAVE      sigma=7.24  tau*=0.5  cosine= 32.8%  best= 32.2%  gap= -0.5pp CI[-2.2,+1.0]  shuf= +0.3pp  [no]
CUBE   DIFFUSION sigma=4.22  tau*=0.0  cosine= 91.5%  best= 91.5%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.7pp  [no]
CUBE   DIFFUSION sigma=5.10  tau*=0.2  cosine= 69.8%  best= 69.2%  gap= -0.5pp CI[-2.5,+1.5]  shuf= +0.0pp  [no]
CUBE   DIFFUSION sigma=5.96  tau*=0.0  cosine= 52.0%  best= 52.0%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.0pp  [no]
CUBE   DIFFUSION sigma=7.24  tau*=0.0  cosine= 32.8%  best= 32.8%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.0pp  [no]
SPHERE WAVE      sigma=4.22  tau*=0.0  cosine= 91.5%  best= 91.5%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.7pp  [no]
SPHERE WAVE      sigma=5.10  tau*=0.0  cosine= 69.8%  best= 69.8%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.5pp  [no]
SPHERE WAVE      sigma=5.96  tau*=0.0  cosine= 52.0%  best= 52.0%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.2pp  [no]
SPHERE WAVE      sigma=7.24  tau*=0.6  cosine= 32.8%  best= 32.0%  gap= -0.8pp CI[-2.8,+1.3]  shuf= +0.3pp  [no]
SPHERE DIFFUSION sigma=4.22  tau*=0.0  cosine= 91.5%  best= 91.5%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.7pp  [no]
SPHERE DIFFUSION sigma=5.10  tau*=0.0  cosine= 69.8%  best= 69.8%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.0pp  [no]
SPHERE DIFFUSION sigma=5.96  tau*=0.0  cosine= 52.0%  best= 52.0%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.0pp  [no]
SPHERE DIFFUSION sigma=7.24  tau*=0.2  cosine= 32.8%  best= 32.2%  gap= -0.5pp CI[-2.5,+1.5]  shuf= +0.0pp  [no]
ORACLE WAVE      sigma=4.22  tau*=0.0  cosine= 91.5%  best= 91.5%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.7pp  [no]
ORACLE WAVE      sigma=5.10  tau*=0.4  cosine= 69.8%  best= 68.5%  gap= -1.2pp CI[-3.3,+0.7]  shuf= +0.5pp  [no]
ORACLE WAVE      sigma=5.96  tau*=0.3  cosine= 52.0%  best= 51.2%  gap= -0.8pp CI[-2.0,+0.3]  shuf= +0.2pp  [no]
ORACLE WAVE      sigma=7.24  tau*=0.0  cosine= 32.8%  best= 32.8%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.3pp  [no]
ORACLE DIFFUSION sigma=4.22  tau*=0.0  cosine= 91.5%  best= 91.5%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.7pp  [no]
ORACLE DIFFUSION sigma=5.10  tau*=0.1  cosine= 69.8%  best= 67.5%  gap= -2.2pp CI[-4.5,+0.0]  shuf= +0.0pp  [no]
ORACLE DIFFUSION sigma=5.96  tau*=0.0  cosine= 52.0%  best= 52.0%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.0pp  [no]
ORACLE DIFFUSION sigma=7.24  tau*=0.0  cosine= 32.8%  best= 32.8%  gap= +0.0pp CI[+0.0,+0.0]  shuf= +0.0pp  [no]
```

## Corrections and record audit (2026-11-30)

- Audit of this file, findings_substrates.md and the v2 drafts against the result JSONs and code. In-place corrections are marked [CORRECTED 2026-11-30], [ADDED 2026-11-30] or [NOTE 2026-11-30]. Pre-edit copies: _backup_2026-11-30/.
- Kill-shot B: '-990.0 pp' was a placeholder (best_sig_margin initialised to -9.9 and printed x100). Verdict unchanged: no significant cell, best raw margin +0.7 pp.
- Digits forgetting benchmark: 'SAGE more robust' on order-std reversed; SGD-MLP's low spread is collapse, not robustness.
- LLM-memory frame: the 'exponential capacity at equal bytes' claim is withdrawn here and in PAPERS/sage_arxiv_v2_full.md and PAPERS/sage_v2_honest_revision.md.
- Agent memory: budget-below-keys cells added; SAGE-flat accuracy = B/500.
- Test 16: the ORACLE is a best-case control, not a power check.
- NOT RUN: the pre-registered substrate experiments C1, M1 (including its RanPAC arm) and S1 from 2026-09-20 never reached this project and have no results. Continual-learning claims still lack RanPAC, SimpleCIL, FeCAM, KLDA and analytic-learning (recursive least squares) baselines.
- SYNTHETIC ONLY, not evidence: SAGESequenceCube v5 (100% = 12 of 12 transitions on random 64-D vectors; rollout via an explicit dictionary) and Test 7 / Force 6 (synthetic 64-D concepts).
- EXP-D2 (run 2026-09-28) had never been logged; entry added to findings_substrates.md.
