# Literature review, part 2: neuroevolution, architecture search, and continual learning

Scope: position the proposed Error-Driven Directed Neuroevolution (EDDN) mechanism for a bounded, gradient-free prototype memory against (a) neuroevolution and evolutionary NAS, (b) evolution strategies and "directed mutation" in evolutionary computation, (c) growing-network methods, and (d) continual-learning (CL) metrics and protocols. Part 1 covers LVQ / prototype learning proper.

Verification policy. Every reference below was located in a web search and, where marked **[fetched]**, the primary PDF was downloaded and read. Items marked **[abstract/snippet only]** were verified bibliographically but the full text could not be retrieved from this sandbox (several hosts are blocked). Nothing is cited from memory alone.

EDDN, as specified for this review: (1) find misclassified training samples; (2) attribute the error to the responsible prototype(s); (3) propose a mutation, either parametric, `p_new = (1-a) p_old + a x_error` with `a = 0.3`, or structural (split / merge / replace / redistribute slots across classes under a fixed total); (4) score the candidate on a held-out validation split; (5) accept if better, otherwise roll back ((1+1)-style elitist hill climbing); (6) keep total capacity fixed; (7) protect earlier classes.

---

## 1. Method-by-method comparison

Comparison axes used throughout: **ED** = error-driven proposal (direction or location of the mutation is computed from misclassified data); **FC** = fixed capacity; **GF** = gradient-free (no backprop through a loss); **CS** = competitive selection among several candidates; **RB** = reversible / rollback of a single accepted-or-rejected change; **FP** = explicit forgetting protection; **SO** = structural operators (add/split/merge/remove).

### 1.1 NEAT (NeuroEvolution of Augmenting Topologies)
Stanley, K. O. and Miikkulainen, R. (2002). "Evolving Neural Networks through Augmenting Topologies." *Evolutionary Computation* 10(2): 99-127. https://nn.cs.utexas.edu/pub-view.php?PubID=114 (also https://www.cse.unr.edu/~sushil/class/gas/papers/NEAT.pdf). **[abstract/snippet only; the PDF host is blocked here, so operator probabilities are not quoted]**

Mechanism. A genetic algorithm that evolves both weights and topology. Search starts from minimal networks with no hidden nodes and *complexifies* by structural mutations (add node, add connection) plus weight perturbations; historical markings (innovation numbers) align genes for crossover; speciation with explicit fitness sharing protects structural innovations long enough to be optimized. Mutations are sampled at random; nothing about the data or the error decides where a node is added. Selection is population-level (weak species members are eliminated); a bad offspring simply dies, it is not "rolled back".

vs. EDDN: ED no; FC no (grows); GF yes; CS yes (population); RB no (population replaces, no single-step undo); FP no; SO yes (add node/link only, no merge). EDDN shares "gradient-free structural mutation + selection" but differs in using error attribution to choose the mutation and in keeping capacity constant.

### 1.2 Deep GA (simple GA for deep RL)
Such, F. P., Madhavan, V., Conti, E., Lehman, J., Stanley, K. O., Clune, J. (2017/2018). "Deep Neuroevolution: Genetic Algorithms Are a Competitive Alternative for Training Deep Neural Networks for Reinforcement Learning." arXiv:1712.06567. https://arxiv.org/abs/1712.06567 **[fetched]**

Mechanism (Algorithm 1 of the paper). Population N (e.g. 12,500+1 on Atari); mutation is isotropic Gaussian noise added to all weights with mutation power sigma (0.002-0.005); truncation selection keeps the top T (e.g. 625) as parents; no crossover. Elitism: "The N-th individual is an unmodified copy of the best individual from the previous generation"; to pick the elite robustly under noise, the top 10 are re-evaluated on 30 additional episodes and the highest mean wins.

vs. EDDN: ED no; FC yes (fixed parameter count); GF yes; CS yes; RB no at the individual level but elitism guarantees the best-so-far is never lost, which is the population analogue of EDDN's "keep if better"; FP no; SO no. The re-evaluation of elite candidates on fresh episodes is the closest precedent for EDDN's validation-based acceptance, and it is motivated by the same problem (noisy fitness).

### 1.3 Safe Mutations (SM-R, SM-G)
Lehman, J., Chen, J., Clune, J., Stanley, K. O. (2018). "Safe Mutations for Deep and Recurrent Neural Networks through Output Gradients." *GECCO '18*. arXiv:1712.06563. https://arxiv.org/abs/1712.06563 **[fetched]**

Mechanism. Define Divergence(delta; w) = mean over archived inputs and outputs of (NN(X_i; w)_k - NN(X_i; w+delta)_k)^2 (eq. 1). **SM-R**: pick a random direction, then line-search the magnitude so the divergence hits a target value (no differentiability needed). **SM-G**: compute a per-weight sensitivity s from the gradient of the *outputs* with respect to the weights (SM-G-SUM uses s = sqrt(sum_k (sum_i grad_w NN(X_i)_k)^2); SM-G-ABS sums absolute per-example gradients; SM-G-SO uses a Hessian-vector product), and rescale a Gaussian perturbation as delta_adjusted = delta / s. The authors are explicit that this is *not* error-driven: "SM-R and SM-G generate pure variation independent of reward," and "SM-R and SM-G are uninformed by performance, and adapt candidate perturbations solely to attain a desired amount of NN output change." The EA is a simple GA with truncation selection; mutations are never individually rejected.

vs. EDDN: ED **no** (sensitivity-scaled, not error-directed); FC yes; GF mostly (SM-G needs output gradients but not a loss gradient; SM-R is fully gradient-free); CS yes (population); RB no; FP no; SO no. Relevance: EDDN's coefficient `a` plays the same role as SM's divergence target (bounding functional change per mutation), but EDDN chooses the *direction* from an error sample, which Safe Mutations deliberately do not.

### 1.4 Evolution Strategies (OpenAI-ES) and Guided ES
Salimans, T., Ho, J., Chen, X., Sidor, S., Sutskever, I. (2017). "Evolution Strategies as a Scalable Alternative to Reinforcement Learning." arXiv:1703.03864. https://arxiv.org/abs/1703.03864 **[fetched]**
Maheswaranathan, N., Metz, L., Tucker, G., Choi, D., Sohl-Dickstein, J. (2019). "Guided evolutionary strategies: augmenting random search with surrogate gradients." *ICML 2019*, PMLR 97: 4264-4273. https://arxiv.org/abs/1806.10230 **[fetched]**

Mechanism. ES estimates a search gradient, grad_theta E F(theta + sigma eps) = (1/sigma) E[F(theta + sigma eps) eps], from isotropic Gaussian perturbations with antithetic (mirrored) sampling and rank-based fitness shaping; all perturbations contribute through a weighted average, none is accepted or rejected. Guided ES replaces the isotropic covariance with Sigma = (alpha/n) I_n + ((1-alpha)/k) U U^T, where U spans the k most recent *surrogate gradients*; alpha = 1 recovers vanilla ES. This is the cleanest example in the ES literature of biasing the mutation distribution with error-related direction information, but it presupposes a (surrogate) gradient.

vs. EDDN: ED partially (Guided ES: direction from surrogate gradients; vanilla ES: no); FC yes; GF yes for ES, partially for Guided ES; CS no (averaging, not selection); RB no; FP no; SO no.

### 1.5 "Directed mutation" in evolutionary computation
Hildebrand, L., Reusch, B., Fathi, M. (1999). "Directed mutation - a new self-adaptation for evolution strategies." *Proc. IEEE CEC 1999*, pp. 1550-1557, DOI 10.1109/CEC.1999.782668. https://researchr.org/publication/HildebrandRF99 **[abstract/snippet only]**
Berlik, S. *Directed Evolutionary Algorithms* (doctoral dissertation, TU Dortmund). https://eldorado.tu-dortmund.de/bitstream/2003/23206/1/DirectedEvolutionaryAlgorithms.pdf **[located; not read]**
Temby, L., Vamplew, P., Berry, A. (2005). "Accelerating Real-Valued Genetic Algorithms Using Mutation-with-Momentum." *AI 2005: Advances in Artificial Intelligence*, pp. 1108-1111. https://link.springer.com/chapter/10.1007/11589990_149 **[abstract only]**
Kramer, O. (2023). "Enhancing Evolution Strategies with Evolution Path Bias." *ESANN 2023*. https://www.esann.org/sites/default/files/proceedings/2023/ES2023-15.pdf **[located; not read]**

Mechanism. "Directed mutation" in this literature means *asymmetric* (skew-normal) or momentum-biased mutation distributions whose skew/bias is self-adapted from the history of successful steps. Direction comes from past successes (an evolution path), not from individual misclassified samples. No fetched source uses the phrase for a data-attributed, per-error mutation as in EDDN.

vs. EDDN: ED no (history-directed, not error-attributed); FC yes; GF yes; CS yes; RB no; FP no; SO no. Terminology note: calling EDDN's operator "directed mutation" will collide with this established meaning; reviewers from the EC community will expect a citation to Hildebrand/Berlik and a clear distinction.

### 1.6 (1+1)-ES, the 1/5 success rule, and "acceptance rate"
Auger, A. and Hansen, N. (2013). Linear convergence of the (1+1)-ES with generalized one-fifth success rule on positively homogeneous functions. arXiv:1310.8397. https://arxiv.org/abs/1310.8397 **[snippet only]**
Glasmachers, T. (2017). "Global Convergence of the (1+1) Evolution Strategy." arXiv:1706.02887. https://arxiv.org/abs/1706.02887 **[snippet only]**
Doerr, B. and Doerr, C. (2019). Self-adjusting mutation rates targeting success probability 1/(s+1) in the (1+1) EA. arXiv:1902.02588. https://arxiv.org/abs/1902.02588 **[snippet only]**

Mechanism. The (1+1)-ES keeps one parent, creates one offspring by mutation, and replaces the parent only if the offspring is at least as good (elitist hill climbing with implicit rollback). Rechenberg's 1/5 rule *measures the success (acceptance) rate* of mutations and adapts step size to hold it near 0.2; Glasmachers calls the (1+1)-ES "the oldest evolution strategy in existence". Discrete (1+1)-EA theory likewise adapts mutation rate to a target success probability.

vs. EDDN: EDDN's accept/rollback loop *is* a (1+1) elitist scheme, and "mutation acceptance rate" is exactly the control statistic of the 1/5 rule. Reporting it is standard; treating it as a novel metric is not defensible. A natural, well-grounded extension for EDDN is to adapt `a` with a 1/5-style rule instead of fixing it.

### 1.7 Lamarckian vs. Darwinian/Baldwinian inheritance
Whitley, D., Gordon, V. S., Mathias, K. (1994). "Lamarckian Evolution, The Baldwin Effect and Function Optimization." *PPSN III*, pp. 6-15. https://www.doi.org/10.1007/3-540-58484-6_245 **[abstract only]**
"Lamarckian Evolution and the Baldwin Effect in Evolutionary Neural Networks" (2006). arXiv:cs/0603004. https://arxiv.org/abs/cs/0603004 **[snippet only; authors not verified]**

Mechanism. Lamarckian: traits acquired by learning are written back into the genotype; Baldwinian: learning only affects fitness. Whitley et al. show Lamarckian search is faster but can converge to local optima where Baldwinian search finds the global one; results are problem-dependent.

vs. EDDN: EDDN is purely Lamarckian, the mutated prototype *is* the new memory; there is no separate genotype. This is also true of LEMONADE and NASH (weights inherited through network morphisms), so EDDN is in good company, but the local-optimum caveat applies.

### 1.8 Large-Scale Evolution and Regularized (Aging) Evolution
Real, E., Moore, S., Selle, A., Saxena, S., Suematsu, Y. L., Tan, J., Le, Q. V., Kurakin, A. (2017). "Large-Scale Evolution of Image Classifiers." *ICML 2017*, PMLR 70: 2902-2911. https://arxiv.org/abs/1703.01041 **[fetched]**
Real, E., Aggarwal, A., Huang, Y., Le, Q. V. (2019). "Regularized Evolution for Image Classifier Architecture Search." *AAAI 2019*. arXiv:1802.01548. https://arxiv.org/abs/1802.01548 **[fetched]**

Mechanism (2017). Population 1000; pairwise tournament: the worse of two random individuals is killed, the better produces a child by one mutation "picked at random from a predetermined set" (ALTER-LEARNING-RATE, IDENTITY, RESET-WEIGHTS, INSERT/REMOVE-CONVOLUTION, ALTER-STRIDE, ALTER-NUMBER-OF-CHANNELS, FILTER-SIZE, INSERT-ONE-TO-ONE, ADD-SKIP, REMOVE-SKIP). Fitness is validation accuracy. Weights are inherited when layer shapes match (Lamarckian); disabling inheritance dropped accuracy from ~94.6% to 92.2%, and a random-search control (selection disabled) reached only 87.3%. (2019) Aging evolution: sample S from population P, best becomes parent, child via a random hidden-state or op mutation, kill the *oldest*; "mutation rules only alter architectures by randomly reconnecting ... and by randomly relabeling".

vs. EDDN: ED no (uniformly random operator and location); FC population fixed but per-model capacity free; GF no (children trained by SGD); CS yes; RB no; FP no; SO yes. The 2017 controls (random search, no-inheritance) are a good template for EDDN ablations.

### 1.9 NASH: hill climbing with network morphisms
Elsken, T., Metzen, J.-H., Hutter, F. (2017). "Simple and Efficient Architecture Search for Convolutional Neural Networks." arXiv:1711.04528 (ICLR 2018 workshop). https://arxiv.org/abs/1711.04528 **[fetched]**

Mechanism (Algorithm 1). From the incumbent, generate n_neigh children, each by applying n_NM network morphisms "sampled uniformly at random" (deepen; widen by x2 or x4; add skip), train each briefly with SGDR, move to the best by validation performance. Crucially, "the current best model is also considered as a child, i.e. our algorithm is not forced to select a new model but can rather also keep the old one if no other one improves upon it" - an explicit accept/reject with the incumbent as fallback. A no-selection control (n_neigh = 1) isolates the value of selection.

vs. EDDN: ED no; FC no (morphisms only grow); GF no; CS yes (n_neigh candidates); RB yes (keep incumbent); FP no; SO yes. This is the closest algorithmic skeleton to EDDN's step 4-5 (propose several, validate, keep best-or-incumbent).

### 1.10 LEMONADE
Elsken, T., Metzen, J. H., Hutter, F. (2019). "Efficient Multi-objective Neural Architecture Search via Lamarckian Evolution." *ICLR 2019*. arXiv:1804.09081. https://arxiv.org/abs/1804.09081 **[fetched]**

Mechanism. Population = current Pareto front over (expensive: validation error; cheap: params/FLOPs). Parents sampled inversely to a KDE over cheap objectives; children by network morphisms (grow) and *approximate* network morphisms that shrink: "(i) remove a randomly chosen layer or a skip connection, (ii) prune a randomly chosen convolutional layer (i.e., remove 1/2 or 1/4 of its filters), and (iii) substitute a randomly chosen convolution by a depthwise separable convolution", with weights recovered by distillation. A second KDE-based acceptance stage decides which children get trained; population is updated to the new Pareto front (100 generations).

vs. EDDN: ED no (all operators and sites random); FC no but resource is an explicit objective, which is a principled alternative to hard fixed capacity; GF no; CS yes; RB implicit (dominated children are discarded, parents persist); FP no; SO yes, including shrink operators (the nearest analogue to EDDN's merge/replace).

### 1.11 Firefly Neural Architecture Descent (and Splitting Steepest Descent)
Wu, L., Liu, B., Stone, P., Liu, Q. (2020). "Firefly Neural Architecture Descent: a General Approach for Growing Neural Networks." *NeurIPS 2020*. arXiv:2102.08574. https://arxiv.org/abs/2102.08574 **[fetched]**
Liu, Q., Wu, L., Wang, D. (2019). "Splitting steepest descent for growing neural architectures." *NeurIPS 2019*. **[cited in Firefly's reference list; not fetched]**

Mechanism. Iterate f_{t+1} = argmin L(f) s.t. f in a functional eps-neighbourhood of f_t and C(f) <= C(f_t) + eta_t. Two width operators: **split** a neuron into two equally weighted copies along opposite directions, sigma(x, theta_i) -> 1/2[sigma(x, theta_i + delta_i) + sigma(x, theta_i - delta_i)]; **add** a new neuron scaled by eps. Selection is by a first-order Taylor expansion of the *training loss*: L(f_{eps,delta}) = L(f) + sum_i eps_i s_i + O(eps^2), keep the eta_t candidates with largest loss decrease (greedy). For CL, a master network holds all past task sub-networks behind binary masks; old neurons are "locked", selected ones are "unlocked" (copied), and new ones added, so capacity grows by kappa(eps)_0 per task. Firefly notes Net2Net grows "by randomly selecting the existing neurons" and NASH "is a random sampling search method", positioning itself as the principled, loss-directed alternative.

vs. EDDN: ED **yes** (which neuron to split and in what direction is chosen by loss gradient), but GF **no**; FC no (growth budget eta_t per step); CS yes (greedy top-k among candidates); RB no (no validation check after growth); FP yes (locking old neurons); SO yes (split/add, no merge). Firefly is the most important "prior art" for EDDN's *split* operator: EDDN can be read as a gradient-free, validation-selected approximation of splitting steepest descent applied to prototypes, with a hard capacity cap instead of a growth budget. That framing is honest and still leaves room for a contribution.

### 1.12 Cascade-Correlation, GradMax, Downward-Growing Neural Networks
Fahlman, S. E. and Lebiere, C. (1990). "The Cascade-Correlation Learning Architecture." *NIPS 2* (NIPS-89), pp. 524-532. https://papers.nips.cc/paper/1989/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html **[abstract/snippet only]**
Evci, U., van Merrienboer, B., Unterthiner, T., Vladymyrov, M., Pedregosa, F. (2022). "GradMax: Growing Neural Networks using Gradient Information." *ICLR 2022*. arXiv:2201.05125. https://arxiv.org/abs/2201.05125 **[abstract/snippet only]**
Laveglia, V. and Trentin, E. (2023). "Downward-Growing Neural Networks." *Entropy* 25(5): 733. https://doi.org/10.3390/e25050733 **[abstract only; MDPI/PMC blocked]**

Mechanism. Cascade-Correlation adds hidden units one at a time, each trained to maximize correlation with the *residual error*, then freezes its input weights - a 1990 instance of error-driven structural growth with frozen (protected) old units. GradMax initializes new neurons to maximize gradient norm via SVD. DGNN (the only paper found under this exact title) grows depth by replacing groups of the lowest hidden neurons with sub-networks trained by target propagation and reports gains over AdaNet and Cascade-Correlation on UCI data; whether the replaced neurons are selected by an error criterion could not be verified from the abstract.

vs. EDDN: Cascade-Correlation is ED yes, FC no, GF no, CS yes (candidate pool of units), RB no, FP yes (freezing), SO yes. It is the earliest clear precedent for "grow where the error is" and should be cited.

### 1.13 Evolutionary NAS survey
Liu, Y., Sun, Y., Xue, B., Zhang, M., Yen, G. G. (2020-2022). "A Survey on Evolutionary Neural Architecture Search." arXiv:2008.10937. https://arxiv.org/abs/2008.10937 **[abstract only; journal venue (reported elsewhere as IEEE TNNLS) not verified here]**

Organizes 200+ ENAS papers into encoding space, population initialization, population updating (selection/mutation/crossover) and evaluation (including surrogate and early-stopping evaluation). It is a useful taxonomy for situating EDDN: EDDN has a trivial encoding (prototype matrix + class assignment), population size 1, and validation-based evaluation.

### 1.14 Evolved nearest-prototype classifiers (directly relevant prior art)
Kuncheva, L. I. and Bezdek, J. C. (1998). "Nearest prototype classification: clustering, genetic algorithms, or random search?" *IEEE Trans. SMC-C* 28(1): 160-164. https://dblp.org/rec/journals/tsmc/KunchevaB98 **[abstract only]**
Fernandez, F. and Isasi, P. (2004). "Evolutionary Design of Nearest Prototype Classifiers." *Journal of Heuristics* 10(4): 431-454. https://link.springer.com/article/10.1023/B:HEUR.0000034715.70386.5b **[abstract only]**
Cano, J. R., Herrera, F., Lozano, M. (2003). "Using Evolutionary Algorithms as Instance Selection for Data Reduction in KDD: an Experimental Study." *IEEE Trans. Evol. Comput.* 7(6): 561-575. **[citation only]**

Mechanism. GA-based selection/replacement of prototypes for 1-NP classifiers (Kuncheva & Bezdek compare GA vs. random search vs. clustering and ask how to trade accuracy for fewer prototypes); ENPC evolves prototype *sets* with a dynamic number of prototypes and region-based operators (a "fight" operator lets a prototype capture patterns from other regions) without user-set parameters. Evolutionary prototype selection is a 25-year-old sub-field.

vs. EDDN: ED partly (ENPC operators act on prototype "regions", i.e. locally); FC no for ENPC (dynamic count), yes for Kuncheva & Bezdek (fixed subset size); GF yes; CS yes; RB no; FP no; SO yes (ENPC). Any novelty claim for "evolving a nearest-prototype memory" must be made relative to this line.

### 1.15 Continual learning with prototypes and replay budgets
Rebuffi, S.-A., Kolesnikov, A., Sperl, G., Lampert, C. H. (2017). "iCaRL: Incremental Classifier and Representation Learning." *CVPR 2017*. arXiv:1611.07725. **[abstract/snippet only]**
Mensink, T., Verbeek, J., Perronnin, F., Csurka, G. (2013). "Distance-Based Image Classification: Generalizing to New Classes at Near-Zero Cost." *IEEE TPAMI*, DOI 10.1109/TPAMI.2013.83. **[abstract only]**
Zhu, F., Zhang, X.-Y., Wang, C., Yin, F., Liu, C.-L. (2021). "Prototype Augmentation and Self-Supervision for Incremental Learning" (PASS). *CVPR 2021*, pp. 5871-5880. **[abstract only]**
Yu, L. et al. (2020). "Semantic Drift Compensation for Class-Incremental Learning." arXiv:2004.00440. **[snippet only]**
Petit, G. et al. (2023). "FeTrIL: Feature Translation for Exemplar-Free Class-Incremental Learning." *WACV 2023*, pp. 3911-3920. arXiv:2211.13131. **[abstract only]**

Mechanism. iCaRL classifies by nearest-mean-of-exemplars, selects exemplars by herding under a *fixed total budget K*, and learns the representation with distillation + rehearsal. NCM (Mensink) represents each class by its mean and adds classes at near-zero cost. PASS stores one prototype per old class and augments it with Gaussian noise (no exemplars). SDC estimates prototype drift from new-task data and shifts old prototypes accordingly. FeTrIL keeps only class centroids and generates pseudo-features by translation under a frozen extractor. Replay budgets: GEM allocates m = M/T slots per task; Masana et al. evaluate both "fixed memory" (e.g. 2,000 exemplars total, removing old ones) and "growing memory" (e.g. 20 per class); Zhou et al. argue for aligning total memory (exemplars + model parameters) across methods.

vs. EDDN: these are ED no, FC yes (budgeted), GF no (deep backbones), CS no, RB no, FP yes (distillation/prototype preservation), SO no. EDDN's "redistribute slots across classes under a fixed total" is the prototype analogue of fixed-memory exemplar management and should be benchmarked against herding/NCM under the *same* slot count.

### 1.16 CL hyperparameter selection without test or old-task data
De Lange, M. et al. (2021). "A continual learning survey: Defying forgetting in classification tasks." *IEEE TPAMI*, DOI 10.1109/TPAMI.2021.3057446. arXiv:1909.08383. **[fetched]**

Mechanism (Algorithm 1). *Maximal Plasticity Search*: fine-tune a copy on the new task over a learning-rate grid, using a held-out validation split of the *new task only*, giving reference accuracy A*. *Stability Decay*: start the method's forgetting-related hyperparameters at maximum stability; if new-task accuracy A < (1-p) A*, multiply hyperparameters by decay alpha and retry (p = 0.2, alpha = 0.5 in their experiments); decayed values carry forward. The motivation is that tuning on old or future task data "can give overoptimistic results that cannot be reproduced in a true continual learning setting".

vs. EDDN: EDDN's validation-based acceptance must follow this discipline: the validation split used to accept a mutation in task t may contain only data the learner is allowed to hold at time t (current task plus whatever bounded buffer is declared and counted in the memory budget). Using a validation set drawn from *all* classes after class-incremental training would be a protocol violation that reviewers will catch.

---

## 2. Summary table

| Method | Error-driven proposal | Fixed capacity | Gradient-free | Competitive selection | Rollback | Forgetting protection | Structural ops |
|---|---|---|---|---|---|---|---|
| NEAT (2002) | no | no | yes | population | no | no | add node/link |
| Deep GA (2017) | no | yes | yes | truncation | elitism only | no | no |
| Safe Mutations (2018) | no (sensitivity-scaled) | yes | SM-R yes / SM-G output-grad | population | no | no | no |
| OpenAI-ES (2017) | no | yes | yes | none (averaging) | no | no | no |
| Guided ES (2019) | partial (surrogate grad) | yes | partial | none | no | no | no |
| EC "directed mutation" (1999-) | no (history-directed) | yes | yes | yes | no | no | no |
| (1+1)-ES + 1/5 rule | no | yes | yes | 1 candidate | **yes** | no | no |
| Large-Scale Evolution (2017) | no | no | no | tournament | no | no | yes |
| Regularized Evolution (2019) | no | no | no | aging tournament | no | no | yes |
| NASH (2017) | no | no | no | n_neigh | **yes** (keep incumbent) | no | grow only |
| LEMONADE (2019) | no | resource objective | no | Pareto | implicit | no | grow + shrink |
| Splitting SD / Firefly (2019/20) | **yes** (loss gradient) | growth budget | no | greedy Taylor | no | yes (lock) | split/add |
| Cascade-Correlation (1990) | **yes** (residual corr.) | no | no | candidate pool | no | yes (freeze) | add unit |
| Evolved NP classifiers (1998-2004) | partial | K&B yes / ENPC no | yes | yes | no | no | ENPC yes |
| iCaRL / NCM / PASS / FeTrIL | no | budgeted | no | no | no | yes | no |
| **EDDN (proposed)** | yes (misclassified sample) | yes | yes | k candidates on val | yes | claimed | split/merge/replace/redistribute |

---

## 3. Continual-learning metrics to implement

Notation (GEM): after training on task t_i, evaluate on all T tasks; R in R^{T x T}, R_{i,j} = test accuracy on task j after the last sample of task i. b_bar_j = accuracy on task j at random initialization. (Chaudhry: a_{k,j} = accuracy on task j after training incrementally through task k; same object as R_{k,j}.)

**Lopez-Paz & Ranzato (2017), GEM, eqs. 2-4** [fetched]:

- ACC = (1/T) sum_{i=1}^{T} R_{T,i}
- BWT = (1/(T-1)) sum_{i=1}^{T-1} (R_{T,i} - R_{i,i}); "Large negative backward transfer is also known as (catastrophic) forgetting."
- FWT = (1/(T-1)) sum_{i=2}^{T} (R_{i-1,i} - b_bar_i); needs a random-init baseline per task. "It is meaningless to discuss backward transfer for the first task, or forward transfer for the last task."

**Chaudhry, Dokania, Ajanthan, Torr (2018), RWalk, eqs. 3-4** [fetched]:

- Average accuracy A_k = (1/k) sum_{j=1}^{k} a_{k,j}
- Per-task forgetting f_j^k = max_{l in {1..k-1}} a_{l,j} - a_{k,j}, for j < k, f in [-1, 1]; average forgetting F_k = (1/(k-1)) sum_{j=1}^{k-1} f_j^k (lower is better). The max (rather than a_{j,j}) captures forgetting after positive backward transfer; negative f means positive backward transfer.
- Intransigence I_k = a*_k - a_{k,k}, where a*_k is the accuracy on task k of a reference model trained jointly on the union of D_1..D_k (lower is better; negative = positive forward transfer). For EDDN the natural reference is the same prototype memory built with joint access to all classes (e.g. per-class k-means on all data at the same capacity).
- Protocol: *single-head* (class-incremental: predict among all classes seen so far, task id unknown) vs *multi-head* (task id given). Use single-head for class-incremental MNIST; Chaudhry shows multi-head numbers give "an impression that IL problem is solved".

**Diaz-Rodriguez, Lomonaco, Filliat, Maltoni (2018), eqs. 2-7** [fetched] (optional, richer):

- A = sum_{i>=j} R_{i,j} / (N(N+1)/2) (mean of lower triangle incl. diagonal, i.e. accuracy over the whole run)
- BWT = sum_{i=2}^{N} sum_{j=1}^{i-1} (R_{i,j} - R_{j,j}) / (N(N-1)/2); REM = 1 - |min(BWT, 0)|; BWT+ = max(BWT, 0)
- FWT = sum_{i<j} R_{i,j} / (N(N-1)/2)
- MS = min(1, (sum_i Mem(theta_1)/Mem(theta_i)) / N) (model-size efficiency); SSS = 1 - min(1, (sum_i Mem(M_i)/Mem(D)) / N) (sample-storage efficiency); CE = computational efficiency.

**Masana et al. (TPAMI 2022)** [fetched]: average accuracy A_t = (1/t) sum_{i=1}^{t} a_{t,i}, class-frequency weighted when tasks have unequal class counts; they warn that in class-IL the forgetting measure is inflated because "the learner has to perform the more complex task of classifying data in all seen classes", so they report average accuracy as the primary metric. Report both and say why.

**Zhou et al. (2023/2024) survey** [fetched]: align total memory (exemplars + stored model parameters) across methods, and report AUC-A / AUC-L = area under the average-accuracy-vs-memory and last-accuracy-vs-memory curves as memory-agnostic measures. For EDDN this means plotting accuracy against total prototype slots (x dims x bytes) and any validation buffer.

Implementation notes for EDDN: (i) compute the full R matrix after every task; (ii) b_bar from an untrained memory (random prototypes) per seed; (iii) report ACC, BWT, FWT (GEM), F_T and I_T (Chaudhry), plus the mutation acceptance rate = accepted / proposed per task; (iv) 10-30 seeds, mean +- 95% CI, paired tests across seeds.

---

## 4. Novelty assessment (frank)

**Components that already exist, and where.**

1. *Partial prototype update toward a misclassified sample*, `p <- (1-a)p + a x`, is the LVQ family's update (Kohonen; see part 1); nothing in the neuroevolution literature changes that verdict. Calling it a "mutation" does not make it one in the EC sense, since EC mutation is stochastic and undirected by construction (NEAT, Deep GA, Real et al. all sample operators uniformly; Safe Mutations explicitly refuse to use performance information).
2. *Propose-evaluate-keep-or-revert with a single incumbent* is the (1+1)-ES, the oldest ES there is; the "acceptance rate" is Rechenberg's 1/5-rule statistic. NASH (2017) applies exactly this loop to architectures with the incumbent kept as a candidate; Deep GA's elitism with re-evaluation is the population analogue.
3. *Validation-based acceptance of structural changes* is standard in NAS (NASH, Real et al. 2017 fitness = validation accuracy, LEMONADE f_exp = validation error).
4. *Error-directed split of a unit* exists in gradient form: Cascade-Correlation (1990, residual correlation), Splitting Steepest Descent (2019) and Firefly (2020, loss-gradient Taylor selection). EDDN's split is a gradient-free surrogate of these.
5. *Shrink/merge operators* exist in LEMONADE's approximate network morphisms (random site) and, for prototypes, in evolutionary prototype selection/ENPC (1998-2004), which already evolves prototype sets with dynamic counts and local "region" operators.
6. *Fixed-budget prototype memory with per-class allocation* is the exemplar-memory management of iCaRL/herding (fixed K) and the fixed-vs-growing memory protocols in Masana et al.
7. *Locking old parameters for forgetting protection* is Firefly-CL / parameter-isolation; *prototype preservation* is PASS/SDC/FeTrIL.

**What was not found.** No paper was found that (a) uses error attribution to a specific prototype to *choose the mutation site* for split/merge/redistribute in a *gradient-free* classifier, (b) under a *hard fixed total capacity* with cross-class slot redistribution, (c) gated by validation-based accept/rollback, (d) evaluated with CL metrics in a class-incremental protocol. No paper was found using "directed evolution" (protein engineering) as the organizing metaphor for adapting a classifier's memory; the directed-evolution/ML literature runs the other way (ML-guided directed evolution of proteins: Wu et al. PNAS 2019; Emami et al. 2022/23; EVOLVEpro, Science 2025). The metaphor is therefore unclaimed, but a metaphor is not a contribution.

**Is the combination new?** Narrowly, yes: the specific combination (gradient-free + error-attributed structural ops + fixed capacity with redistribution + validation accept/rollback + CL evaluation) does not appear in any single fetched paper. Broadly, every piece has a 5- to 35-year-old precedent, and two of the pilot mechanisms (partial update; replacement) are LVQ and evolutionary prototype selection respectively. The defensible framing is "a gradient-free, budget-constrained, validation-gated approximation of splitting steepest descent / cascade-correlation for prototype memories, with LVQ-style parametric moves," not "a new learning paradigm".

**What reviewers will say.**

- "This is LVQ2.1/GLVQ with a validation check. Compare against LVQ with the same validation check and the same prototype budget." (Required baseline.)
- "Your 'random mutation' control is too weak; compare against (1+1)-ES random perturbation *with the same acceptance test*, and against Firefly/splitting-SD restricted to prototypes." (Isolates the value of error attribution from the value of the accept/reject loop, which on its own will already beat unconstrained random search, as Real et al. 2017's 87.3% vs 94.6% control shows.)
- "Directed mutation already means something else in EC (Hildebrand 1999; Berlik)." (Rename or cite and distinguish.)
- "Acceptance rate is the 1/5-rule statistic; either adapt `a` with it or do not present it as new."
- "Which validation data did acceptance use in the class-incremental runs? If it contained old or future classes beyond the declared buffer, the CL results are invalid (De Lange et al. 2021)."
- "Report memory honestly: prototype slots x dims x bytes + validation buffer, aligned across methods (Zhou et al.); show accuracy vs total memory, not just accuracy."
- "Pilot gains of ~0.4-0.6 points on sklearn Digits over 5 seeds are within noise; 30 seeds, CIs, and paired tests on MNIST/F-MNIST are needed before any claim."

**Where a real contribution could still lie.** (i) A careful empirical answer to whether *error attribution* adds anything over validation-gated random perturbation at equal compute, for a gradient-free prototype memory; (ii) the *redistribution* operator (moving slots between classes under a fixed total, driven by per-class error) has no close precedent found and is naturally suited to class-incremental settings where class difficulty is uneven; (iii) a clean statement of the accept/rollback loop as a (1+1)-ES with 1/5-rule adaptation of `a`, with the CL protocol constraints made explicit. Negative results on (i) would themselves be publishable if the protocol is tight.

---

## 5. Reference list (URLs)

1. Stanley & Miikkulainen (2002). Evolving Neural Networks through Augmenting Topologies. Evol. Comput. 10(2):99-127. https://nn.cs.utexas.edu/pub-view.php?PubID=114
2. Such, Madhavan, Conti, Lehman, Stanley, Clune (2017). Deep Neuroevolution: GAs Are a Competitive Alternative ... arXiv:1712.06567. https://arxiv.org/abs/1712.06567
3. Lehman, Chen, Clune, Stanley (2018). Safe Mutations for Deep and Recurrent Neural Networks through Output Gradients. GECCO '18. https://arxiv.org/abs/1712.06563
4. Salimans, Ho, Chen, Sidor, Sutskever (2017). Evolution Strategies as a Scalable Alternative to RL. arXiv:1703.03864. https://arxiv.org/abs/1703.03864
5. Maheswaranathan, Metz, Tucker, Choi, Sohl-Dickstein (2019). Guided evolutionary strategies. ICML, PMLR 97:4264-4273. https://arxiv.org/abs/1806.10230
6. Hildebrand, Reusch, Fathi (1999). Directed mutation - a new self-adaptation for evolution strategies. IEEE CEC 1999, pp. 1550-1557. https://researchr.org/publication/HildebrandRF99
7. Berlik, S. Directed Evolutionary Algorithms (dissertation, TU Dortmund). https://eldorado.tu-dortmund.de/bitstream/2003/23206/1/DirectedEvolutionaryAlgorithms.pdf
8. Temby, Vamplew, Berry (2005). Accelerating Real-Valued GAs Using Mutation-with-Momentum. AI 2005, pp. 1108-1111. https://link.springer.com/chapter/10.1007/11589990_149
9. Kramer (2023). Enhancing Evolution Strategies with Evolution Path Bias. ESANN 2023. https://www.esann.org/sites/default/files/proceedings/2023/ES2023-15.pdf
10. Auger & Hansen (2013). (1+1)-ES with generalized one-fifth success rule, linear convergence. arXiv:1310.8397. https://arxiv.org/abs/1310.8397
11. Glasmachers (2017). Global Convergence of the (1+1) Evolution Strategy. arXiv:1706.02887. https://arxiv.org/abs/1706.02887
12. Doerr & Doerr (2019). Self-adjusting mutation rates / success-probability control in the (1+1) EA. arXiv:1902.02588. https://arxiv.org/abs/1902.02588
13. Whitley, Gordon, Mathias (1994). Lamarckian Evolution, The Baldwin Effect and Function Optimization. PPSN III, pp. 6-15. https://www.doi.org/10.1007/3-540-58484-6_245
14. Lamarckian Evolution and the Baldwin Effect in Evolutionary Neural Networks (2006). arXiv:cs/0603004. https://arxiv.org/abs/cs/0603004
15. Real, Moore, Selle, Saxena, Suematsu, Tan, Le, Kurakin (2017). Large-Scale Evolution of Image Classifiers. ICML, PMLR 70:2902-2911. https://arxiv.org/abs/1703.01041
16. Real, Aggarwal, Huang, Le (2019). Regularized Evolution for Image Classifier Architecture Search. AAAI 2019. https://arxiv.org/abs/1802.01548
17. Elsken, Metzen, Hutter (2017). Simple and Efficient Architecture Search for CNNs (NASH). arXiv:1711.04528. https://arxiv.org/abs/1711.04528
18. Elsken, Metzen, Hutter (2019). Efficient Multi-objective NAS via Lamarckian Evolution (LEMONADE). ICLR 2019. https://arxiv.org/abs/1804.09081
19. Wu, Liu, Stone, Liu (2020). Firefly Neural Architecture Descent. NeurIPS 2020. https://arxiv.org/abs/2102.08574 ; https://papers.nips.cc/paper/2020/hash/fdbe012e2e11314b96402b32c0df26b7-Abstract.html
20. Liu, Wu, Wang (2019). Splitting steepest descent for growing neural architectures. NeurIPS 2019. (cited via [19])
21. Fahlman & Lebiere (1990). The Cascade-Correlation Learning Architecture. NIPS 2. https://papers.nips.cc/paper/1989/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html
22. Evci, van Merrienboer, Unterthiner, Vladymyrov, Pedregosa (2022). GradMax. ICLR 2022. https://arxiv.org/abs/2201.05125
23. Laveglia & Trentin (2023). Downward-Growing Neural Networks. Entropy 25(5):733. https://doi.org/10.3390/e25050733
24. Liu, Sun, Xue, Zhang, Yen (2020-22). A Survey on Evolutionary Neural Architecture Search. arXiv:2008.10937. https://arxiv.org/abs/2008.10937
25. Kuncheva & Bezdek (1998). Nearest prototype classification: clustering, genetic algorithms, or random search? IEEE Trans. SMC-C 28(1):160-164. https://dblp.org/rec/journals/tsmc/KunchevaB98
26. Fernandez & Isasi (2004). Evolutionary Design of Nearest Prototype Classifiers. J. Heuristics 10(4):431-454. https://link.springer.com/article/10.1023/B:HEUR.0000034715.70386.5b
27. Cano, Herrera, Lozano (2003). Using Evolutionary Algorithms as Instance Selection for Data Reduction in KDD. IEEE TEC 7(6):561-575. (citation via https://sci2s.ugr.es/pr)
28. Lopez-Paz & Ranzato (2017). Gradient Episodic Memory for Continual Learning. NeurIPS 2017. https://arxiv.org/abs/1706.08840
29. Chaudhry, Dokania, Ajanthan, Torr (2018). Riemannian Walk for Incremental Learning: Understanding Forgetting and Intransigence. ECCV 2018. https://arxiv.org/abs/1801.10112
30. Diaz-Rodriguez, Lomonaco, Filliat, Maltoni (2018). Don't forget, there is more than forgetting: new metrics for Continual Learning. arXiv:1810.13166. https://arxiv.org/abs/1810.13166
31. Masana, Liu, Twardowski, Menta, Bagdanov, van de Weijer (2022). Class-incremental learning: survey and performance evaluation on image classification. IEEE TPAMI. https://arxiv.org/abs/2010.15277
32. Zhou et al. (2023/2024). (Deep) Class-Incremental Learning: A Survey. arXiv:2302.03648 (accepted TPAMI per v2). https://arxiv.org/abs/2302.03648
33. De Lange et al. (2021). A continual learning survey: Defying forgetting in classification tasks. IEEE TPAMI. https://arxiv.org/abs/1909.08383
34. Rebuffi, Kolesnikov, Sperl, Lampert (2017). iCaRL. CVPR 2017. https://arxiv.org/abs/1611.07725
35. Mensink, Verbeek, Perronnin, Csurka (2013). Distance-Based Image Classification: Generalizing to New Classes at Near-Zero Cost. IEEE TPAMI. https://hal.archives-ouvertes.fr/hal-00817211
36. Zhu, Zhang, Wang, Yin, Liu (2021). Prototype Augmentation and Self-Supervision for Incremental Learning (PASS). CVPR 2021. https://openaccess.thecvf.com/content/CVPR2021/html/Zhu_Prototype_Augmentation_and_Self-Supervision_for_Incremental_Learning_CVPR_2021_paper.html
37. Yu et al. (2020). Semantic Drift Compensation for Class-Incremental Learning. arXiv:2004.00440. https://arxiv.org/abs/2004.00440
38. Petit et al. (2023). FeTrIL. WACV 2023, pp. 3911-3920. https://arxiv.org/abs/2211.13131
39. Goodfellow, Mirza, Xiao, Courville (& Bengio) (2013). An Empirical Investigation of Catastrophic Forgetting in Gradient-Based Neural Networks. arXiv:1312.6211. https://arxiv.org/abs/1312.6211
40. Wu et al. (2019). Machine learning-assisted directed protein evolution with combinatorial libraries. PNAS. https://www.pnas.org/doi/10.1073/pnas.1901979116 ; Emami et al. (2022/23). Plug & Play Directed Evolution of Proteins with Gradient-based Discrete MCMC. https://arxiv.org/abs/2212.09925 ; EVOLVEpro (2025). Science. https://www.science.org/doi/10.1126/science.adr6006 (directed-evolution-in-ML context only)

Hosts blocked from this sandbox during the review (content taken from abstracts/search snippets instead): ar5iv.labs.arxiv.org, www.mdpi.com, www.ncbi.nlm.nih.gov, en.wikipedia.org, proceedings.mlr.press, core.ac.uk, www.cse.unr.edu.
