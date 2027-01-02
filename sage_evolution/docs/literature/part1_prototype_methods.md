# Literature review, part 1: prototype-based and clustering prior art for EDDN

Scope: Learning Vector Quantization and relatives, Growing Neural Gas and relatives, budgeted/bounded prototype learning and online clustering, Adaptive Resonance Theory, and prototype selection/generation (including evolutionary and hill-climbing variants). Part 2 (separate document) covers neuroevolution / directed-evolution / continual-learning literature proper.

Method of review: web search plus reading of primary sources where the session's network allowed it (arXiv was reachable; papers.nips.cc, sci2s.ugr.es, wikipedia, pubmed, core.ac.uk, several university repositories were not). Where a mechanism detail could only be confirmed from a secondary source or a search snippet, this is stated explicitly as "not verified against the primary text". No citation below was invented; every item appeared in a search result or fetched page with authors, year and venue.

EDDN, as evaluated here: (1) find misclassified training samples; (2) identify the wrong-class winner and the nearest correct-class prototype; (3) propose a mutation: partial update `p_new = (1-a) p_old + a x_err` (a = 0.3), or a structural mutation (split / merge / replace / redistribute slots across classes under a fixed total); (4) score candidates on a held-out validation set; (5) keep beneficial mutations, roll back harmful ones; (6) fixed total capacity; (7) protect earlier classes.

Comparison axes used throughout: **ED** error-driven; **FC** fixed capacity; **GF** gradient-free; **CS** competitive selection among candidate mutations; **RB** reversible / rollback; **FP** forgetting protection; **SO** structural ops (split / merge / redistribute).

---

## 1. Learning Vector Quantization family

### 1.1 LVQ1, OLVQ1, LVQ2.1, LVQ3 (Kohonen)

Primary references: T. Kohonen, "The self-organizing map," *Proceedings of the IEEE* 78(9):1464-1480, 1990 (covers LVQ fine-tuning) [K90]; T. Kohonen, *Self-Organizing Maps*, Springer Series in Information Sciences 30, 1995 (chapter on LVQ) [K95]; Kohonen, Hynninen, Kangas, Laaksonen, Torkkola, *LVQ_PAK: The Learning Vector Quantization Program Package*, TR A30, Helsinki Univ. of Technology, 1996 [LVQPAK]. Update rules quoted from the review of Nova and Estevez (*Neural Computing and Applications*; arXiv:1509.07093, 2015) [NE15], which was read in full.

Mechanism. A fixed, user-chosen number of labelled codebook vectors per class. LVQ1 adapts only the winner `m_c` (nearest prototype to `x`):
`m_c <- m_c + a(t) (x - m_c)` if `class(m_c) = class(x)`, and `m_c <- m_c - a(t) (x - m_c)` otherwise; all other prototypes unchanged. OLVQ1 gives each codebook vector its own learning rate (LVQ_PAK). LVQ2.1 updates two prototypes per step, the nearest correct-class prototype `w+` and the nearest wrong-class prototype `w-` (one of which is the winner), and only if `x` lies in a window around their mid-plane: `w+ <- w+ + e (x - w+)`, `w- <- w- - e (x - w-)`, with `min(d(x,w-)/d(x,w+), d(x,w+)/d(x,w-)) > (1-w)/(1+w)`, `w` typically 0.2-0.3 [NE15, eq. 20-21]. LVQ3 adds a stabilising term that also moves both prototypes toward `x` (scaled by a small epsilon) when both share its class. NE15 states that "the original LVQ algorithm does not have an associated cost function to ensure convergence" and that LVQ1/2.1/3/OLVQ "are based on Hebbian learning, i.e., are heuristic" [NE15, sec. 2.1].

Exact relation to EDDN's formula. `p_new = (1-a) p_old + a x_err` is algebraically identical to `p_old + a (x_err - p_old)`, i.e. the LVQ1 attraction step with a constant learning rate `a`. EDDN applies it to the *nearest correct-class prototype* of a *misclassified* sample. In that situation the winner is wrong-class, so LVQ1 itself would instead repel the wrong-class winner; the EDDN step is therefore precisely the `w+` half of the LVQ2.1 update (attraction of the nearest correct-class prototype), applied only to misclassified points, without the `w-` repulsion and without the window condition. It is also the same arithmetic as MacQueen's sequential k-means step with a constant rate (section 3.3) and as the 2024 CLP update (section 1.4). There is no sense in which the partial-update formula is new.

Axes: ED partial (LVQ1 updates on every sample, attraction or repulsion by label; LVQ2.1 is effectively boundary/error-focused via the window); FC yes (codebook size fixed a priori); GF yes (heuristic, no cost function); CS no; RB no; FP no; SO no.

### 1.2 GLVQ, GRLVQ, GMLVQ

Primary references: A. Sato and K. Yamada, "Generalized Learning Vector Quantization," *NIPS 8* (conference 1995, proceedings 1996), pp. 423-429, https://papers.nips.cc/paper/1113-generalized-learning-vector-quantization [SY96]; B. Hammer and T. Villmann, "Generalized relevance learning vector quantization," *Neural Networks* 15(8-9):1059-1068, 2002, doi:10.1016/S0893-6080(02)00079-5 [HV02]; GMLVQ: P. Schneider, M. Biehl, B. Hammer, "Adaptive relevance matrices in learning vector quantization," *Neural Computation* 21(12), 2009 (bibliographic details not independently confirmed in this session; a 2006 technical report and the 2010 IEEE TNN regularisation follow-up by the same authors were found).

Mechanism. GLVQ minimises `E = sum_i phi(mu(x_i))`, `mu = (d+ - d-)/(d+ + d-)` where `d+`/`d-` are distances to the nearest correct/incorrect prototype, by stochastic gradient descent: `w+ <- w+ + 2 e phi'(mu) [2 d- / (d+ + d-)^2] (x - w+)`, `w- <- w- - 2 e phi'(mu) [2 d+ / (d+ + d-)^2] (x - w-)` [NE15, eq. 22]. `d+ - d-` is the hypothesis margin (Crammer, Gilad-Bachrach, Navot, Tishby, "Margin analysis of the LVQ algorithm," *NIPS 15*, 2002 [CGNT02]). GRLVQ adds per-dimension relevance weights; GMLVQ a full relevance matrix, both learned by gradient descent.

Relation to EDDN. GLVQ's update magnitude is largest for samples near the boundary and for misclassified samples (`mu > 0`), so it is a soft, continuous version of "focus on the errors". It is gradient-based (though not backpropagation through a network). It has a fixed number of prototypes and no acceptance test. Relevant for the SAGE comparison mainly as the strongest standard fixed-capacity LVQ baseline; a reviewer will ask why EDDN is compared to LVQ1 and not GLVQ/GMLVQ.

Axes: ED partial (weighted by margin); FC yes; GF no (SGD on a cost); CS no; RB no; FP no; SO no.

### 1.3 Evolutionary / GA-optimised LVQ

Primary references: J. J. Merelo and A. Prieto, "G-LVQ, a combination of genetic algorithms and LVQ," in *Artificial Neural Nets and Genetic Algorithms*, Springer, 1995, pp. 92-95 [MP95]; Merelo, Prieto, Moran, "Automatic classification of biological particles from electron-microscopy images using conventional and genetic-algorithm optimized learning vector quantization," *Neural Processing Letters*, doi:10.1023/A:1009617113191 [MPM]. Several recent low-tier application papers (e.g. GA-initialised LVQ weights for diabetes or ENT diagnosis) also exist and were found but add nothing mechanistically.

Mechanism. G-LVQ evolves whole LVQ codebooks with a genetic algorithm using a vector fitness of accuracy, net size and distortion, so the number of codebook vectors is itself evolved ("g-lvq can find an optimal network size along with weight combinations that maximize classification accuracy" [MP95 abstract]). Selection is population-level, not per-prototype; fitness is measured on training data; there is no notion of targeting the prototypes responsible for particular errors.

Axes: ED no (global fitness); FC no (size evolved); GF yes; CS yes (population selection); RB implicit (elitism); FP no; SO yes, at the chromosome level (variable-length codebooks).

### 1.4 Dynamic / incremental LVQ: prototype addition and removal

Primary references: R. Poirier and A. Ferrieux, "DVQ: Dynamic Vector Quantization - an incremental LVQ," *ICANN-91*, Espoo, 1991 [PF91] (starts with one reference per class and adds references progressively; the secondary claim that a prototype is added whenever a classification error occurs was not verified against the primary text); M. Grbovic and S. Vucetic, "Learning Vector Quantization with adaptive prototype addition and removal," *IJCNN 2009*, pp. 911-918, doi:10.1109/IJCNN.2009.5178710 [GV09]; Y. Xu, F. Shen, J. Zhao, "An incremental learning vector quantization algorithm for pattern classification," *Neural Computing and Applications* 21:1205-1215, 2012 [XSZ12]; S. Climer and M. Mendenhall, "Dynamic prototype addition in generalized learning vector quantization," *Advances in Self-Organizing Maps and LVQ* (WSOM 2016), doi:10.1007/978-3-319-28518-4_31 [CM16]; E. Hajizada, B. Swaminathan, Y. Sandamirskaya, "Continual learning for autonomous robots: a prototype-based approach," arXiv:2404.00418, 2024 [HSS24] (read in full).

Mechanisms. GV09 adds prototypes "at potentially beneficial locations" and removes "harmful or less useful prototypes", layered on LVQ2.1 / soft LVQ; a summary reports a single upper bound `B` on the total number of prototypes (the exact trigger statistics could not be verified: the Temple-hosted PDF was unreachable). XSZ12 inserts prototypes via an adaptive distance threshold (between-class and within-class insertion) and deletes "useless" prototypes to remove noise. CM16 inserts prototypes chosen to reduce the GLVQ cost over the *set of misclassified samples* (a secondary source describes a "near-mean" insertion at the misclassified sample closest to the mean of the misclassified set). HSS24 (CLP) uses cosine similarity on unit-norm features, the winner update `mu* <- mu* + a Psi x` with `Psi = +1` if correct, `-1` if wrong (eq. 2-3; on normalised vectors the gradient of the dot product is `x`, so this is Hebbian in effect), allocates new prototypes on novelty "on demand" with "only the maximum size of the prototype population, shared among all classes" fixed in advance, and mitigates forgetting by a per-prototype decaying learning rate ("metaplasticity"). No validation-based acceptance, no rollback in any of these.

Relation to EDDN. These methods already contain (i) error-driven insertion (CM16, and per secondary sources PF91), (ii) a shared prototype budget that is redistributed across classes by demand (HSS24; GV09's bound B), and (iii) removal of harmful prototypes (GV09, XSZ12). What they lack is an explicit validation-scored accept/reject step per mutation.

Axes: ED yes (CM16, PF91, HSS24 winner update); FC partial (upper bound only, GV09/HSS24); GF mostly yes (HSS24 is nominally SGD but reduces to a Hebbian step); CS no; RB no; FP partial (HSS24 metaplasticity; none in the others); SO partial (add/remove, no split/merge of existing prototypes).

### 1.5 Decision Surface Mapping

S. Geva and J. Sitte, "Adaptive nearest neighbor pattern classification," *IEEE Trans. Neural Networks* 2(2):318-322, 1991, doi:10.1109/72.80344 [GS91]. DSM is described as "a member of the LVQ family" that "aims at appropriately modelling the class borders ... rather than the underlying probability distribution" (secondary sources). The often-repeated claim that DSM adapts prototypes *only* when a sample is misclassified could not be verified against the primary text here. If true, DSM is the closest classical LVQ variant to EDDN's "only errors drive updates" principle. Axes as LVQ1 except ED yes (conditional on verification).

---

## 2. Growing Neural Gas and relatives

### 2.1 GNG (Fritzke)

B. Fritzke, "A growing neural gas network learns topologies," *NIPS 7*, pp. 625-632 (conference 1994, proceedings 1995) [F95]. Mechanism (from the paper's algorithm as summarised in multiple sources and confirmed by the abstract): each input updates the winner `s1` with rate `eps_b` and its topological neighbours with `eps_n`; the winner accumulates squared error `E_s1 += ||x - w_s1||^2`; edges between `s1` and `s2` are created/refreshed and old edges removed by an age counter; every `lambda` signals, "determine the unit q with the maximum accumulated error" and "insert a new unit r halfway between q and its neighbor f with the largest error variable", decreasing `E_q`, `E_f` by factor `alpha` and setting `E_r = E_q`; all errors decay by `beta`. The model "has no parameters which change over time and is able to continue learning, adding units and connections, until a performance criterion has been met" [F95 abstract].

Relation to EDDN. GNG's insertion rule is the canonical *error-driven structural mutation* (insert where accumulated error is largest, i.e. a split of the highest-error region). EDDN's "split the prototype responsible for errors" is GNG's rule with classification error replacing quantisation error. GNG is unsupervised and unbounded; it has no acceptance test, so insertions are never undone.

Axes: ED yes (quantisation error); FC no; GF yes (Hebbian-style local updates); CS no; RB no; FP no (and GNG-U below explicitly deletes); SO yes (insert), no merge.

### 2.2 GNG-U, GCS, supervised GNG, IGNG, GWR

B. Fritzke, "A self-organizing network that can follow non-stationary distributions," *ICANN 1997*, Springer LNCS, doi:10.1007/BFb0020222 [F97]; B. Fritzke, "Be busy and unique - or be history: the utility criterion for removing units in self-organizing networks," Springer 1999, doi:10.1007/3-540-48238-5_17 [F99]; B. Fritzke, "Growing cell structures - a self-organizing network for unsupervised and supervised learning," *Neural Networks* 7(9):1441-1460, 1994, and "Supervised learning with growing cell structures," *NIPS 6*, pp. 255-262 [F94]; A. Jirayusakul and S. Auwatanamongkol, "A supervised growing neural gas algorithm for cluster analysis," *Int. J. Hybrid Intelligent Systems*, 2007, doi:10.3233/HIS-2007-4205 [JA07]; Y. Prudent and A. Ennaji, "An incremental growing neural gas learns topologies," *IJCNN 2005*, pp. 1211-1216 [PE05]; S. Marsland, J. Shapiro, U. Nehmzow, "A self-organising network that grows when required," *Neural Networks* 15(8):1041-1058, 2002 [MSN02].

Mechanisms. GNG-U attaches a utility variable to each unit (how much error would increase if it were removed) and deletes low-utility units so the network tracks non-stationary inputs; the same criterion can shrink a network to a target size "with near-minimal increase of quantization error" [F99 abstract]. Critiques found in later papers: GNG-U "will completely destroy the old learned prototype patterns" (i.e. it is a forgetting mechanism, the opposite of FP). Supervised GCS/SGNG use class labels: secondary descriptions of SGNG state that each unit tracks a class-error counter and a new unit is inserted near the unit with the highest accumulated *class* error; JA07 combines GNG with LVQ2 and a label-based validity index to choose the number of clusters automatically. IGNG and GWR add nodes only when the best match is below a distance/activity threshold (novelty-driven rather than error-driven), and GWR stops growing when the input space is covered and restarts if the distribution changes.

Relation to EDDN. Supervised GNG is the direct precedent for "insert a prototype where classification errors accumulate". Utility-based deletion (GNG-U) is the precedent for "remove the least useful slot", which is what EDDN's redistribution must do to stay at fixed capacity. None evaluates the insertion against a held-out set or reverts it.

Axes (SGNG/GNG-U): ED yes; FC partial (target size possible via utility pruning, but not the default); GF yes; CS no; RB no; FP no (GNG-U deliberately forgets); SO yes (insert, delete), no merge.

---

## 3. Budgeted / bounded prototype learning and online clustering

### 3.1 Kernel perceptrons on a budget

K. Crammer, J. Kandola, Y. Singer, "Online classification on a budget," *NIPS 16*, 2003 [CKS03]; O. Dekel, S. Shalev-Shwartz, Y. Singer, "The Forgetron: a kernel-based perceptron on a fixed budget," *NIPS 18*, 2005, and *SIAM J. Computing* 37(5):1342-1372, 2007 [DSS07]; F. Orabona, J. Keshet, B. Caputo, "The Projectron: a bounded kernel-based perceptron," *ICML 2008*, and "Bounded kernel-based online learning," *JMLR* 10:2643-2666, 2009 [OKC09].

Mechanism. The hypothesis is a weighted sum of stored examples (support set). Updates occur only on mistakes (perceptron rule), so these are error-driven by construction. When the support set exceeds the budget `B`, CKS03 discards a redundant old example, the Forgetron shrinks weights and removes the oldest example with a proven relative mistake bound, and the Projectron projects the new example onto the span of the existing set instead of adding it.

Relation to EDDN. The key shared property is "mistake-driven update under a hard budget, with a removal policy". The Projectron's "absorb the new information into existing vectors instead of allocating a new slot" is conceptually the same as EDDN's partial update in place of replacement. None of these uses a validation set or rolls back; removal decisions are heuristic (age) or analytic (projection error), not selected among competitors.

Axes: ED yes; FC yes; GF yes (no gradients beyond the perceptron step); CS no; RB no; FP no (oldest-first forgetting); SO partial (remove / merge-by-projection).

### 3.2 Nearest class mean and exemplar management in class-incremental learning

T. Mensink, J. Verbeek, F. Perronnin, G. Csurka, "Distance-based image classification: generalizing to new classes at near zero cost," *IEEE TPAMI* 35(11), 2013, doi:10.1109/TPAMI.2013.83 [MVPC13]; S.-A. Rebuffi, A. Kolesnikov, G. Sperl, C. Lampert, "iCaRL: incremental classifier and representation learning," *CVPR 2017*, arXiv:1611.07725 [RKSL17]; F. Zhu, X.-Y. Zhang, C. Wang, F. Yin, C.-L. Liu, "Prototype augmentation and self-supervision for incremental learning," *CVPR 2021*, pp. 5871-5880 [ZZWYL21]; R. Kemker and C. Kanan, "FearNet: brain-inspired model for incremental learning," *ICLR 2018*, arXiv:1711.10563 [KK18]; T. Hayes and C. Kanan, "Lifelong machine learning with deep streaming linear discriminant analysis," *CVPR Workshops 2020*, arXiv:1909.01520 [HK20].

Mechanisms. NCM classifies by the nearest class mean in a (learned) metric; adding a class is a mean computation. iCaRL keeps a fixed exemplar budget `K`: each class's exemplars are chosen by herding (greedy selection so the exemplar mean tracks the class mean), stored as a priority list, and when a new class arrives each old class's list is truncated to `m = floor(K / #classes)`; classification is nearest-mean-of-exemplars. PASS keeps one prototype per old class and augments it with Gaussian noise in feature space to preserve old decision boundaries without exemplars. FearNet uses generative pseudo-rehearsal rather than stored exemplars. Deep SLDA keeps per-class running means and a shared covariance over frozen features, updated in closed form with no backprop.

Relation to EDDN. iCaRL's `K / #classes` rule is an explicit, non-adaptive "redistribute a fixed memory budget across classes" policy, and herding is a non-error-driven exemplar selection. EDDN's proposal to redistribute slots toward classes that generate errors is an error-driven version of this. None of these performs accept/reject of individual memory edits; forgetting protection comes from the exemplar mean (iCaRL) or prototype augmentation (PASS), both relying on gradient-trained feature extractors (except SLDA).

Axes (iCaRL exemplar memory): ED no; FC yes; GF no (representation by backprop; the memory management itself is gradient-free); CS no; RB no; FP yes (rehearsal); SO partial (uniform redistribution).

### 3.3 Online / sequential / streaming k-means

J. MacQueen, "Some methods for classification and analysis of multivariate observations," *Proc. 5th Berkeley Symposium*, 1967 [M67]; M. Shindler, A. Wong, A. Meyerson, "Fast and accurate k-means for large datasets," *NIPS 24*, 2011 [SWM11].

Mechanism. Sequential k-means assigns each arriving point to its nearest centre and moves that centre: `mu_k <- mu_k + (1/n_k)(x - mu_k)` (decaying rate) or `mu_k <- mu_k + a (x - mu_k)` with a constant rate ("forgetful" variant, exponentially weighting recent points). Streaming k-means (SWM11) builds on online facility location to keep an `O(k log n)`-size summary and then clusters it. Fixed `k`, no labels, no acceptance test.

Relation to EDDN. The constant-rate forgetful update is again exactly `p_new = (1-a) p_old + a x`. Per-class k-means is SAGE's current strongest baseline (90.8% reported), and EDDN's partial update applied to the nearest correct prototype amounts to a supervised, error-gated, sequential k-means step on that class's codebook.

Axes: ED no; FC yes; GF yes; CS no; RB no; FP no; SO no.

### 3.4 Continual Competitive Memory

A. G. Ororbia, "Continual competitive memory: a neural system for online task-free lifelong learning," arXiv:2106.13300, 2021 [O21] (read in full). Hebbian competitive learning over normalised prototypes ("memory slots") with a similarity threshold `rho`: a matching slot is updated by a decaying per-slot rate, otherwise an alarm counter increments and a new task block may be created; the memory `M` is "unbounded in this paper's implementation" and grows only when a distribution shift is detected and long-term recall fails. Forgetting is reduced by block-wise separation of tasks plus a task pointer that gates an MLP (the MLP is trained by backprop). No validation-based acceptance or rollback.

Axes: ED partial (novelty, not misclassification); FC no; GF yes for the memory; CS no; RB no; FP yes (task blocks); SO partial (block creation).

---

## 4. Adaptive Resonance Theory / Fuzzy ARTMAP

G. Carpenter, S. Grossberg, N. Markuzon, J. Reynolds, D. Rosen, "Fuzzy ARTMAP: a neural network architecture for incremental supervised learning of analog multidimensional maps," *IEEE Trans. Neural Networks* 3(5):698-713, 1992 [CGMRR92]; survey: L. E. Brito da Silva, I. Elnabarawy, D. Wunsch II, "A survey of adaptive resonance theory neural network models for engineering applications," arXiv:1905.11437, 2019 [BEW19].

Mechanism. Inputs (complement-coded) are matched to category weight vectors by a fuzzy-AND choice function; resonance requires the match `|I AND w_J| / |I|` to exceed vigilance `rho`; then `w_J <- beta (I AND w_J) + (1-beta) w_J` (fast learning `beta = 1`). If the resonant category predicts the wrong label, *match tracking* "increases the ART vigilance parameter by the minimum amount needed to correct a predictive error" [CGMRR92 abstract], forcing search for a different or new category. Categories are created without bound (category proliferation is the well-known weakness), and committed fast-learn categories are not deleted or reverted in the base model.

Relation to EDDN. Match tracking is a genuinely error-driven structural response: a predictive error triggers the search for, or creation of, a new prototype. The weight update with `beta < 1` is again `(1-beta) w + beta (...)`, a convex partial update. ART has no capacity bound, no competing candidates, and no rollback; its forgetting protection is structural (old categories are never moved far because vigilance limits which inputs may update them), not validated.

Axes: ED yes; FC no; GF yes; CS no (first-fit search, not competitive evaluation); RB no; FP partial (stability via vigilance); SO partial (create only).

---

## 5. Prototype selection and generation for nearest-neighbour classifiers

### 5.1 Classic selection / condensation

P. E. Hart, "The condensed nearest neighbor rule," *IEEE Trans. Information Theory* 14:515-516, 1968 [H68]; D. R. Wilson and T. R. Martinez, "Reduction techniques for instance-based learning algorithms," *Machine Learning* 38:257-286, 2000 [WM00]; surveys: S. Garcia, J. Derrac, J. R. Cano, F. Herrera, "Prototype selection for nearest neighbor classification: taxonomy and empirical study," *IEEE TPAMI* 34(3):417-435, 2012 [GDCH12]; I. Triguero, J. Derrac, S. Garcia, F. Herrera, "A taxonomy and experimental study on prototype generation for nearest neighbor classification," *IEEE TSMC-C* 42(1):86-100, 2012 [TDGH12].

Mechanisms. Hart's CNN adds a training point to the condensed set only when the current set misclassifies it: the oldest error-driven prototype insertion rule in the literature. DROP1-5 remove instances whose removal does not hurt the classification of their "associates" (a training-set accept/reject test per removal). The PG taxonomy [TDGH12] groups generation methods into positioning adjustment (LVQ-like), class relabelling, centroid-based (merging), and space splitting, and also classifies them by whether the search is filter, wrapper or semi-wrapper (i.e. whether training accuracy of the full classifier is used as the selection criterion).

Axes (CNN / DROP): ED yes; FC no; GF yes; CS no; RB partial (DROP: a removal is only committed if accuracy does not fall, but on training data); FP no; SO partial (add/remove).

### 5.2 Merge-based generation with acceptance test: Chang 1974, MCA

C.-L. Chang, "Finding prototypes for nearest neighbor classifiers," *IEEE Trans. Computers* C-23(11):1179-1184, 1974 [C74]; J. C. Bezdek, T. Reichherzer, G. Lim, Y. Attikiouzel, "Multiple-prototype classifier design," *IEEE TSMC-C* 28(1):67-79, 1998 [BRLA98].

Mechanism. Chang starts with every training sample as a prototype and "successively merge[s] any two nearest prototypes of the same class"; the merged prototype is the (weighted) average; "if replacing p and q by p* does not decrease the recognition rate for T, merging is successful", otherwise the merge is rejected and the pair set aside (quotes from secondary descriptions of the paper; the primary PDF was unreachable). MCA restricts merging to same-class pairs and is reported to give the best consistent (zero-resubstitution-error) design on Iris.

Relation to EDDN. This is a *structural merge mutation with an explicit accept/reject test on classification accuracy*, fifty years old. The differences from EDDN are that acceptance is on the training set (resubstitution), the capacity shrinks rather than being fixed, and the merge is not targeted at erroneous prototypes.

Axes: ED no; FC no (shrinking); GF yes; CS no (greedy, one candidate at a time); RB yes (rejected merges are undone); FP no; SO yes (merge).

### 5.3 Random mutation hill climbing and GA prototype selection (fixed budget + accept/reject)

D. B. Skalak, "Prototype and feature selection by sampling and random mutation hill climbing algorithms," *ICML 1994*, pp. 293-301, doi:10.1016/B978-1-55860-335-6.50043-X [S94]; L. I. Kuncheva, "Editing for the k-nearest neighbors rule by a genetic algorithm," *Pattern Recognition Letters* 16(8):809-814, 1995 [K95b]; J. R. Cano, F. Herrera, M. Lozano, "Using evolutionary algorithms as instance selection for data reduction in KDD: an experimental study," *IEEE Trans. Evolutionary Computation* 7(6):561-575, 2003 [CHL03].

Mechanism (RMHC, per secondary descriptions in the Garcia et al. survey; primary PDF unreachable). Choose a subset of a *fixed small number* `s` of training instances as prototypes, encoded as a bit string; at each iteration flip one bit (swap one prototype in/out); "the change is maintained if it offers better accuracy" on the training set; run for a fixed number of iterations. Kuncheva and Cano et al. use GAs (including CHC) over the same bit-string encoding with training-accuracy (plus reduction) fitness; Cano et al. report evolutionary selection beating non-evolutionary methods on both reduction and accuracy.

Relation to EDDN. RMHC is *fixed-capacity, gradient-free, mutation-then-accept/reject hill climbing over a prototype set*, which is structurally the EDDN outer loop (steps 3-6) in the selection rather than generation setting. Differences: the mutation is random rather than targeted at error-causing prototypes, prototypes are restricted to training points, and fitness is training accuracy rather than held-out validation accuracy. Skalak's paper is the single most important citation for any claim about EDDN's accept/reject mechanism.

Axes: ED no (random mutation); FC yes; GF yes; CS partial (one candidate per step in RMHC; population-level in GA variants); RB yes (rejected mutations are undone); FP no; SO no (swap only).

### 5.4 Evolutionary prototype generation: ENPC, IPADE, DE/PSO positioning

F. Fernandez and P. Isasi, "Evolutionary design of nearest prototype classifiers," *Journal of Heuristics* 10(4):431-454, 2004 [FI04]; I. Triguero, S. Garcia, F. Herrera, "IPADE: iterative prototype adjustment for nearest neighbor classification," *IEEE Trans. Neural Networks* 21(12):1984-1990, 2010, doi:10.1109/TNN.2010.2087415 [TGH10]; I. Triguero, S. Garcia, F. Herrera, "Differential evolution for optimizing the positioning of prototypes in nearest neighbor classification," *Pattern Recognition* 44(4):901-916, 2011 [TGH11]; L. Nanni and A. Lumini, "Particle swarm optimization for prototype reduction," *Neurocomputing*, 2009 [NL09]; A. Cervantes, I. Galvan, P. Isasi, "AMPSO: a new particle swarm method for nearest neighborhood classification," *IEEE TSMC-B* 39(5):1082-1091, 2009 [CGI09].

Mechanisms. ENPC evolves a single population of prototypes (one individual = one prototype, Michigan-style) with five operators applied in sequence: *mutation* relabels a prototype to the majority class of its Voronoi region; *reproduction* lets a prototype spawn a new one with probability increasing with region size (a split); *fight* transfers training instances between neighbouring prototypes according to a quality difference; *move* relocates a prototype to the centroid of its region; *die* removes a prototype with probability tied to its quality (reported as `1 - 2 x quality`). Per-prototype quality combines accuracy and coverage of its region; the paper reports that it "needs no initial parameters" and the prototype count is variable. IPADE starts from one prototype per class (centroid), optimises positions with differential evolution, then iteratively "determines which classes need more prototypes" and adds a prototype to that class, repeating the DE adjustment; the widely repeated statement that a new prototype is kept only if training accuracy improves is consistent with the method's description as an "iterative addition process" but was not verified against the primary text in this session (sci2s.ugr.es unreachable). TGH11 and NL09/CGI09 treat prototype coordinates as real-parameter optimisation problems solved by DE or PSO with training-set error as fitness, typically after a selection stage.

Relation to EDDN. ENPC already contains split (reproduction), relabel, move-to-centroid and delete operators with per-prototype quality, i.e. the structural-mutation vocabulary of EDDN, in a gradient-free population. IPADE already contains "add prototypes to the class that needs them, re-optimise, keep if better". The Triguero et al. taxonomy explicitly distinguishes "wrapper" methods that use the classifier's accuracy to drive the search; EDDN is a wrapper method in that sense. What none of these does: (a) use a *held-out validation* set for acceptance (they use training accuracy; the PG literature's standard protocol is 10-fold CV of the final classifier); (b) keep the total prototype count fixed while redistributing across classes; (c) target mutations at the specific prototypes implicated in specific errors (ENPC's quality is regional, IPADE's is class-level); (d) address continual / class-incremental learning or forgetting at all.

Axes (ENPC / IPADE): ED partial (class- or region-level quality, not sample-level); FC no (count evolves); GF yes; CS yes (population / DE); RB partial (elitism; IPADE keep-if-better per secondary sources); FP no; SO yes (ENPC: split, relabel, move, die; IPADE: add).

---

## 6. Summary table

| Method (ref) | Error-driven | Fixed capacity | Gradient-free | Competitive selection of candidates | Reversible / rollback | Forgetting protection | Structural ops |
|---|---|---|---|---|---|---|---|
| LVQ1 / LVQ2.1 / LVQ3 [K90, NE15] | partial (label-gated attract/repel; 2.1 window = boundary) | yes | yes | no | no | no | no |
| GLVQ / GRLVQ / GMLVQ [SY96, HV02] | partial (margin-weighted) | yes | no (SGD on cost) | no | no | no | no |
| G-LVQ (GA over codebooks) [MP95] | no (global fitness) | no (size evolved) | yes | yes (population) | implicit (elitism) | no | yes (variable codebook) |
| Dynamic LVQ: DVQ, GV09, CM16, ILVQ | yes (insert on error / misclassified set) | partial (upper bound B) | yes | no | no | no | partial (add / remove) |
| CLP 2024 [HSS24] | yes (winner update on error; novelty alloc.) | partial (max population shared across classes) | effectively yes | no | no | partial (metaplasticity) | partial (allocate) |
| DSM [GS91] | yes (claimed; unverified) | yes | yes | no | no | no | no |
| GNG [F95] | yes (quantisation error) | no | yes | no | no | no | yes (insert) |
| GNG-U / SGNG [F97, JA07] | yes (class error in SGNG) | partial (utility pruning to target size) | yes | no | no | no (GNG-U forgets by design) | yes (insert, delete) |
| Budgeted perceptrons [CKS03, DSS07, OKC09] | yes (mistake-driven) | yes | yes | no | no | no | partial (remove / project-merge) |
| iCaRL exemplar memory [RKSL17] | no (herding) | yes (K) | memory yes, features no | no | no | yes (rehearsal) | partial (uniform redistribution) |
| NCM / SLDA / PASS / FearNet | no | yes | SLDA yes; others no | no | no | yes (various) | no |
| Sequential / streaming k-means [M67, SWM11] | no | yes | yes | no | no | no | no |
| CCM [O21] | partial (novelty) | no | yes (memory) | no | no | yes (task blocks) | partial (block creation) |
| Fuzzy ARTMAP [CGMRR92] | yes (match tracking) | no | yes | no (first-fit search) | no | partial (vigilance) | partial (create) |
| Hart CNN / DROP [H68, WM00] | yes (insert on error) / partial | no | yes | no | partial (DROP: keep removal only if train acc. holds) | no | partial (add / remove) |
| Chang merge / MCA [C74, BRLA98] | no | no (shrinks) | yes | no (greedy) | yes (reject merge) | no | yes (merge) |
| RMHC prototype selection [S94] | no (random) | yes | yes | partial (one candidate/step) | yes | no | no (swap) |
| GA selection [K95b, CHL03] | no | partial | yes | yes | implicit | no | no |
| ENPC [FI04] | partial (regional quality) | no | yes | yes | partial (elitism) | no | yes (split, relabel, move, die) |
| IPADE / DE / PSO positioning [TGH10, TGH11, NL09, CGI09] | partial (class needing prototypes) | no (grows) | yes | yes (DE/PSO) | partial (keep-if-better; unverified) | no | partial (add) |
| **EDDN (proposed)** | yes (sample-level) | yes | yes | yes (several candidates per error) | yes (validation-scored) | yes (claimed) | yes (split, merge, replace, redistribute) |

---

## 7. Novelty assessment

**Components that are unambiguously in the literature.**

1. The partial-update formula `p_new = (1-a) p_old + a x` is the LVQ1 attraction step, the `w+` half of LVQ2.1, the constant-rate sequential k-means step, the ART weight update with `beta = a`, and CLP's 2024 update. Applying it to the nearest correct-class prototype of a misclassified sample *is* LVQ2.1 without the repulsion and window terms. Pilot experiment 2 (70/30 partial mutation beating replacement) is therefore a re-discovery that LVQ-style moves beat re-seeding, which the PG literature has known since Chang (1974) and the positioning-adjustment family.
2. Error-driven insertion: Hart's CNN (1968), Fuzzy ARTMAP match tracking (1992), DVQ (1991), GNG/SGNG (1995/2007), Climer & Mendenhall (2016).
3. Accept/reject of a structural change based on classifier accuracy: Chang (1974, merge), DROP (2000, removal), Skalak's RMHC (1994, swap under a fixed budget), IPADE (2010, add), and all wrapper-type prototype generation methods in the Triguero et al. taxonomy.
4. Fixed-capacity, gradient-free, mutate-evaluate-keep/revert hill climbing over a prototype set: Skalak (1994). This is the closest single precedent for EDDN's outer loop.
5. Split / merge / relabel / move / delete operators on a prototype population with per-prototype quality, gradient-free: ENPC (2004). Merge with acceptance test: Chang (1974). Utility-based deletion: GNG-U (1997/1999).
6. Redistributing a fixed budget across classes: iCaRL's `K / #classes` (2017, non-adaptive); demand-driven allocation under a shared maximum: Grbovic & Vucetic (2009), CLP (2024).
7. Budgeted, mistake-driven memory with removal policy: Crammer et al. (2003), Forgetron (2005), Projectron (2008).

**What appears not to have been done, in this exact combination** (based on the searches performed; absence of evidence is not proof of absence):

- Acceptance of individual prototype mutations by *held-out validation* accuracy rather than training/resubstitution accuracy. Every wrapper-style PG/PS method found uses training-set fitness; the literature treats validation as a final evaluation protocol, not as the selection signal. This is a real but modest methodological difference, and it has a cost: validation-based acceptance consumes labelled data and the selection itself can overfit the validation set if many candidates are tried (a point reviewers will raise; the experiment plan's "never use test data" rule is necessary but not sufficient).
- Targeting mutations at the *specific pair* (wrong-class winner, nearest correct-class prototype) identified from individual misclassified samples, then evaluating *several competing* candidate mutations for that error and keeping the best. ENPC/IPADE target classes or regions; RMHC mutates at random; LVQ moves deterministically without evaluation.
- Doing the above under a *strictly fixed total capacity* with class-to-class slot redistribution, and in a *class-incremental* protocol with explicit forgetting protection (e.g. rejecting a mutation that lowers validation accuracy on earlier classes). No PS/PG or LVQ paper found addresses catastrophic forgetting; the continual-learning prototype papers found (iCaRL, PASS, CLP, CCM) do not use validation-gated mutation acceptance.

**What reviewers would most likely say.**

- "This is LVQ2.1 / hill-climbing LVQ with a validation-set acceptance test; cite Kohonen, Sato & Yamada, Skalak, Chang, Fernandez & Isasi, Triguero et al. and compare against GLVQ/GMLVQ and IPADE, not only LVQ1 and k-means." The SAGE-specific framing (associative memory, 3-D addressing) does not change the mathematics of the classifier, which is a cosine nearest-prototype rule.
- "Directed evolution" terminology is marketing unless there is a population with inheritance and recombination; a single-lineage mutate/evaluate/accept loop is stochastic hill climbing (Skalak) or a (1+lambda) evolution strategy. The paper should name it as such.
- The accept/reject step multiplies compute by the number of candidates times the validation-set size per error; the budget comparison in the experiment plan (data access, compute, memory including the validation buffer) is essential, and the validation set is effectively extra memory that NCM/k-means baselines are not given.
- Expected effect sizes are small (the Digits pilot reports +0.4 to +0.6 points over k-means with 5 runs and no confidence intervals); on MNIST with a fixed-feature cosine prototype classifier the ceiling is low (SAGE 86.2% vs. per-class k-means 90.8% per the repository). Reviewers will want 30 seeds, CIs, and a demonstration that the gain is not explained by simply running LVQ2.1/GLVQ for the same number of updates.
- Positive framing that *could* survive review: an empirical study of validation-gated, error-targeted prototype mutation operators (partial move, split, merge, redistribute) under a hard capacity budget in class-incremental learning, with ablations isolating (i) targeting vs. random, (ii) validation-gated acceptance vs. none, (iii) rollback vs. none, (iv) fixed-capacity redistribution vs. fixed per-class allocation, and with GLVQ, LVQ2.1, IPADE-style iterative addition and iCaRL-style budget splitting as baselines. The contribution would be the controlled comparison and the continual-learning result, not a new algorithm.

**Bottom line.** None of EDDN's individual mechanisms is new; the partial-update formula in particular is LVQ. The specific combination (sample-level error targeting, several competing candidates, validation-gated acceptance with rollback, fixed total capacity with redistribution, class-incremental setting) was not found as a whole in the prototype-method literature, but its closest relatives (Skalak 1994; Chang 1974; ENPC 2004; IPADE 2010; Grbovic & Vucetic 2009; CLP 2024) are close enough that any novelty claim must be narrow, explicitly enumerated against those works, and backed by ablations that show each added component matters.

---

## 8. References (with URLs as found)

- [BEW19] Brito da Silva, Elnabarawy, Wunsch II (2019). A survey of adaptive resonance theory neural network models for engineering applications. arXiv:1905.11437. https://arxiv.org/abs/1905.11437
- [BRLA98] Bezdek, Reichherzer, Lim, Attikiouzel (1998). Multiple-prototype classifier design. IEEE TSMC-C 28(1):67-79. https://researchportal.murdoch.edu.au/esploro/outputs/journalArticle/Multiple-prototype-classifier-design/991005540632407891
- [C74] Chang (1974). Finding prototypes for nearest neighbor classifiers. IEEE Trans. Computers C-23(11):1179-1184. https://research.ibm.com/publications/finding-prototypes-for-nearest-neighbor-classifiers
- [CGI09] Cervantes, Galvan, Isasi (2009). AMPSO: a new particle swarm method for nearest neighborhood classification. IEEE TSMC-B 39(5):1082-1091. https://e-archivo.uc3m.es/bitstream/10016/4326/1/ampso_galvan_IEEE_2009.pdf
- [CGMRR92] Carpenter, Grossberg, Markuzon, Reynolds, Rosen (1992). Fuzzy ARTMAP: a neural network architecture for incremental supervised learning of analog multidimensional maps. IEEE Trans. Neural Networks 3(5):698-713. https://open.bu.edu/items/f04eeac2-577c-4309-bf3d-720170e856eb
- [CGNT02] Crammer, Gilad-Bachrach, Navot, Tishby (2002). Margin analysis of the LVQ algorithm. NIPS 15. https://proceedings.neurips.cc/paper/2002/hash/bbaa9d6a1445eac881750bea6053f564-Abstract.html
- [CHL03] Cano, Herrera, Lozano (2003). Using evolutionary algorithms as instance selection for data reduction in KDD: an experimental study. IEEE Trans. Evolutionary Computation 7(6):561-575. https://dblp.org/rec/journals/tec/CanoHL03
- [CKS03] Crammer, Kandola, Singer (2003). Online classification on a budget. NIPS 16. https://proceedings.neurips.cc/paper/2003/hash/1a68e5f4ade56ed1d4bf273e55510750-Abstract.html
- [CM16] Climer, Mendenhall (2016). Dynamic prototype addition in generalized learning vector quantization. Advances in Self-Organizing Maps and LVQ (WSOM). https://link.springer.com/chapter/10.1007/978-3-319-28518-4_31
- [DSS07] Dekel, Shalev-Shwartz, Singer (2005/2007). The Forgetron: a kernel-based perceptron on a (fixed) budget. NIPS 18; SIAM J. Computing 37(5):1342-1372. https://proceedings.neurips.cc/paper/2005/hash/c0f971d8cd24364f2029fcb9ac7b71f5-Abstract.html ; https://home.ttic.edu/~shai/papers/DekelShSi07.pdf
- [F94] Fritzke (1994). Growing cell structures - a self-organizing network for unsupervised and supervised learning. Neural Networks 7(9):1441-1460; and Supervised learning with growing cell structures, NIPS 6:255-262. https://www.semanticscholar.org/paper/ddfcf42cf972a652cf5951f32c8de2389a9c7947
- [F95] Fritzke (1995). A growing neural gas network learns topologies. NIPS 7:625-632. https://proceedings.neurips.cc/paper/1994/file/d56b9fc4b0f1be8871f5e1c40c0067e7-Paper.pdf
- [F97] Fritzke (1997). A self-organizing network that can follow non-stationary distributions. ICANN 1997, Springer. https://unpaywall.org/10.1007%2FBFB0020222
- [F99] Fritzke (1999). Be busy and unique - or be history: the utility criterion for removing units in self-organizing networks. Springer. https://unpaywall.org/10.1007%2F3-540-48238-5_17
- [FI04] Fernandez, Isasi (2004). Evolutionary design of nearest prototype classifiers. Journal of Heuristics 10:431-454. https://e-archivo.uc3m.es/rest/api/core/bitstreams/e9126c21-a531-4778-9aea-b8716f68dccb/content
- [GDCH12] Garcia, Derrac, Cano, Herrera (2012). Prototype selection for nearest neighbor classification: taxonomy and empirical study. IEEE TPAMI 34(3):417-435. https://ieeexplore.ieee.org/document/6136515 ; complementary material https://sci2s.ugr.es/pstax/
- [GS91] Geva, Sitte (1991). Adaptive nearest neighbor pattern classification. IEEE Trans. Neural Networks 2(2):318-322. https://dl.acm.org/doi/abs/10.1109/72.80344
- [GV09] Grbovic, Vucetic (2009). Learning vector quantization with adaptive prototype addition and removal. IJCNN 2009:911-918. https://www.dabi.temple.edu/external/vucetic/documents/grbovic09ijcnn.pdf
- [H68] Hart (1968). The condensed nearest neighbor rule. IEEE Trans. Information Theory 14:515-516. https://modeldb.science/citations/71016
- [HK20] Hayes, Kanan (2020). Lifelong machine learning with deep streaming linear discriminant analysis. CVPR Workshops. https://arxiv.org/abs/1909.01520
- [HSS24] Hajizada, Swaminathan, Sandamirskaya (2024). Continual learning for autonomous robots: a prototype-based approach. arXiv:2404.00418. https://arxiv.org/abs/2404.00418
- [HV02] Hammer, Villmann (2002). Generalized relevance learning vector quantization. Neural Networks 15(8-9):1059-1068. https://doi.org/10.1016/S0893-6080(02)00079-5
- [JA07] Jirayusakul, Auwatanamongkol (2007). A supervised growing neural gas algorithm for cluster analysis. Int. J. Hybrid Intelligent Systems. https://content.iospress.com/articles/international-journal-of-hybrid-intelligent-systems/his00045
- [K90] Kohonen (1990). The self-organizing map. Proceedings of the IEEE 78(9):1464-1480. https://scilit.net/publications/7ec67adf05ad38f7c568315be0d4a545
- [K95] Kohonen (1995). Self-Organizing Maps. Springer Series in Information Sciences 30. https://link.springer.com/doi/10.1007/978-3-642-97610-0
- [K95b] Kuncheva (1995). Editing for the k-nearest neighbors rule by a genetic algorithm. Pattern Recognition Letters 16(8):809-814. https://sci2s.ugr.es/sites/default/files/files/TematicWebSites/pr/1995-Kuncheva-PRL.pdf
- [KK18] Kemker, Kanan (2018). FearNet: brain-inspired model for incremental learning. ICLR 2018. https://arxiv.org/abs/1711.10563
- [LVQPAK] Kohonen, Hynninen, Kangas, Laaksonen, Torkkola (1996). LVQ_PAK: the learning vector quantization program package. TR A30, Helsinki Univ. of Technology. https://www.cis.hut.fi/research/som_lvq_pak.shtml ; doc text https://www.stats.ox.ac.uk/pub/neural/lvq_doc.txt
- [M67] MacQueen (1967). Some methods for classification and analysis of multivariate observations. Proc. 5th Berkeley Symp. (sequential k-means; described e.g. at https://www.cs.princeton.edu/courses/archive/fall08/cos436/Duda/C/sk_means.htm)
- [MP95] Merelo, Prieto (1995). G-LVQ, a combination of genetic algorithms and LVQ. Artificial Neural Nets and Genetic Algorithms, Springer, pp. 92-95. https://link.springer.com/chapter/10.1007/978-3-7091-7535-4_26
- [MPM] Merelo, Prieto, Moran. Automatic classification of biological particles from electron-microscopy images using conventional and genetic-algorithm optimized learning vector quantization. Neural Processing Letters. https://link.springer.com/article/10.1023/A:1009617113191
- [MSN02] Marsland, Shapiro, Nehmzow (2002). A self-organising network that grows when required. Neural Networks 15(8):1041-1058. https://vision.unipv.it/AI/aa2013-2014/A%20self-organising%20network%20that%20grows%20when%20required.pdf
- [MVPC13] Mensink, Verbeek, Perronnin, Csurka (2013). Distance-based image classification: generalizing to new classes at near zero cost. IEEE TPAMI 35(11). https://hal.archives-ouvertes.fr/hal-00817211
- [NE15] Nova, Estevez (2015). A review of learning vector quantization classifiers. Neural Computing and Applications; arXiv:1509.07093. https://arxiv.org/abs/1509.07093
- [NL09] Nanni, Lumini (2009). Particle swarm optimization for prototype reduction. Neurocomputing. https://cris.unibo.it/handle/11585/69113
- [O21] Ororbia (2021). Continual competitive memory: a neural system for online task-free lifelong learning. arXiv:2106.13300. https://arxiv.org/abs/2106.13300
- [OKC09] Orabona, Keshet, Caputo (2008/2009). The Projectron: a bounded kernel-based perceptron. ICML 2008; Bounded kernel-based online learning, JMLR 10:2643-2666. https://jmlr.org/papers/v10/orabona09a.html
- [PE05] Prudent, Ennaji (2005). An incremental growing neural gas learns topologies. IJCNN 2005:1211-1216. https://www.esann.org/sites/default/files/proceedings/legacy/es2005-115.pdf (ESANN version)
- [PF91] Poirier, Ferrieux (1991). DVQ: dynamic vector quantization - an incremental LVQ. ICANN-91. https://www.sciencedirect.com/science/chapter/edited-volume/abs/pii/B9780444891785500828
- [RKSL17] Rebuffi, Kolesnikov, Sperl, Lampert (2017). iCaRL: incremental classifier and representation learning. CVPR 2017. https://arxiv.org/abs/1611.07725
- [S94] Skalak (1994). Prototype and feature selection by sampling and random mutation hill climbing algorithms. ICML 1994:293-301. https://dblp.org/rec/conf/icml/Skalak94 ; https://sci2s.ugr.es/keel/pdf/algorithm/congreso/skalak1994.pdf
- [SWM11] Shindler, Wong, Meyerson (2011). Fast and accurate k-means for large datasets. NIPS 24. https://proceedings.neurips.cc/paper/2011/hash/52c670999cdef4b09eb656850da777c4-Abstract.html
- [SY96] Sato, Yamada (1996). Generalized learning vector quantization. NIPS 8:423-429. https://papers.nips.cc/paper/1113-generalized-learning-vector-quantization
- [TDGH12] Triguero, Derrac, Garcia, Herrera (2012). A taxonomy and experimental study on prototype generation for nearest neighbor classification. IEEE TSMC-C 42(1):86-100. https://digibug.ugr.es/handle/10481/100927 ; complementary material https://sci2s.ugr.es/pgtax/
- [TGH10] Triguero, Garcia, Herrera (2010). IPADE: iterative prototype adjustment for nearest neighbor classification. IEEE Trans. Neural Networks 21(12):1984-1990. https://doi.org/10.1109/tnn.2010.2087415
- [TGH11] Triguero, Garcia, Herrera (2011). Differential evolution for optimizing the positioning of prototypes in nearest neighbor classification. Pattern Recognition 44(4):901-916. https://ui.adsabs.harvard.edu/abs/2011PatRe..44..901T/abstract
- [WM00] Wilson, Martinez (2000). Reduction techniques for instance-based learning algorithms. Machine Learning 38:257-286. https://link.springer.com/article/10.1023/a:1007626913721
- [XSZ12] Xu, Shen, Zhao (2012). An incremental learning vector quantization algorithm for pattern classification. Neural Computing and Applications 21:1205-1215. https://link.springer.com/article/10.1007/s00521-010-0511-4
- [ZZWYL21] Zhu, Zhang, Wang, Yin, Liu (2021). Prototype augmentation and self-supervision for incremental learning. CVPR 2021:5871-5880. https://openaccess.thecvf.com/content/CVPR2021/html/Zhu_Prototype_Augmentation_and_Self-Supervision_for_Incremental_Learning_CVPR_2021_paper.html

Unverified-detail log (items stated from secondary sources only, because the primary host was unreachable from this session): Chang 1974 acceptance wording; Skalak 1994 acceptance rule ("better" vs "not worse"); IPADE keep-if-better rule; DSM error-only update; DVQ add-on-error rule; Grbovic & Vucetic trigger statistics and bound B; GMLVQ 2009 bibliographic details; SGNG class-error insertion (from astrophysics application papers, not JA07 itself).
