# SAGE-Evolution: error-driven directed evolution of a bounded prototype memory

A separate experimental implementation that tests whether targeted, selection-gated
mutations of SAGE's memory slots ("Error-Driven Directed Neuroevolution", EDDN) can
improve a bounded, gradient-free associative memory. **Nothing outside this directory
is modified**; the original SAGE code is imported only for the exact reproduction
of its benchmark (`experiments/exp01_original_benchmark.py`).

The scientific report is `docs/REPORT.md`; the literature review is in
`docs/literature/`; every number in the report traces to a CSV/JSON file in
`results/` and a log in `logs/`.

## Layout

```
sage_evolution/            the library
  data.py                  MNIST / Fashion-MNIST / Digits loading, leakage-safe splits, PCA-64
  memory.py                fixed-capacity prototype memory; SAGE-pc write rule (exact port),
                           online per-class k-means, batch k-means, LVQ1, GLVQ
  evolution.py             the EDDN engine: error identification, node attribution,
                           7 mutation operators, (1+lambda) selection with rollback,
                           forgetting protection (buffer constraint or frozen classes)
  metrics.py               accuracy, macro-F1, per-class, ACC/BWT/FWT/forgetting, latency
  stats.py                 bootstrap CIs, paired tests, McNemar
  neural_baselines.py      SGD-MLP and Replay (torch), ported from the SAGE repo
experiments/
  exp01_original_benchmark.py   runs the SAGE repo's forgetting benchmark unchanged
  exp02_pilot_digits.py         reproduces the three reported Digits pilots (5/10/30 seeds)
  exp03_mnist_main.py           offline MNIST / Fashion-MNIST comparison, alpha sweep, capacities
  exp04_mnist_incremental.py    class-incremental protocol (SAGE's) with CL metrics
  exp05_ablations.py            mechanism ablations + budget curves
  exp06_confirm.py              confirmation of the ablation-selected configuration on fresh seeds
  exp07_robustness.py           label noise, feature noise, covariate shift with adaptation
  exp08_cifar_budget.py         CIFAR: accuracy vs mutation budget up to 8000 attempts, GLVQ hybrids
  exp09_pca_dims.py             PCA dimension (16 .. 784/no PCA) x method
  exp10_operators_v2.py         second-generation operators (adaptive pair step, batch pair step)
  exp11_grid_layout.py          SAGE-grid: evolving the 3-D address layout (proj / positions / both)
  (exp04 with SE_ANCHOR=1)      class-incremental protection by prototype anchors (trust region)
  analyze.py                    statistical tables -> results/analysis.md
  make_plots.py                 figures -> results/figures/
  run_queue*.sh                 the sequences used to produce the results (queues 4 and 5: CIFAR)
results/                   CSV (one row per seed x method), JSON summaries, predictions (npz), figures
logs/                      full stdout of every run
```

## Reproduce

```bash
pip install numpy scipy scikit-learn matplotlib pandas statsmodels   # torch only for exp01/exp04 neural baselines
cd sage_evolution
python experiments/exp02_pilot_digits.py
python experiments/exp03_mnist_main.py --seeds 10 --caps 100,200,500
python experiments/exp04_mnist_incremental.py --seeds 10
python experiments/exp05_ablations.py --seeds 10
python experiments/exp06_confirm.py --seeds 30 --cap 100            # --dataset fashion|cifar10|cifar10_rc|cifar100[_rc]
python experiments/exp07_robustness.py --seeds 10
python experiments/analyze.py && python experiments/make_plots.py
```
MNIST and Fashion-MNIST are downloaded from the canonical IDX mirrors into
`data_cache/` on first use (the test set is never used for any selection).
CIFAR-10/100 need the official python tarballs in `data_cache/cifar/`
(`cifar-10-python.tar.gz`, `cifar-100-python.tar.gz` from https://www.cs.toronto.edu/~kriz/;
their SHA-256 is checked before unpickling). Dataset names: `cifar10`, `cifar100`
(PCA-64 of raw pixels) and `cifar10_rc`, `cifar100_rc` (PCA-64 of frozen, label-free
single-layer random-convolution features, built once per dataset and cached).
