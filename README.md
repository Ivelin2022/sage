<p align="center">
  <img src="web_assets/sage_logo.svg" width="340" alt="SAGE">
</p>

<h3 align="center">A weight-free, gradient-free associative memory for AI agents</h3>

<p align="center">
  It runs, it remembers, and it keeps working when the LLM is offline.
</p>

---

> **Honest summary.** SAGE stores knowledge as embedding vectors at fixed slots,
> retrieves by cosine similarity, and writes with local Hebbian updates — **no
> backpropagation, no retraining**. Tested against strong baselines, it **beats
> gradient-trained neural networks on catastrophic forgetting**, but it only shares
> that property with simple non-parametric methods, and a storage-matched
> per-class k-means **beats** it (90.8% vs 86.2% on MNIST). The 3-D "geometry" is a visualization/addressing layer, not the
> computation. This repository is a working system **plus** an honest, baseline-
> anchored study that reports exactly where a geometric memory does and does not
> help.
>
> *This supersedes the earlier "the geometry computes / 0.000% sparsity" framing.
> The current paper is [`papers/SAGE_v25.pdf`](papers/SAGE_v25.pdf) (30 Nov 2026);
> its Appendix A lists every correction.*

## See it work — three case studies

LLM (local, via Ollama) + SAGE as the memory layer. Each is a short screen recording.

| | |
|---|---|
| <img src="web_assets/poster1_assistant.svg" width="380"> | <img src="web_assets/poster2_drone.svg" width="380"> |
| **Personal memory assistant** — remembers across sessions; answers from memory when the LLM is switched off. | **Drone: graceful degradation** — the connection drops mid-mission and the agent keeps going on local memory instead of stopping. Any local store does this; the drone paper v3 shows that in the March tests most fallback decisions were not usable. |
| <img src="web_assets/poster3_continual.svg" width="380"> | |
| **Continual learning** — teach facts live; LLM alone fails, LLM+SAGE answers, nothing forgotten, no retraining. | |

Run them: [`demos/`](demos/) (self-contained — `python demos/demo2_drone.py`).

## What the study found

<p align="center"><img src="web_assets/results_chart_dark.svg" width="680"></p>

| Method (class-incremental MNIST) | final acc % | forgets? |
|---|---|---|
| SGD-MLP (neural) | 19.7 | yes (cliff) |
| Replay (neural + buffer) | 82.9 | partial |
| NCM (1 mean/class) | 79.7 | no |
| **NCM-multi (per-class k-means)** | **90.8** | no |
| **SAGE (per-class)** | **86.2** | no |
| SAGE-grid (3-D geometry) | 18.1 | collapses |

SAGE beats the neural baselines on forgetting; a storage-matched per-class k-means
beats SAGE (McNemar p ≈ 4×10⁻¹³); the coordinate-routing variant collapses,
confirming the geometry is not load-bearing. Relational reasoning by graph
traversal ties plain vector arithmetic, and three follow-up "kill-shots"
(noisy binding, fixed-footprint superposition, relation discovery) each tie or
lose to a standard method. Every number is traceable to a file in
[`results/`](results/); the full log is [`findings.md`](findings.md).

Two later results (September 2026) are reported in v25. First, a **calibration
rule for FHRR binding on learned embeddings**: the best amount of shared component
to keep varies across encoders, but the mean-vector norm at the optimum is nearly
constant (about 0.47), and a sealed, hash-committed prediction recovered the
optimum for new encoders (MAE 0.032 vs 0.28 for the best constant). Second,
**EXP-D2** closes spatial routing: learned positions up to 64-D reach 0.74 recall@10
against 0.89 for matched-budget IVF. Files are in
[`results_substrates/`](results_substrates/), logged in
[`findings_substrates.md`](findings_substrates.md).

## Quickstart

```bash
# 1. Python deps
pip install -r requirements.txt          # numpy, scipy, scikit-learn, matplotlib, torch

# 2. Local LLM + embeddings via Ollama (https://ollama.com)
ollama serve
ollama pull nomic-embed-text
ollama pull mistral                      # or set SAGE_LLM to a model you have

# 3. Run a demo (from the repo root)
python demos/demo2_drone.py              # graceful degradation, ~1 min
python demos/demo3_continual.py          # continual learning, ~1 min
python demos/demo1_assistant.py          # interactive memory assistant
```

## Repository layout

```
core/            gradient-free memory + binding + retrieval primitives
experiments/     the staged study, forgetting benchmark, and the 3 kill-shots
demos/           the three LLM + SAGE case-study demos (self-contained)
results/         JSON + PNG every paper number traces to
results_substrates/  calibration-rule (EXP2, EXP2b) and EXP-D2 result files
results_drone/   March 2026 drone run logs + re-analysis script (drone paper v3)
preregistrations/    pre-registration documents
papers/          v25 main paper and drone v3 (current), June drafts, figures, v2 drafts
web_assets/      logo, charts, case-study posters
findings.md      per-experiment log (the honest record; corrections dated 2026-11-30)
findings_substrates.md  log for EXP2, EXP2b and EXP-D2
cube_core*.py    the original Cartesian-cube implementation (V1-V4)
archive_v1/      superseded v1 paper PDFs (kept for history)
```

> Note: the embedding caches and GloVe/analogy data are not committed (large,
> regenerable). The continual-learning benchmark runs on sklearn/MNIST out of the
> box; the embedding experiments need Ollama + `nomic-embed-text`.

## How it works (positioning)

SAGE is a bounded online associative memory. Its **read** is the modern-Hopfield /
attention operation; its **merge-write** is a hard delta-rule fast-weight update;
its **decay** is palimpsest forgetting. It introduces no new retrieval mechanism —
its value is a transparent, weight-free, gradient-free *instantiation* with
directly inspectable slots, for regimes where backpropagation is unavailable or
undesirable (edge / neuromorphic / streaming).

## Papers

- **Current (v25, 30 Nov 2026):** SAGE: A Gradient-Free Bounded Associative Memory,
  a Calibration Rule for Binding on Learned Embeddings, and a Pre-Registered
  Falsification of Geometric Routing —
  [`papers/SAGE_v25.pdf`](papers/SAGE_v25.pdf). Supersedes v3 and earlier.
- **SAGE: A Weight-Free Bounded Associative Memory** (main, v3, kept for history;
  its claim about modern Hopfield capacity is withdrawn in v25) —
  [`papers/SAGE_v3_main.pdf`](papers/SAGE_v3_main.pdf).
- **Current drone paper (v3, 30 Nov 2026):** Graceful Degradation in Autonomous
  Agents: A Local-Memory Fallback for LLM-Independent Operation, with a
  Re-analysis of the Run Logs —
  [`papers/SAGE_drone_v3.pdf`](papers/SAGE_drone_v3.pdf). The earlier
  "zero defaults" result depended on a bug that let empty memory slots through;
  logs and re-analysis are in [`results_drone/`](results_drone/).
  `papers/SAGE_v3_drone.pdf` is the unpublished June draft it supersedes.

The earlier published v1 papers (DOIs 10.5281/zenodo.19192937 and
10.5281/zenodo.19193273) are superseded.

## Honest-research note

The value of this project is as much the **method** as the system: every claimed
win was tested against its strongest classical baseline, with a multi-angle
code-review process that caught overclaims in **both** directions (false wins *and*
false losses) before they were believed. The result is a clean falsification arc —
a worked example of reporting research straight.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE).
