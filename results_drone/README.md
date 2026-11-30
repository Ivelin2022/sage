# Drone run logs (March 2026) and their re-analysis

Raw console logs of the eight test runs behind the drone paper (`papers/SAGE_drone_v3.pdf`), recorded on 19-20 March 2026 with the code at https://github.com/Ivelin2022/sage-drone:

| File | Run |
|---|---|
| `out_v1_demo.txt`, `out_v2_demo.txt` | Hybrid runs: LLM on for steps 1-8, off for 9-12 |
| `out_v1_sage_only.txt`, `out_v2_sage_only.txt` | Memory-only runs: LLM off throughout |
| `out_seq_baseline.txt`, `out_seq_positional.txt`, `out_seq_delta.txt`, `out_seq_combined.txt` | Memory-only query-encoding runs (v1) |
| `out_v1_preload.txt`, `out_v2_preload.txt` | Knowledge pre-load, including the 12 seeded observation-action pairs |
| `out_comparison.txt`, `out_seq_comparison.txt` | Summary reports printed by the test script |

The summary reports' "meaningful decisions: 12/12" lines are wrong. The script's counter skips decisions starting with `point_`, but empty slots were logged as `point` plus a space and the index, so nothing was skipped. The same `_`/space mismatch disables the empty-slot filter in `recall_action` (`sage_memory.py`). See section 4 of the paper.

`reanalyse_drone_logs.py` recomputes Tables 2 and 3 of the paper, the seed check and the TF-IDF word-overlap check from these files:

```
python reanalyse_drone_logs.py
```
