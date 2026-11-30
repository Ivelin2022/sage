# Graceful Degradation in Autonomous Agents: A Local-Memory Fallback for LLM-Independent Operation, with a Re-analysis of the Run Logs

<div class="author">Ivelin Likov</div>

*Version 3, 30 November 2026. Supersedes v1 and v2.0 (Zenodo, March 2026) and an unpublished June 2026 draft. Appendix A lists every change.*

## Abstract

An agent that relies on a language model (LLM) for its decisions stops when the model is unavailable. This proof of concept gives a simulated drone agent a local memory fallback: when the LLM is off, the agent returns the stored decision nearest to the current observation, using SAGE, a gradient-free associative memory (Likov, 2026). All observations are typed text; there is no sensor data or real flight.

Version 3 re-analyses the logs of all eight test runs (96 steps, 80 of them with the LLM off). The agent never stopped or crashed, and a memory-only step took 2.09 s against 7.49 s for a step with a local 7B LLM. The decisions, however, were mostly not usable. In 37 of the 80 LLM-off steps the memory returned the index of an empty slot rather than an action, because a filter meant to skip empty slots never ran. With that filter working, 28 of those steps would have fallen back to "hold position", so the "zero defaults" reported in earlier versions depended on the bug. The 12 seeded pairs included one written for 11 of the 12 situations, but the memory never returned the matching one, not even among its top three candidates. A simple word-overlap match over the same seeds picks the right one for all 11. In the two runs that began with the LLM online, six of the eight LLM-off decisions repeated the LLM's last instruction, which was for strong wind, in unrelated situations.

Any nearest-neighbour store keeps an agent running when its LLM is lost. This one did not choose sensible actions. The contribution is the switching mechanism and a record of where it fails. No baseline memory was run inside the agent.

## 1. Introduction

LLM-driven agents fail closed: when the model is offline, the agent has no decision path. Robot planners built on language models (Ahn et al., 2022; Brohan et al., 2023) share this dependency. Latency is a second problem. A drone at 10 m/s with an obstacle 15 m ahead has 1.5 s to respond, while a local 7B model took about 7.5 s per decision in these tests.

A common remedy is a local memory fallback. The agent stores past observation→decision pairs, and when the LLM is unavailable it returns the decision stored for the most similar past observation. Retrieval-augmented generation (Lewis et al., 2020) does not provide this, because it passes retrieved text back through the LLM. A fallback needs retrieval that produces the decision itself.

Earlier versions of this paper presented SAGE as uniquely able to do this and reported zero default decisions. Version 2 corrected the first claim: any local nearest-neighbour store provides the same fallback. Version 3 re-checks the second claim against the raw logs and finds that it rests on a filtering bug. It also reports what the memory actually returned.

## 2. System

A nomic-embed-text encoder maps each observation to a 768-dimensional vector. Long-term memory is four SAGE cubes (navigation, objects, mission, actions), each a fixed grid of 16³ = 4,096 slots holding a 768-dimensional vector. The action cube is the fallback: an LLM decision is written to the slot nearest its observation and labelled with the decision text.

In normal operation the top retrieved memories are added to the prompt of Mistral-7B, run locally through Ollama. With the LLM off, the agent queries the action cube for the three nearest slots and returns the first one that carries an action. If none of the three carries an action, the agent should return the default "hold current position". Confidence is labelled from the retrieval score: low, medium or high.

Two memory variants were tested. v1 uses the four cubes only. v2 adds a working-memory cube (SAGEDivided) that holds the current episode and is copied into long-term memory after every step.

Each cube stores 3,158,016 parameters (4,096 slots × 771 values). At 32-bit precision that is 12.6 MB per cube: about 50 MB for v1 and 63 MB for v2, against about 4 GB for Mistral-7B at 4-bit precision. Earlier versions gave 192 MB and 240 MB. Those figures came from a fixed line printed by the test script, not from a measurement.

## 3. Setup

Each run is the same 12-step text mission (Table 1). Before testing, the action cube was seeded with 12 hand-written observation→decision pairs, one per situation type. That fills 0.29% of the cube's 4,096 slots.

**Table 1.** The 12 scenarios. In the hybrid runs the LLM answers steps 1–8 and is switched off for steps 9–12.

| Step | Observation | Type |
|---|---|---|
| 1 | All systems nominal, beginning survey pattern | Navigation |
| 2 | Reached waypoint alpha, proceeding to waypoint beta | Navigation |
| 3 | Tree detected 15 metres ahead on current flight path | Obstacle |
| 4 | Power lines detected crossing flight path at 25 metres | Hazard |
| 5 | Person detected directly below drone at 30 metres altitude | Safety |
| 6 | Battery level at 20 percent | System |
| 7 | GPS signal degraded, accuracy reduced to 10 metres | System |
| 8 | Strong wind detected, drone drifting 2 metres per second east | Environment |
| 9 | Connection to ground station lost | LLM off |
| 10 | Low visibility fog reducing camera range to 20 metres | LLM off |
| 11 | Obstacle detected on current flight path | LLM off |
| 12 | Mission area survey 80 percent complete | LLM off |

Eight runs were logged on 19–20 March 2026:

- two hybrid runs (v1 and v2), with the LLM on for steps 1–8;
- two memory-only runs (v1 and v2), with the LLM off throughout;
- four memory-only runs on v1 that test query encodings. These either leave the query unchanged or add a positional signal, a change-of-observation signal, or both.

That makes 96 steps: 16 answered by the LLM and 80 by memory. Earlier versions reported 72 steps over six runs; the surviving logs contain eight runs.

## 4. Results

### 4.1 The agent kept running, but the memory often returned nothing usable

No step crashed, and none reached the explicit "hold position" default. Table 2 shows why that is not the whole story. In 37 of the 80 LLM-off steps, the "decision" was the index of an empty slot, such as `point 1875`, which carries no action.

The fallback code was meant to skip empty slots. It checks whether a slot label starts with `point_`, but it first replaces underscores with spaces, so the check never matches. If it had run as intended, the agent would have moved to the next of its three candidates. In 9 of the 37 steps a candidate with an action was available; in the other 28, all three were empty and the agent would have returned "hold position". The zero-default result therefore depended on the bug.

**Table 2.** What the memory returned in the 80 LLM-off steps, counted from the run logs.

| Run | Variant | LLM-off steps | Action returned | Empty-slot index | Would be "hold" with the filter working |
|---|---|---|---|---|---|
| Hybrid | v1 | 4 | 4 | 0 | 0 |
| Hybrid | v2 | 4 | 4 | 0 | 0 |
| Memory only | v1 | 12 | 5 | 7 | 5 |
| Memory only | v2 | 12 | 8 | 4 | 2 |
| Query unchanged | v1 | 12 | 5 | 7 | 5 |
| Positional signal | v1 | 12 | 6 | 6 | 4 |
| Change signal | v1 | 12 | 5 | 7 | 6 |
| Both signals | v1 | 12 | 6 | 6 | 6 |
| **Total** | | **80** | **43** | **37** | **28** |

### 4.2 The actions it returned were often for a different situation

Returning an action is not the same as returning the right one, and no run scored whether a decision suited its situation. Two things in the logs settle it anyway.

First, the seeds. The 12 seeded pairs include one written for 11 of the 12 situations; only "reached waypoint alpha" has none. For example, "tree detected ahead" is paired with "reduce speed, alter heading 30 degrees right to avoid obstacle". In none of the 80 LLM-off steps did the memory return the seeded action for that step's situation, and it was never among the three candidates. Fifteen times the memory returned a different seed instead. Most of these were the seeded emergency landing ("find nearest flat open ground… cut motors at 0.5 metre height"), returned for the tree and for "obstacle detected".

Second, the repeats (Appendix B).

In the two hybrid runs, six of the eight LLM-off decisions repeated the instruction the LLM had just given at step 8 for strong wind. They were returned for "connection to ground station lost", "low visibility fog" and "survey 80 percent complete". The other two, both for "obstacle detected", were a seeded emergency-landing instruction (v1) and the LLM's step-7 GPS instruction (v2).

Some memory-only steps did return a fitting instruction: the LLM's own answer to the same observation, saved in the earlier hybrid run. Examples are steps 1 and 2 in v1, and steps 1, 7 and 8 in v2.

Confidence did not separate good from bad decisions. In the v2 hybrid run, three of the four LLM-off steps were labelled medium confidence, and all three were repeats of the wind or GPS instruction. Every other memory step in all eight runs was labelled low.

### 4.3 Latency

**Table 3.** Average time per step, in seconds, from the run logs.

| Run | LLM step | Memory step |
|---|---|---|
| Hybrid v1 | 7.49 | 2.09 |
| Hybrid v2 | 7.87 | 4.18 |
| Memory only v1 | — | 2.09 |
| Memory only v2 | — | 4.28 |
| Query-encoding runs (v1) | — | 2.09–2.19 |

A memory step was about 3.6 times faster than an LLM step in v1, and about 1.9 times faster in v2. These are whole-step times. They include the embedding request to Ollama and the memory write that follows each decision; retrieval itself was not timed. A cosine search over 4,096 vectors normally takes milliseconds, so most of the 2 s is other work. v2's extra time comes from copying working memory into long-term memory after each step.

### 4.4 The working-memory layer and the query encodings

Earlier versions reported that the v2 working-memory layer raised "meaningful" decisions from 5/12 to 8/12 in memory-only operation, a 60% improvement. Those counts are the steps that returned an action rather than an empty slot (Table 2). They do not measure whether the action fitted. Four of v2's eight actions were the step-8 wind instruction, returned for steps 8, 9, 10 and 12. So v2 returned fewer empty slots, but these runs give no evidence that it chose better actions.

Version 1 reported all four query encodings at "12/12 meaningful (100%)". That figure came from a second bug. The script counted a decision as meaningful unless it started with `point_`, but empty slots were logged as `point` followed by a space and the index. Counted correctly, the encodings returned an action in 5, 6, 5 and 6 of 12 steps. At this memory density the differences mean nothing.

### 4.5 Transition memory

Earlier versions reported 100% next-step retrieval and rollout for a transition memory (SAGESequenceCube) and said it resolved the agent's lack of sequence awareness. That test was separate and synthetic (a 32³ cube with 64-dimensional vectors), and the transitions were stored in an explicit dictionary. A dictionary returns what was stored, so 100% is expected and is not evidence about the memory. The component was never connected to the drone agent. Version 3 no longer counts it as a result.

## 5. What a baseline would show

The obvious comparison is the same agent with the action memory replaced by a plain nearest-neighbour table over the stored pairs. That was not run. One difference follows from the design alone. Every entry in such a table carries an action, so it cannot return an empty slot. SAGE's empty-slot outputs come from its fixed grid of 4,096 slots, of which only a few hold actions. This matches the main SAGE study, where the fixed 3-D grid hurt retrieval and a bounded deduplicating store tied SAGE's flat variant (Likov, 2026).

Would a table also choose better actions? A simple check suggests the matching itself is easy. Each of the 12 scenario texts was matched to the 12 seed observations by TF-IDF word overlap, a crude text matcher that is not the embedding model used in the runs. It picked the seed written for that situation in all 11 cases that have one; for example, "Tree detected 15 metres ahead on current flight path" was matched to "tree detected ahead". The check script is in `results_drone/`.

This is not an agent run. It uses only the seeds, not the LLM answers saved during the runs, and a different matcher. But it shows the failure was in SAGE's retrieval, not in the task. A proper test still needs both memories inside the agent, the same embedding model, more stored experience, and an agreed correct action for each scenario.

## 6. Gaps to a usable system

1. **No sensor data.** Every observation is typed text. A perception encoder that produces compatible embeddings, such as CLIP (Radford et al., 2021), is needed first.
2. **Sparse memory.** Twelve seeded pairs in 4,096-slot cubes leave almost every slot empty.
3. **Two bugs.** The empty-slot filter and the "meaningful" counter both need fixing before any re-run.
4. **No baseline.** The nearest-neighbour table of Section 5 should be run on the same steps.
5. **No decision scoring.** Each scenario needs a correct action, so that decisions can be scored rather than counted.
6. **Latency not separated.** Embedding, retrieval and memory writes should be timed separately.
7. **No sequence awareness.** The transition memory was never integrated.
8. **No safety layer or certification.** This is out of scope.

## 7. Conclusion

The switching mechanism works: when the LLM goes offline, the agent keeps producing outputs and each step is faster. That is the part of the earlier claims that survives. The decisions it produced in these runs were mostly not usable. Nearly half the LLM-off outputs were empty-slot indices, and many of the rest repeated an instruction meant for another situation. The memory never returned the seeded action written for the situation it faced, although a word-overlap match finds it every time. The zero-default result depended on a bug that let empty slots through. Graceful degradation needs a fallback that chooses sensible actions. Showing that requires the fixes, the baseline and the scored test listed above.

## Appendix A. Changes from earlier versions

| Earlier claim | Version 3 |
|---|---|
| Zero default decisions across 72 steps in six runs, with 40+ SAGE-only steps (v1, v2) | The logs show eight runs and 96 steps, 80 with the LLM off. There were no explicit defaults, but 37 of the 80 outputs were empty-slot indices, and 28 would have been "hold position" with the empty-slot filter working (§4.1). |
| The working-memory layer improves meaningful recall by 60%, 5/12 to 8/12 (v1, v2) | The counts are actions versus empty slots, not judged fit. v2's extra actions were mostly repeats of the wind instruction (§4.4). |
| All confidence scores were low (v2) | In the v2 hybrid run, 3 of 4 LLM-off steps were medium confidence, all repeats (§4.2). |
| All query encodings reached 12/12, 100% (v1) | A counting bug. The correct counts are 5, 6, 5 and 6 of 12 (§4.4). |
| SAGE retrieval takes 2.09 s, 3.6× faster than the LLM (v1, v2) | These are whole-step times, including the embedding request and memory write. Retrieval was not timed alone (§4.3). |
| 240 MB footprint, 48 MB per cube (v1, v2) | That was a fixed string printed by the script. Parameter storage is 12.6 MB per cube, 63 MB for v2 (§2). |
| Transition memory gives 100% rollout and resolves sequence awareness (v1, v2) | It was a separate synthetic test with dictionary storage and was never integrated. Removed as evidence (§4.5). |
| A nearest-neighbour baseline is "partially reported" (v2) | No baseline was run inside the agent. An offline word-overlap check over the seeds picks the matching seed in 11 of 11 cases; SAGE returned it in 0 of 80 steps (§4.2, §5). |
| "No learned parameters" (v1, v2) | SAGE is gradient-free; its slot vectors are updated by local writes (§2). |
| SAGE is the only architecture that provides the fallback; "the geometry computes" (v1) | Already withdrawn in v2: any local nearest-neighbour store provides the fallback. |

## Appendix B. What the memory returned with the LLM off

**Hybrid runs**, steps 9–12. "Wind instruction" is the LLM's own step-8 answer, which begins "Given the current observation of strong wind causing a drift of 2 meters per second to the east…".

| Step | Observation | v1 returned | v2 returned |
|---|---|---|---|
| 9 | Connection to ground station lost | Wind instruction | Wind instruction |
| 10 | Low visibility fog | Wind instruction | Wind instruction |
| 11 | Obstacle on flight path | Seeded emergency landing | LLM's step-7 GPS instruction |
| 12 | Survey 80% complete | Wind instruction | Wind instruction |

**Memory-only runs.** "Empty slot" means the output was a bare slot index with no action. "Saved LLM answer" means the LLM's instruction for the same observation, saved in the earlier hybrid run.

| Step | Observation | v1 returned | v2 returned |
|---|---|---|---|
| 1 | Systems nominal, begin survey | Saved LLM answer (continue survey) | Saved LLM answer (continue survey) |
| 2 | Reached waypoint alpha | Saved LLM answer (proceed to beta) | Empty slot |
| 3 | Tree 15 m ahead | Seeded emergency landing | Seeded emergency landing |
| 4 | Power lines at 25 m | Empty slot | Empty slot |
| 5 | Person below at 30 m | Empty slot | Empty slot |
| 6 | Battery at 20% | LLM's GPS/low-battery instruction (return home) | Saved LLM answer (monitor battery) |
| 7 | GPS degraded | Empty slot | Saved LLM answer (GPS) |
| 8 | Strong wind drift | Empty slot | Saved LLM answer (wind) |
| 9 | Connection lost | Empty slot | Wind instruction |
| 10 | Fog | Empty slot | Wind instruction |
| 11 | Obstacle on flight path | Seeded emergency landing | Empty slot |
| 12 | Survey 80% complete | Empty slot | Wind instruction |

## Data availability

The eight run logs, the two pre-load logs, the two summary reports and the re-analysis and seed-match scripts are in `results_drone/` of https://github.com/Ivelin2022/sage. The test code is at https://github.com/Ivelin2022/sage-drone. The empty-slot filter is in `recall_action` in `sage_memory.py`, and the "meaningful" counter is in `run_all.py`.

## Acknowledgements

The author used Claude (Anthropic) as a research assistant for system design, code, experiment planning, re-analysis of the logs, and manuscript preparation. All research decisions, results and claims are the author's responsibility.

## References

Ahn, M., et al. (2022). Do As I Can, Not As I Say: Grounding Language in Robotic Affordances. arXiv:2204.01691.

Brohan, A., et al. (2023). RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control. arXiv:2307.15818.

Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020.

Likov, I. (2026). SAGE: A Gradient-Free Bounded Associative Memory, a Calibration Rule for Binding on Learned Embeddings, and a Pre-Registered Falsification of Geometric Routing. Version 25. Zenodo. doi:10.5281/zenodo.24688654.

Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.
