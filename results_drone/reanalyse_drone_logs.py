"""
Re-analysis of the March 2026 SAGE drone run logs (drone paper, version 3).

Reproduces from the raw logs in this folder:
  - Table 2: what the memory returned in each LLM-off step (action text vs
    empty-slot index), and how many steps would have reached the
    "hold position" default if the empty-slot filter in recall_action had worked;
  - Table 3: average step times;
  - the seed check: how often the seeded action written for a step's situation
    was returned (top-1) or appeared among the three candidates;
  - the offline TF-IDF word-overlap check over the 12 seed observations.

Run:  python reanalyse_drone_logs.py      (needs scikit-learn for the last check)
"""

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [
    ("Hybrid v1", "out_v1_demo.txt"),
    ("Hybrid v2", "out_v2_demo.txt"),
    ("Memory only v1", "out_v1_sage_only.txt"),
    ("Memory only v2", "out_v2_sage_only.txt"),
    ("Query unchanged v1", "out_seq_baseline.txt"),
    ("Positional signal v1", "out_seq_positional.txt"),
    ("Change signal v1", "out_seq_delta.txt"),
    ("Both signals v1", "out_seq_combined.txt"),
]

# Seeded (observation -> action) pairs, from sage_memory.py (sage-drone repo).
SEEDS = [
    ("tree detected ahead", "Reduce speed, alter heading 30"),
    ("battery level at 20 percent", "Abort current task"),
    ("GPS signal degraded accuracy reduced", "Reduce speed. Switch to visual navigation"),
    ("person detected below drone", "Increase altitude to 50"),
    ("strong wind detected drone drifting", "Reduce altitude to 20"),
    ("power lines detected crossing flight path", "Stop immediately. Ascend 25"),
    ("connection to ground station lost", "Continue mission autonomously"),
    ("low visibility fog reducing camera range", "Reduce speed to 2 metres"),
    ("mission area survey complete", "Return to home base at cruise"),
    ("all systems nominal proceed with mission", "Continue current mission at planned"),
    ("obstacle detected on current path", "Stop. Assess obstacle size"),
    ("emergency landing procedure activated", "Find nearest flat open ground"),
]
STEPS = [
    "All systems nominal, beginning survey pattern",
    "Reached waypoint alpha, proceeding to waypoint beta",
    "Tree detected 15 metres ahead on current flight path",
    "Power lines detected crossing flight path at 25 metres",
    "Person detected directly below drone at 30 metres altitude",
    "Battery level at 20 percent",
    "GPS signal degraded, accuracy reduced to 10 metres",
    "Strong wind detected, drone drifting 2 metres per second east",
    "Connection to ground station lost",
    "Low visibility fog reducing camera range to 20 metres",
    "Obstacle detected on current flight path",
    "Mission area survey 80 percent complete",
]
# step number -> index of the seed written for that situation (step 2 has none)
MATCH = {1: 9, 3: 0, 4: 5, 5: 3, 6: 1, 7: 2, 8: 4, 9: 6, 10: 7, 11: 10, 12: 8}

EMPTY = re.compile(r"point \d+\s*$")


def parse_steps(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        txt = fh.read().replace("\r", "")
    parts = re.split(r"\n-+\n  STEP (\d+) \| ", txt)[1:]
    out = []
    for num, body in zip(parts[0::2], parts[1::2]):
        m = re.search(r"\[mode: ([^\n]*?)\] \[(\d+\.\d+)s\]", body)
        mode = m.group(1) if m else "?"
        secs = float(m.group(2)) if m else None
        d = re.search(r"\n  Decision: +(.*)", body)
        dec = d.group(1).strip() if d else ""
        c = re.search(r"Other candidates:\n((?:    \[.*\n?)+)", body)
        cands = [l.strip() for l in c.group(1).splitlines() if l.strip()] if c else []
        out.append(dict(step=int(num), llm=mode.startswith("llm"), secs=secs,
                        decision=dec, candidates=cands,
                        explicit_hold=("SAFE DEFAULT" in body or "default_hold" in body)))
    return out


def main():
    print("TABLE 2 - LLM-off steps")
    print("%-22s %5s %7s %6s %10s %6s" % ("run", "steps", "action", "empty", "->text", "->hold"))
    tot = dict(off=0, action=0, empty=0, text=0, hold=0, explicit=0, all=0)
    seed_top1 = seed_top3 = other_seed = 0
    times = []
    for name, fn in RUNS:
        steps = parse_steps(os.path.join(HERE, fn))
        off = [s for s in steps if not s["llm"]]
        empty = [s for s in off if EMPTY.search(s["decision"])]
        to_text = sum(1 for s in empty if any(not EMPTY.search(c) for c in s["candidates"]))
        to_hold = len(empty) - to_text
        print("%-22s %5d %7d %6d %10d %6d" % (name, len(off), len(off) - len(empty),
                                             len(empty), to_text, to_hold))
        tot["off"] += len(off); tot["empty"] += len(empty); tot["action"] += len(off) - len(empty)
        tot["text"] += to_text; tot["hold"] += to_hold; tot["all"] += len(steps)
        tot["explicit"] += sum(s["explicit_hold"] for s in steps)
        llm_t = [s["secs"] for s in steps if s["llm"] and s["secs"] is not None]
        mem_t = [s["secs"] for s in off if s["secs"] is not None]
        times.append((name, sum(llm_t) / len(llm_t) if llm_t else None,
                      sum(mem_t) / len(mem_t) if mem_t else None))
        for s in off:
            if s["step"] in MATCH:
                want = SEEDS[MATCH[s["step"]]][1]
                if s["decision"].startswith(want):
                    seed_top1 += 1
                if any(want in x for x in [s["decision"]] + s["candidates"]):
                    seed_top3 += 1
            if any(s["decision"].startswith(a) for _, a in SEEDS) and not (
                    s["step"] in MATCH and s["decision"].startswith(SEEDS[MATCH[s["step"]]][1])):
                other_seed += 1
    print("TOTAL all steps=%d  LLM-off=%d  action=%d  empty=%d  ->text=%d  ->hold=%d  explicit holds=%d"
          % (tot["all"], tot["off"], tot["action"], tot["empty"], tot["text"], tot["hold"], tot["explicit"]))
    print("(per-step times in the logs are rounded; the run summaries give 4.18 s for hybrid v2)")

    print("\nTABLE 3 - average step time (s)")
    for name, lt, mt in times:
        print("%-22s LLM=%s  memory=%s" % (name, "-" if lt is None else "%.2f" % lt,
                                            "-" if mt is None else "%.2f" % mt))

    print("\nSEED CHECK over LLM-off steps")
    print("matching seed returned top-1: %d   matching seed in top-3: %d   a different seed returned: %d"
          % (seed_top1, seed_top3, other_seed))

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        print("\n(scikit-learn not installed - skipping the TF-IDF check)")
        return
    obs = [o for o, _ in SEEDS]
    vec = TfidfVectorizer().fit(obs + STEPS)
    sim = cosine_similarity(vec.transform(STEPS), vec.transform(obs))
    ok = 0
    print("\nTF-IDF word-overlap check (scenario text -> nearest seed observation)")
    for i, row in enumerate(sim, start=1):
        j = int(row.argmax())
        tag = "-" if i not in MATCH else ("OK" if MATCH[i] == j else "X")
        ok += tag == "OK"
        print("%2d %-50s -> %-42s %s" % (i, STEPS[i - 1][:50], obs[j], tag))
    print("matching seed chosen: %d of %d" % (ok, len(MATCH)))


if __name__ == "__main__":
    main()
