"""Shared helpers for experiment scripts: paths, CSV/JSON output, logging."""
import csv
import json
import os
import sys
import time
import platform
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")
os.makedirs(RESULTS, exist_ok=True); os.makedirs(LOGS, exist_ok=True)


def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def provenance():
    import numpy, sklearn, scipy
    return dict(time=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                python=platform.python_version(), numpy=numpy.__version__,
                sklearn=sklearn.__version__, scipy=scipy.__version__,
                sage_repo_commit=git_rev(os.path.dirname(ROOT)),
                machine=platform.machine(), cpu_count=os.cpu_count())


def write_csv(rows, path):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_default)


def _default(o):
    import numpy as np
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, set): return sorted(o)
    return str(o)


class Tee:
    """Duplicate stdout to a log file."""
    def __init__(self, path):
        self.f = open(path, "a"); self.stdout = sys.stdout; sys.stdout = self
    def write(self, s):
        self.stdout.write(s); self.f.write(s); self.f.flush()
    def flush(self):
        self.stdout.flush(); self.f.flush()
    def close(self):
        sys.stdout = self.stdout; self.f.close()
