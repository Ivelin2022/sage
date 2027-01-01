"""Run the ORIGINAL SAGE forgetting benchmark unchanged, except that (a) results
are written to this scratch dir instead of the SAGE repo and (b) fetch_openml is
replaced by an equivalent loader (openml host unreachable here) that returns the
70k MNIST images in the same order (60k train then 10k test)."""
import sys, os, types, importlib.util
sys.path.insert(0, '/home/user/sage/sage_evolution')
from sage_evolution import data
import numpy as np
spec = importlib.util.spec_from_file_location('fb', os.path.join(os.path.dirname(__file__), 'fb_orig.py'))
fb = importlib.util.module_from_spec(spec); spec.loader.exec_module(fb)
fb.RES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'); os.makedirs(fb.RES_DIR, exist_ok=True)
fb.FINDINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'findings_scratch.md')
def fake_fetch_openml(name, version=1, as_frame=False):
    Xtr, ytr, Xte, yte = data.load_raw('mnist')
    return types.SimpleNamespace(data=np.concatenate([Xtr, Xte]).astype(np.float64),
                                 target=np.concatenate([ytr, yte]).astype(str))
fb.fetch_openml = fake_fetch_openml
sys.argv = ['fb', sys.argv[1] if len(sys.argv) > 1 else 'digits']
fb.main()
