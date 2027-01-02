"""Bounded prototype memory + the writers that fill it.

Everything operates on unit-norm vectors with cosine (dot-product) retrieval,
exactly as SAGE does. The memory is a fixed set of `capacity` slots; each slot
holds a key vector, a class label and a strength count. Classification is
nearest-prototype (1-NN over slots).

Writers (all gradient-free unless noted):
  sage_pc_write      : the SAGE-pc merge-or-spawn rule from the SAGE repository
                       (experiments/forgetting_benchmark.py::SAGEProto, per_class=True),
                       ported line for line. theta=0.6, eta=0.3.
  ncm_multi_write    : online per-class k-means (NCMMulti in the same file).
  kmeans_batch       : per-class Lloyd k-means (sklearn), centroids re-normalised.
  lvq1_train         : Kohonen LVQ1 (heuristic rule, no cost function).
  glvq_train         : Generalised LVQ (Sato & Yamada 1996) - gradient of a
                       prototype-margin cost, NOT backprop through a network; it is
                       included as the standard prototype-learning baseline.
"""
import numpy as np
from sklearn.cluster import KMeans


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


class PrototypeMemory:
    """Fixed-capacity slot memory. Slots are pre-assigned to classes (per-class
    pools, as in SAGE-pc) but the assignment may be changed by a redistribution
    mutation; the TOTAL number of slots never changes."""

    def __init__(self, dim, capacity, n_classes):
        self.dim = dim; self.capacity = capacity; self.n_classes = n_classes
        self.key = np.zeros((capacity, dim))
        self.label = np.repeat(np.arange(n_classes), capacity // n_classes)
        extra = capacity - len(self.label)          # leftover slots -> round robin
        self.label = np.concatenate([self.label, np.arange(extra) % n_classes]).astype(int)
        self.used = np.zeros(capacity, dtype=bool)
        self.cnt = np.zeros(capacity)

    # ---- basic access ------------------------------------------------------
    def copy(self):
        m = PrototypeMemory.__new__(PrototypeMemory)
        m.dim, m.capacity, m.n_classes = self.dim, self.capacity, self.n_classes
        m.key = self.key.copy(); m.label = self.label.copy()
        m.used = self.used.copy(); m.cnt = self.cnt.copy()
        return m

    def pool(self, c):
        return np.where(self.label == c)[0]

    def n_used(self):
        return int(self.used.sum())

    def bytes(self):
        """Memory footprint of the stored state (keys as float32 + label + count)."""
        return int(self.capacity * (self.dim * 4 + 4 + 4))

    # ---- inference ---------------------------------------------------------
    def sims(self, X):
        """(n, capacity) cosine similarities; unused slots get -inf."""
        S = X @ self.key.T
        S[:, ~self.used] = -np.inf
        return S

    def predict(self, X):
        S = self.sims(X)
        return self.label[np.argmax(S, axis=1)]

    def predict_from_sims(self, S):
        return self.label[np.argmax(S, axis=1)]


# ---- writers ---------------------------------------------------------------
def sage_pc_write(mem, X, y, merge=0.6, lr=0.3):
    """SAGE-pc online write (single pass, in order). Exact port of SAGEProto.write
    with per_class=True: within the class pool, if the nearest used slot has
    cosine > merge, EMA-merge at rate lr and bump its count; otherwise take a free
    slot in the pool, or evict the pool slot with the lowest count."""
    for i in range(len(y)):
        x = X[i]; c = int(y[i])
        pool = mem.pool(c)
        pu = pool[mem.used[pool]]
        if pu.size:
            ss = mem.key[pu] @ x; jj = int(pu[int(np.argmax(ss))])
            if ss.max() > merge:
                mem.key[jj] = unit((1 - lr) * mem.key[jj] + lr * x)
                mem.cnt[jj] += 1
                continue
        free = pool[~mem.used[pool]]
        slot = int(free[0]) if free.size else int(pool[int(np.argmin(mem.cnt[pool]))])
        mem.key[slot] = x; mem.used[slot] = True; mem.cnt[slot] = 1
    return mem


def ncm_multi_write(mem, X, y):
    """Online per-class k-means (NCMMulti): fill empty centroids first, then move
    the nearest same-class centroid by the running-mean step. Exact port (the
    original keeps un-normalised running means and normalises at read time; we
    store the running mean in `key` and normalise in `finalize`)."""
    if not hasattr(mem, "_raw"):
        mem._raw = np.zeros_like(mem.key)
    for i in range(len(y)):
        x = X[i]; c = int(y[i]); pool = mem.pool(c); cc = mem.cnt[pool]
        if (cc == 0).any():
            j = int(pool[int(np.argmin(cc))]); mem._raw[j] = x; mem.cnt[j] = 1
            mem.used[j] = True
        else:
            j = int(pool[int(np.argmax(unit(mem._raw[pool]) @ x))])
            mem.cnt[j] += 1
            mem._raw[j] += (x - mem._raw[j]) / mem.cnt[j]
        mem.key[j] = unit(mem._raw[j])
    return mem


def kmeans_batch(mem, X, y, seed, n_init=1, max_iter=300):
    """Per-class Lloyd k-means on the unit-norm features; centroids re-normalised.
    If a class has fewer samples than slots, the spare slots stay unused."""
    for c in range(mem.n_classes):
        pool = mem.pool(c); Xc = X[y == c]
        k = min(len(pool), len(Xc))
        if k == 0:
            continue
        if k == 1:
            cents = Xc.mean(0, keepdims=True)
        else:
            km = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter,
                        random_state=seed).fit(Xc)
            cents = km.cluster_centers_
            counts = np.bincount(km.labels_, minlength=k)
        mem.key[pool[:k]] = unit(cents); mem.used[pool[:k]] = True
        mem.cnt[pool[:k]] = counts if k > 1 else len(Xc)
    return mem


def lvq1_train(mem, X, y, epochs=5, lr0=0.05, seed=0, lr_decay=True):
    """Kohonen LVQ1 on unit vectors (renormalised after each step).
    winner w = argmax cosine; if label(w)==y: w += lr (x-w) else w -= lr (x-w)."""
    rng = np.random.default_rng(seed)
    n = len(y); steps = epochs * n; t = 0
    for ep in range(epochs):
        for i in rng.permutation(n):
            lr = lr0 * (1 - t / steps) if lr_decay else lr0
            t += 1
            x = X[i]
            s = mem.key @ x; s[~mem.used] = -np.inf
            w = int(np.argmax(s))
            sign = 1.0 if mem.label[w] == y[i] else -1.0
            mem.key[w] = unit(mem.key[w] + sign * lr * (x - mem.key[w]))
    return mem


def glvq_train(mem, X, y, epochs=5, lr0=0.05, seed=0):
    """GLVQ (Sato & Yamada 1996) with squared Euclidean distance on unit vectors
    (d = 2 - 2 cos). mu = (d+ - d-)/(d+ + d-), f = sigmoid(mu).
    Updates: p+ += lr f' 4 d-/(d+ + d-)^2 (x-p+);  p- -= lr f' 4 d+/(d+ + d-)^2 (x-p-)."""
    rng = np.random.default_rng(seed)
    n = len(y); steps = epochs * n; t = 0
    for ep in range(epochs):
        for i in rng.permutation(n):
            lr = lr0 * (1 - t / steps); t += 1
            x = X[i]; c = y[i]
            s = mem.key @ x; s[~mem.used] = -np.inf
            same = mem.label == c
            sp = np.where(same, s, -np.inf); sm = np.where(~same, s, -np.inf)
            jp = int(np.argmax(sp)); jm = int(np.argmax(sm))
            if not np.isfinite(sp[jp]) or not np.isfinite(sm[jm]):
                continue
            dp = 2 - 2 * s[jp]; dm = 2 - 2 * s[jm]; den = (dp + dm) ** 2 + 1e-12
            mu = (dp - dm) / (dp + dm + 1e-12)
            f = 1 / (1 + np.exp(-mu)); fprime = f * (1 - f)
            gp = fprime * 4 * dm / den; gm = fprime * 4 * dp / den
            mem.key[jp] = unit(mem.key[jp] + lr * gp * (x - mem.key[jp]))
            mem.key[jm] = unit(mem.key[jm] - lr * gm * (x - mem.key[jm]))
    return mem


def make_memory(init, X, y, dim, capacity, n_classes, seed, **kw):
    """Build a memory with one of the writers: 'sage' | 'ncm_multi' | 'kmeans'."""
    mem = PrototypeMemory(dim, capacity, n_classes)
    if init == "sage":
        return sage_pc_write(mem, X, y, **kw)
    if init == "ncm_multi":
        return ncm_multi_write(mem, X, y)
    if init == "kmeans":
        return kmeans_batch(mem, X, y, seed, **kw)
    raise ValueError(init)
