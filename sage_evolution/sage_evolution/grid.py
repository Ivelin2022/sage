"""SAGE-grid: the 3-D Fibonacci-addressed memory of the repository benchmark
(experiments/forgetting_benchmark.py, mode='grid'), ported exactly, plus an
evolutionary search over its ADDRESS LAYOUT.

In SAGE-grid a sample x is written to the slot whose 3-D position is nearest to the
3-D projection unit(x @ P): the slot's key is EMA-merged with x and its label is
overwritten (last write wins). The repository shows that with a random Gaussian P the
memory collapses (18 % on class-incremental MNIST) because different classes collide
on the same addresses. The question tested here: can an EVOLVED address layout (the
projection P, the slot positions, or both) rescue the geometry, and how close does
that get to the embedding-addressed SAGE-pc?

Layout search: (1+lambda) evolution strategy. A candidate layout is scored by
rewriting the whole training stream into an empty grid and measuring the training
accuracy of the resulting memory (labels used only for scoring, exactly as in every
other evolved model of this study). Test accuracy is never used for selection.
"""
import numpy as np


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def fib3(n):
    i = np.arange(n)
    z = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    th = np.pi * (1.0 + 5.0 ** 0.5) * i
    return unit(np.stack([r * np.cos(th), r * np.sin(th), z], axis=1))


class GridMemory:
    def __init__(self, dim, n_slots, proj, pos=None, merge_lr=0.3, n_classes=10):
        self.dim = dim; self.capacity = n_slots; self.lr = merge_lr; self.n_classes = n_classes
        self.proj = proj; self.pos = fib3(n_slots) if pos is None else unit(pos)
        self.key = np.zeros((n_slots, dim)); self.label = -np.ones(n_slots, int)
        self.used = np.zeros(n_slots, bool); self.cnt = np.zeros(n_slots)

    def address(self, X):
        return np.argmax(unit(X @ self.proj) @ self.pos.T, axis=1)

    def write(self, X, y):
        """Exact port of SAGEProto.write(mode='grid'), whole stream in order."""
        J = self.address(X)
        for x, c, j in zip(X, y, J):
            if self.used[j]:
                self.key[j] = unit((1 - self.lr) * self.key[j] + self.lr * x)
            else:
                self.key[j] = x; self.used[j] = True
            self.label[j] = int(c); self.cnt[j] += 1
        return self

    def write_fast(self, X, y):
        """Same result as write() when the class sequence within a slot is what matters
        for the label (last write) and the key is the EMA; vectorised per slot."""
        J = self.address(X)
        order = np.argsort(J, kind="stable")
        Js = J[order]
        bounds = np.flatnonzero(np.diff(Js)) + 1
        starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [len(Js)]])
        for s, e in zip(starts, ends):
            idx = order[s:e]; j = Js[s]
            k = X[idx[0]].copy()
            for i in idx[1:]:
                k = unit((1 - self.lr) * k + self.lr * X[i])
            self.key[j] = k; self.label[j] = int(y[idx[-1]]); self.used[j] = True; self.cnt[j] += len(idx)
        return self

    def predict(self, X):
        u = self.used
        if not u.any(): return np.zeros(len(X), int)
        S = X @ self.key[u].T
        return self.label[u][np.argmax(S, 1)]

    def bytes(self):
        return self.capacity * (self.dim * 4 + 8) + self.proj.size * 4 + self.pos.size * 4


def score_layout(proj, pos, X, y, dim, n_slots, n_classes, Xs=None, ys=None):
    g = GridMemory(dim, n_slots, proj, pos, n_classes=n_classes).write_fast(X, y)
    Xs = X if Xs is None else Xs; ys = y if ys is None else ys
    return float(np.mean(g.predict(Xs) == ys)), g


def evolve_layout(X, y, dim, n_slots, n_classes, seed=0, generations=300, n_candidates=4,
                  what="proj", sigma_proj=0.3, sigma_pos=0.2, init_proj=None, Xs=None, ys=None, monitor=None):
    """(1+lambda)-ES over the address layout. what: 'proj' | 'pos' | 'both'.
    Mutation of P: Gaussian perturbation of a random subset of columns/rows scaled by
    sigma_proj * ||P||/sqrt(size); mutation of positions: Gaussian kick of a random
    10 % of slots on the sphere. Step sizes self-adapt (log-normal, 1/5 rule-free:
    the candidate set carries sigma * 2^U(-1,1))."""
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((dim, 3)) if init_proj is None else init_proj.copy()
    pos = fib3(n_slots)
    fit, _ = score_layout(P, pos, X, y, dim, n_slots, n_classes, Xs, ys)
    hist = [(0, fit)]; n_acc = 0
    for gen in range(1, generations + 1):
        best = None
        for _ in range(n_candidates):
            P2, pos2 = P, pos
            if what in ("proj", "both"):
                s = sigma_proj * 2.0 ** rng.uniform(-1, 1)
                mask = rng.random(dim) < 0.3                 # a random 30 % of input dims
                P2 = P.copy(); P2[mask] += s * rng.standard_normal((mask.sum(), 3)) * np.sqrt(np.mean(P ** 2))
            if what in ("pos", "both"):
                s = sigma_pos * 2.0 ** rng.uniform(-1, 1)
                k = max(1, n_slots // 10); idx = rng.choice(n_slots, k, replace=False)
                pos2 = pos.copy(); pos2[idx] = unit(pos2[idx] + s * rng.standard_normal((k, 3)))
            f2, _ = score_layout(P2, pos2, X, y, dim, n_slots, n_classes, Xs, ys)
            if best is None or f2 > best[0]: best = (f2, P2, pos2)
        if best[0] >= fit:                               # accept ties: neutral drift on a plateau
            if best[0] > fit: n_acc += 1
            fit, P, pos = best
        hist.append((gen, fit))
        if monitor is not None and gen % 25 == 0: monitor(gen, fit, P, pos)
    return P, pos, fit, hist, n_acc
