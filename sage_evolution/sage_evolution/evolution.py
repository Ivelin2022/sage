"""Error-Driven Directed Neuroevolution (EDDN) of a bounded prototype memory.

Loop (one "generation" = one attempt):
  1. identify misclassified training samples (from a fresh random training
     batch every `refresh` attempts; the test set is never touched);
  2. attribute: for an error (x, c) the responsible nodes are the wrong-class
     winner w and the nearest correct-class prototype p;
  3. propose `n_candidates` mutations with the active operators;
  4. evaluate each candidate on the SELECTION set (a validation split, or the
     training set itself if the caller chooses so), using an incrementally
     updated similarity cache;
  5. keep the best candidate if it beats the parent (elitist (1+lambda) search),
     otherwise roll back;
  6. capacity never changes; `protect` classes may not lose accuracy on the
     selection set by more than `delta`.

Operators (alpha = mutation coefficient):
  attract       p <- unit((1-a) p + a x)           (the pilot formula)
  repel         w <- unit(w - a (x - w))           (LVQ1's wrong-winner step)
  attract_repel both                               (LVQ2.1-like pair update)
  replace       p <- x                             (complete node replacement)
  split         weakest same-class slot <- x       (new mode for class c)
  merge         merge the closest same-class pair, freed slot <- x
  redistribute  take the least useful slot of another class, relabel to c, <- x
                (moves capacity between classes; total fixed)
`directed=False` is the control: the same operators applied to a random
training sample and random slots instead of an error and its culprits.
"""
import time
import numpy as np

from .memory import unit

ALL_OPS = ("attract", "repel", "attract_repel", "replace", "split", "merge",
           "redistribute")
EXTRA_OPS = ("attract_centroid", "attract_repel_adaptive", "batch_pair")
STRUCT_OPS = ("split", "merge", "redistribute")


class Evaluator:
    """Fitness on a fixed selection set with an incremental similarity cache."""

    def __init__(self, mem, X, y, balanced=False, fitness="acc"):
        """fitness: 'acc' (selection-set accuracy), 'balanced' (class-balanced
        accuracy) or 'glvq' (negative mean GLVQ cost sigmoid((d+ - d-)/(d+ + d-)),
        a smooth surrogate of the error)."""
        self.mem = mem; self.X = X; self.y = y
        self.fitness = "balanced" if balanced else fitness
        self.n = len(y)
        self.S = X @ mem.key.T
        self.S[:, ~mem.used] = -np.inf
        self.dots = self.n * mem.capacity            # d-dim dot products spent
        self._labels_seen = None; self._cls_idx = None
        self._ar = np.arange(self.n)

    def _class_index(self):
        lab = self.mem.label
        if self._labels_seen is None or not np.array_equal(lab, self._labels_seen):
            self._labels_seen = lab.copy()
            self._cls_idx = [np.where(lab == c)[0] for c in range(self.mem.n_classes)]
        return self._cls_idx

    def _scores(self):
        mem = self.mem
        idx = self._class_index()
        # per-class best similarity, (n, n_classes); one pass over S
        Mc = np.full((self.n, mem.n_classes), -np.inf)
        for c, ic in enumerate(idx):
            if ic.size:
                Mc[:, c] = self.S[:, ic].max(1)
        Sp = Mc[self._ar, self.y]
        Mc[self._ar, self.y] = -np.inf
        Sm = Mc.max(1)
        Sm = np.where(np.isfinite(Sm), Sm, -1.0)
        Sp_f = np.where(np.isfinite(Sp), Sp, -1.0)
        correct = Sp_f > Sm
        acc = correct.mean()
        margin = float(np.mean(Sp_f - Sm))
        per_class = np.array([correct[self.y == c].mean() if np.any(self.y == c) else np.nan
                              for c in range(mem.n_classes)])
        if self.fitness == "balanced":               # class-balanced accuracy
            acc = float(np.nanmean(per_class))
        elif self.fitness == "glvq":                 # smooth surrogate (higher = better)
            dp = 2 - 2 * Sp_f; dm = 2 - 2 * Sm
            mu = (dp - dm) / (dp + dm + 1e-12)
            acc = float(-np.mean(1 / (1 + np.exp(-mu))))
        return acc, margin, per_class

    def current(self):
        return self._scores()

    def apply(self, slots, keys, labels, used):
        """Write a candidate into the cache + memory; return undo record."""
        mem = self.mem
        undo = (slots, mem.key[slots].copy(), mem.label[slots].copy(),
                mem.used[slots].copy(), self.S[:, slots].copy())
        mem.key[slots] = keys; mem.label[slots] = labels; mem.used[slots] = used
        cols = self.X @ keys.T
        cols[:, ~used] = -np.inf
        self.S[:, slots] = cols
        self.dots += self.n * len(slots)
        return undo

    def revert(self, undo):
        slots, k, l, u, cols = undo
        mem = self.mem
        mem.key[slots] = k; mem.label[slots] = l; mem.used[slots] = u
        self.S[:, slots] = cols


def better(new, old, mode="acc_margin"):
    """Is fitness `new` (acc, margin) better than `old`?"""
    a1, m1 = new[0], new[1]; a0, m0 = old[0], old[1]
    if mode == "strict_acc":
        return a1 > a0 + 1e-12
    if mode == "neutral":
        return a1 >= a0 - 1e-12
    if mode == "acc_margin":
        return (a1 > a0 + 1e-12) or (abs(a1 - a0) <= 1e-12 and m1 > m0 + 1e-9)
    raise ValueError(mode)


class Evolver:
    def __init__(self, mem, Xtr, ytr, Xsel, ysel, ops=("attract",), alpha=0.3,
                 directed=True, n_candidates=1, select_mode="acc_margin",
                 protect=(), delta=0.0, seed=0, batch=2048, refresh=25,
                 min_slots=1, frozen=(), util_mode="batch", balanced=False,
                 fitness="acc", Xconf=None, yconf=None, min_gain=0.0, anchor_tau=None):
        """protect : classes whose selection-set accuracy may not drop by > delta
        frozen    : classes whose slots may not be modified or re-assigned at all
                    (zero-buffer structural forgetting protection)
        util_mode : 'batch' = usefulness of a slot is its number of correct wins on the
                    current training batch; 'lifetime' = that plus its lifetime count
                    (number of samples it has absorbed), which does not vanish for
                    classes absent from the current stream
        balanced  : fitness is class-balanced accuracy on the selection set
        fitness   : 'acc' | 'balanced' | 'glvq' (see Evaluator)
        Xconf     : optional confirmation set: a candidate that wins on the selection
                    set is kept only if it does not lose on the confirmation set
                    (two-stage acceptance against the winner's curse)
        min_gain  : minimum primary-fitness gain required for acceptance
        anchor_tau: trust region for previously learned prototypes: every slot that is
                    used at construction time is anchored to a snapshot of its key; a
                    mutation is rejected if any anchored slot would be re-labelled,
                    freed, or moved to cosine < anchor_tau from its anchor (tau = 1 is
                    'frozen'; tau < 1 allows bounded boundary refinement without any
                    stored samples). Used for class-incremental protection."""
        self.mem = mem; self.Xtr = Xtr; self.ytr = ytr
        self.ev = Evaluator(mem, Xsel, ysel, balanced=balanced, fitness=fitness)
        self.conf = Evaluator(mem, Xconf, yconf, fitness=fitness) if Xconf is not None else None
        self.conf_fit = self.conf.current() if self.conf is not None else None
        self.min_gain = min_gain
        self.anchor_tau = anchor_tau
        self.anchor = mem.key[mem.used].copy() if anchor_tau is not None else None
        self.anchor_slots = np.where(mem.used)[0] if anchor_tau is not None else None
        self.anchor_label = mem.label[mem.used].copy() if anchor_tau is not None else None
        self.frozen = set(frozen); self.util_mode = util_mode
        self.ops = tuple(ops); self.alpha = alpha; self.directed = directed
        self.n_candidates = n_candidates; self.select_mode = select_mode
        self.protect = set(protect); self.delta = delta
        self.rng = np.random.default_rng(seed)
        self.batch = min(batch, len(ytr)); self.refresh = refresh
        self.min_slots = min_slots
        self.history = []                            # per attempt
        self.fit = self.ev.current()
        self.n_accept = 0; self.n_attempt = 0
        self.errors = None; self.util = None; self._since_refresh = refresh
        self.accepted_ops = {op: 0 for op in ALL_OPS + EXTRA_OPS}
        self.proposed_ops = {op: 0 for op in ALL_OPS + EXTRA_OPS}

    # ---- error identification -------------------------------------------------
    def _refresh(self):
        idx = self.rng.choice(len(self.ytr), self.batch, replace=False)
        Xb = self.Xtr[idx]; yb = self.ytr[idx]
        S = Xb @ self.mem.key.T; S[:, ~self.mem.used] = -np.inf
        self.ev.dots += self.batch * self.mem.capacity
        win = np.argmax(S, 1); pred = self.mem.label[win]
        wrong = pred != yb
        self.errors = [(idx[i], int(yb[i]), int(win[i])) for i in np.where(wrong)[0]]
        self.batch_idx = idx
        # nearest correct-class slot of every error (for the centroid operator)
        self._err_p = {}
        for (i, c, w) in self.errors:
            pool = self.mem.pool(c); pu = pool[self.mem.used[pool]]
            if pu.size:
                pj = int(pu[int(np.argmax(self.mem.key[pu] @ self.Xtr[i]))])
                self._err_p.setdefault(pj, []).append(i)
        # arrays of (sample, nearest-correct slot, wrong winner) for the batch operator
        ei = np.array([e[0] for e in self.errors], int)
        self._err_i = ei
        self._err_w = np.array([e[2] for e in self.errors], int)
        ep = np.full(len(ei), -1, int)
        for pj, lst in self._err_p.items():
            pos = {int(i): k for k, i in enumerate(ei)}
            for i in lst: ep[pos[int(i)]] = pj
        self._err_pp = ep
        util = np.zeros(self.mem.capacity)
        np.add.at(util, win[~wrong], 1)             # correct wins = usefulness
        if self.util_mode == "lifetime":
            util = util + self.mem.cnt
        self.util = util
        self.batch_err = float(wrong.mean())
        self._since_refresh = 0

    def _pick_context(self):
        """Return (x, c, p, w): sample, class, nearest correct slot, wrong winner."""
        mem = self.mem
        if self.directed and self.errors:
            i, c, w = self.errors[self.rng.integers(len(self.errors))]
            x = self.Xtr[i]
            pool = mem.pool(c); pu = pool[mem.used[pool]]
            p = int(pu[int(np.argmax(mem.key[pu] @ x))]) if pu.size else -1
            return x, c, p, w
        # random control: random sample, random same-class slot, random other slot
        i = int(self.rng.integers(len(self.ytr))); c = int(self.ytr[i]); x = self.Xtr[i]
        pool = mem.pool(c); pu = pool[mem.used[pool]]
        p = int(self.rng.choice(pu)) if pu.size else -1
        others = np.where(mem.used & (mem.label != c))[0]
        w = int(self.rng.choice(others)) if others.size else -1
        return x, c, p, w

    # ---- operators ---------------------------------------------------------------
    def _weakest(self, c, exclude=()):
        mem = self.mem; pool = mem.pool(c)
        cand = [s for s in pool[mem.used[pool]] if s not in exclude]
        if not cand:
            return -1
        u = self.util[cand] + 1e-3 * mem.cnt[cand]
        return int(cand[int(np.argmin(u))])

    def propose(self, op):
        """Return (slots, keys, labels, used) or None if not applicable."""
        cand = self._propose(op)
        if cand is not None and self.frozen:
            if any(int(self.mem.label[s]) in self.frozen for s in cand[0]):
                return None                          # would touch a frozen class
        if cand is not None and self.anchor is not None and not self._within_anchor(cand):
            return None
        return cand

    def _within_anchor(self, cand):
        slots, keys, labels, used = cand
        pos = {int(s): k for k, s in enumerate(self.anchor_slots)}
        for s, k, l, u in zip(slots, keys, labels, used):
            j = pos.get(int(s))
            if j is None: continue                   # a slot learned in this task: free
            if (not u) or int(l) != int(self.anchor_label[j]): return False
            if float(k @ self.anchor[j]) < self.anchor_tau - 1e-12: return False
        return True

    def _propose(self, op):
        mem = self.mem; a = self.alpha
        x, c, p, w = self._pick_context()
        if op == "attract":
            if p < 0: return None
            return self._cand([p], [unit((1 - a) * mem.key[p] + a * x)])
        if op == "attract_centroid":
            # move p toward the MEAN of all current errors for which p is the
            # nearest correct-class prototype (batch-directed mutation)
            if p < 0: return None
            idx = self._err_p.get(p, []) if self.directed else []
            xc = unit(self.Xtr[idx].mean(0)) if len(idx) else x
            return self._cand([p], [unit((1 - a) * mem.key[p] + a * xc)])
        if op == "attract_repel_adaptive":
            # LVQ2.1 pair step with a self-adapted step size: alpha is drawn log-uniformly
            # in [0.05, 1]; with several candidates per attempt the selection picks the
            # step size (ES-style step-size adaptation without a learned sigma)
            if p < 0 or w < 0: return None
            a2 = float(np.exp(self.rng.uniform(np.log(0.05), np.log(1.0))))
            return self._cand([p, w], [unit((1 - a2) * mem.key[p] + a2 * x),
                                       unit(mem.key[w] - a2 * (x - mem.key[w]))])
        if op == "batch_pair":
            # every error of the current pool pulls its nearest correct prototype and
            # pushes its wrong winner at once (the mean direction per prototype), with a
            # step eta = alpha * 2^u, u ~ U(-2, 1): a batch, error-directed LVQ2.1 step
            # proposed as a single mutation and accepted or rejected as a whole
            if self.errors is None or len(self.errors) == 0: return None
            eta = a * float(2.0 ** self.rng.uniform(-2.0, 1.0))
            ei, ep, ew = self._err_i, self._err_pp, self._err_w
            if not self.directed:
                # undirected control: as many random batch samples, each pulling a random
                # same-class prototype and pushing a random other-class prototype
                ei = self.rng.choice(self.batch_idx, len(ei), replace=False) if len(ei) <= len(self.batch_idx) else self.batch_idx
                yi = self.ytr[ei]
                ep = np.array([self.rng.choice(mem.pool(c)[mem.used[mem.pool(c)]]) if mem.used[mem.pool(c)].any() else -1 for c in yi], int)
                others = [np.where(mem.used & (mem.label != c))[0] for c in range(mem.n_classes)]
                ew = np.array([self.rng.choice(others[c]) for c in yi], int)
            Xe = self.Xtr[ei]
            delta = np.zeros_like(mem.key); cnt = np.zeros(mem.capacity)
            okp = ep >= 0
            np.add.at(delta, ep[okp], Xe[okp] - mem.key[ep[okp]]); np.add.at(cnt, ep[okp], 1)
            np.add.at(delta, ew, -(Xe - mem.key[ew])); np.add.at(cnt, ew, 1)
            slots = np.where(cnt > 0)[0]
            if slots.size == 0: return None
            keys = mem.key[slots] + eta * delta[slots] / cnt[slots, None]
            keys /= np.linalg.norm(keys, axis=1, keepdims=True) + 1e-12
            return self._cand(slots, keys)
        if op == "repel":
            if w < 0: return None
            return self._cand([w], [unit(mem.key[w] - a * (x - mem.key[w]))])
        if op == "attract_repel":
            if p < 0 or w < 0: return None
            return self._cand([p, w], [unit((1 - a) * mem.key[p] + a * x),
                                       unit(mem.key[w] - a * (x - mem.key[w]))])
        if op == "replace":
            if p < 0: return None
            return self._cand([p], [x.copy()])
        if op == "split":
            pool = mem.pool(c); free = pool[~mem.used[pool]]
            if free.size:                            # spare capacity: just spawn
                return self._cand([int(free[0])], [x.copy()], used=[True])
            q = self._weakest(c, exclude=(p,))
            if q < 0: return None
            return self._cand([q], [x.copy()])
        if op == "merge":
            pool = mem.pool(c); pu = pool[mem.used[pool]]
            if pu.size < 2: return None
            K = mem.key[pu]; G = K @ K.T; np.fill_diagonal(G, -np.inf)
            i, j = np.unravel_index(int(np.argmax(G)), G.shape)
            s1, s2 = int(pu[i]), int(pu[j])
            n1, n2 = max(mem.cnt[s1], 1), max(mem.cnt[s2], 1)
            merged = unit((n1 * mem.key[s1] + n2 * mem.key[s2]) / (n1 + n2))
            return self._cand([s1, s2], [merged, x.copy()])
        if op == "redistribute":
            # donor: least useful used slot of a class that keeps >= min_slots
            counts = np.bincount(mem.label[mem.used], minlength=mem.n_classes)
            ok = np.where(mem.used & (mem.label != c) &
                          (counts[mem.label] > self.min_slots))[0]
            if self.frozen:
                ok = np.array([q for q in ok if int(mem.label[q]) not in self.frozen], int)
            if ok.size == 0: return None
            u = self.util[ok] + 1e-3 * mem.cnt[ok]
            q = int(ok[int(np.argmin(u))])
            return self._cand([q], [x.copy()], labels=[c])
        raise ValueError(op)

    def _cand(self, slots, keys, labels=None, used=None):
        slots = np.array(slots, dtype=int)
        keys = np.array(keys)
        labels = self.mem.label[slots].copy() if labels is None else np.array(labels)
        used = np.ones(len(slots), dtype=bool) if used is None else np.array(used)
        return slots, keys, labels, used

    # ---- selection ---------------------------------------------------------------
    def _passes_protection(self, per_class_new):
        if not self.protect:
            return True
        old = self.fit[2]
        for c in self.protect:
            if np.isnan(old[c]) or np.isnan(per_class_new[c]):
                continue
            if per_class_new[c] < old[c] - self.delta - 1e-12:
                return False
        return True

    def step(self):
        if self._since_refresh >= self.refresh or self.errors is None:
            self._refresh()
        self._since_refresh += 1
        self.n_attempt += 1
        best = None; best_fit = None; best_op = None
        ops_used = []
        for _ in range(self.n_candidates):
            op = self.ops[self.rng.integers(len(self.ops))]
            cand = self.propose(op)
            if cand is None:
                continue
            self.proposed_ops[op] += 1; ops_used.append(op)
            undo = self.ev.apply(*cand)
            fit = self.ev.current()
            self.ev.revert(undo)
            if best_fit is None or better(fit, best_fit, "acc_margin"):
                best, best_fit, best_op = cand, fit, op
        accepted = False
        if best is not None and better(best_fit, self.fit, self.select_mode) \
                and best_fit[0] >= self.fit[0] + self.min_gain - 1e-12 \
                and self._passes_protection(best_fit[2]):
            if self.conf is not None:                # two-stage confirmation
                undo = self.conf.apply(*best)
                cf = self.conf.current()
                if cf[0] < self.conf_fit[0] - 1e-12:
                    self.conf.revert(undo)
                    self.history.append((self.n_attempt, best_op, False, self.fit[0], self.fit[1]))
                    return False
                self.conf_fit = cf
            self.ev.apply(*best)
            slots = best[0]
            self.mem.cnt[slots] = np.where(best_op in ("attract", "repel", "attract_repel", "attract_repel_adaptive", "batch_pair", "attract_centroid"),
                                           self.mem.cnt[slots] + 1, 1)
            self.fit = best_fit; accepted = True
            self.n_accept += 1; self.accepted_ops[best_op] += 1
            self.util[slots] = np.maximum(self.util[slots], 1)   # fresh node: not weakest
        self.history.append((self.n_attempt, best_op, accepted, self.fit[0], self.fit[1]))
        return accepted

    def run(self, n_attempts, log_every=0, tag="", monitor=None, monitor_every=250):
        t0 = time.time()
        for i in range(n_attempts):
            self.step()
            if monitor is not None and ((i + 1) % monitor_every == 0 or i == 0):
                monitor(self, i + 1)
            if log_every and (i + 1) % log_every == 0:
                print("  [%s] attempt %d acc_sel=%.4f accepted=%d" %
                      (tag, i + 1, self.fit[0], self.n_accept), flush=True)
        self.wall = time.time() - t0
        return self

    def summary(self):
        return dict(n_attempt=self.n_attempt, n_accept=self.n_accept,
                    accept_rate=self.n_accept / max(self.n_attempt, 1),
                    sel_acc=float(self.fit[0]),
                    dots=int(self.ev.dots + (self.conf.dots if self.conf is not None else 0)),
                    wall=getattr(self, "wall", None),
                    accepted_ops={k: v for k, v in self.accepted_ops.items() if v},
                    proposed_ops={k: v for k, v in self.proposed_ops.items() if v},
                    alloc=np.bincount(self.mem.label[self.mem.used],
                                      minlength=self.mem.n_classes).tolist())


def evolve(mem, Xtr, ytr, Xsel, ysel, n_attempts, **kw):
    ev = Evolver(mem, Xtr, ytr, Xsel, ysel, **kw)
    ev.run(n_attempts)
    return mem, ev
