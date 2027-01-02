"""Evaluation metrics: accuracy, macro-F1, per-class accuracy, continual-learning
metrics (ACC, BWT, FWT, forgetting), latency."""
import time
import numpy as np
from sklearn.metrics import f1_score


def evaluate(mem, X, y, n_classes=None):
    if n_classes is None:
        n_classes = getattr(mem, "n_classes", int(y.max()) + 1)
    t0 = time.perf_counter()
    pred = mem.predict(X)
    lat = (time.perf_counter() - t0) / len(y) * 1e6          # microseconds / sample
    acc = float(np.mean(pred == y))
    f1 = float(f1_score(y, pred, average="macro"))
    per_class = [float(np.mean(pred[y == c] == c)) if np.any(y == c) else float("nan")
                 for c in range(n_classes)]
    return dict(acc=acc, macro_f1=f1, per_class=per_class, latency_us=lat, pred=pred)


def cl_metrics(R, chance=None):
    """R[t, j] = accuracy on task j's classes after training task t (T x T).
    ACC = mean_j R[T-1, j]
    BWT = mean_{j<T-1} (R[T-1, j] - R[j, j])               (Lopez-Paz & Ranzato 2017)
    FWT = mean_{j>0} (R[j-1, j] - b_j), b_j = chance accuracy for task j
    FORGET = mean_{j<T-1} ( max_{t<T-1} R[t, j] - R[T-1, j] )  (Chaudhry et al. 2018)"""
    T = R.shape[0]
    acc = float(np.mean(R[T - 1]))
    bwt = float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)])) if T > 1 else 0.0
    if chance is None:
        chance = np.zeros(T)
    fwt = float(np.mean([R[j - 1, j] - chance[j] for j in range(1, T)])) if T > 1 else 0.0
    forget = float(np.mean([R[:T - 1, j].max() - R[T - 1, j] for j in range(T - 1)])) if T > 1 else 0.0
    return dict(ACC=acc, BWT=bwt, FWT=fwt, FORGET=forget)
