"""
EXP-D2 — Position Dimensionality x Locality Sweep (cube vs sphere)
===================================================================

PRE-REGISTRATION (written before any run — do not edit after results exist)
---------------------------------------------------------------------------
Question
    Stage 1 closed a negative: 3-D coordinate routing recovers ~10% of
    exact-cosine recall. That conflates THREE things:
        (a) position dimensionality is too low (3 vs 768),
        (b) too many concepts share ONE global reference frame,
        (c) position carries no retrieval signal at all.
    Thousand-Brains systems (Hawkins et al., Neural Computation 2026) make
    (b) the live hypothesis: each cortical learning module anchors features
    to poses in its OWN local reference frame, never one global space.
    This experiment crosses position dimension with points-per-frame to
    separate (a), (b) and (c).

Design
    2 substrates x 5 position dims x 4 locality levels x 3 seeds = 120 cells.
    Total storage is HELD CONSTANT at --n points in every cell. Only the
    partition into local frames changes. n_per_frame = n means one global
    frame — i.e. the original Stage 1 configuration.

Hypotheses
    H_dim      : recall rises with position dimension.
    H_local    : recall rises as n_per_frame FALLS (TBT prediction).
    H_null     : recall flat on both axes — position carries no signal and
                 Stage 1 is structural.

THE CONFOUND, AND HOW IT IS CONTROLLED
    Frames are assigned by online spherical k-means on embeddings. That
    partition ALONE improves retrieval, with no geometry involved. So a
    MultiCube win over global IVF would prove nothing about position.
    The decisive comparison is therefore the position ablation:

        routing_position : frame selection -> landmark position estimate
                           -> nearest-in-position candidates -> cosine
        routing_random   : frame selection -> RANDOM candidates from the
                           same frames -> cosine        (identical budget,
                                                         position deleted)

    routing_position minus routing_random is the entire contribution of
    spatial position. If it is ~0, position is decorative at every
    dimensionality and every locality, and no substrate shape rescues it.

Go / No-Go (fixed in advance)
    GO      : position_delta >= 0.05 recall AND routing_position >= 0.80 of
              the exact-cosine ceiling, on >= 2 of 3 seeds, in some cell.
    PARTIAL : position_delta >= 0.05 somewhere but the ceiling bar is missed.
    NO-GO   : position_delta < 0.05 everywhere. Report plainly. DO NOT tune
              pos_lr, thresholds or budgets to rescue the curve.

    A positive control (--positive_control) must reach at least PARTIAL, or
    the measurement is broken and a NO-GO on real data is uninterpretable.

Author: Ivelin Likov (SAGE). Gradient-free throughout — no backprop.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


# ────────────────────────────────────────────────────────────────────
# Project root (location-independent, per project convention)
# ────────────────────────────────────────────────────────────────────

MARKERS = ("findings.md", "cube_core_v3_torch.py", "MEMORY.md", ".git")


def find_project_root(start: Path) -> Path:
    cur = start.resolve()
    for candidate in [cur, *cur.parents]:
        if any((candidate / m).exists() for m in MARKERS):
            return candidate
    return cur


ROOT = find_project_root(Path(__file__).parent)
RESULTS_DIR = ROOT / "results_substrates"
RESULTS_DIR.mkdir(exist_ok=True)


# ────────────────────────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────────────────────────

POS_DIMS = [3, 8, 16, 32, 64]
LOCALITY = [64, 256, 1024, 4096]      # points per local frame
SUBSTRATES = ["cube", "sphere"]
SEEDS = [0, 1, 2]

N_POINTS = 4096
TOP_K = 10
N_QUERIES = 500

TRAIN_STEPS = 2000
BATCH_SIZE = 32
ALPHA = 0.01
G_BASE = 0.003
COHESION_EVERY = 5
SIM_THRESHOLD = 0.3
POS_LR = 0.02

PROBE_FRACTION = 0.10     # embeddings dotted per query, as fraction of n


# ────────────────────────────────────────────────────────────────────
# Data
# ────────────────────────────────────────────────────────────────────

def make_clustered(n, dim, n_clusters, spread, seed, device):
    """POSITIVE CONTROL: data with genuine cluster structure."""
    g = torch.Generator(device="cpu").manual_seed(seed + 999)
    cent = F.normalize(torch.randn(n_clusters, dim, generator=g), p=2, dim=1)
    who = torch.randint(0, n_clusters, (n,), generator=g)
    v = cent[who] + spread * torch.randn(n, dim, generator=g)
    return F.normalize(v, p=2, dim=1).to(device)


CACHE_NAMES = ("embeddings_cache.npz", "nomic_cache.json",
               "nomic_vocab_cache.json")


def _load_any(path: Path):
    try:
        if path.suffix == ".npz":
            return _load_npz(path)
        if path.suffix == ".npy":
            return np.load(path).astype(np.float32)
        return _load_json(path)
    except Exception as exc:
        print(f"[data]   could not parse {path.name}: {exc}")
        return None


def load_embeddings(n, synthetic, synth_dim, seed, device, cache=None):
    """
    Resolution: --cache path if given, else search the project root AND its
    subfolders for the known cache names. Reports every candidate it sees.
    """
    if not synthetic:
        if cache:
            candidates = [Path(cache)]
        else:
            candidates = [p for name in CACHE_NAMES
                          for p in sorted(ROOT.rglob(name))
                          if "venv" not in p.parts]
        best, sizes = None, []
        for path in candidates:
            if not path.exists():
                print(f"[data]   {path} does not exist")
                continue
            arr = _load_any(path)
            if arr is None or arr.ndim != 2:
                continue
            print(f"[data]   found {path.relative_to(ROOT) if ROOT in path.parents else path}"
                  f"  shape={arr.shape}")
            sizes.append(len(arr))
            if len(arr) >= n and best is None:
                best = (path, arr)
        if best is not None:
            path, arr = best
            print(f"[data] using {path.name}: {arr.shape}")
            v = torch.tensor(arr[:n], dtype=torch.float32, device=device)
            return F.normalize(v, p=2, dim=1), True
        biggest = max(sizes, default=0)
        hint = (f" Largest cache has {biggest} vectors — rerun with "
                f"--n {biggest}." if biggest else
                " No cache files found at all — pass --cache <path>.")
        raise SystemExit(
            f"[data] No embedding cache with >= {n} vectors under {ROOT}."
            + hint + " Refusing to silently fall back to synthetic data.")
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(n, synth_dim, generator=g).to(device)
    return F.normalize(v, p=2, dim=1), False


def _load_npz(path):
    with np.load(path, allow_pickle=True) as z:
        for key in ("embeddings", "vectors", "emb", "X"):
            if key in z.files:
                return np.asarray(z[key], dtype=np.float32)
        for key in z.files:
            a = np.asarray(z[key])
            if a.ndim == 2 and a.dtype.kind == "f":
                return a.astype(np.float32)
    return None


def _load_json(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        for key in ("embeddings", "vectors", "emb"):
            if key in obj:
                return np.asarray(obj[key], dtype=np.float32)
        obj = list(obj.values())   # {word: vector}
    return np.asarray(obj, dtype=np.float32)


# ────────────────────────────────────────────────────────────────────
# Frame partition (online spherical k-means — the honest label-free rule)
# ────────────────────────────────────────────────────────────────────

def spherical_kmeans(emb: torch.Tensor, k: int, seed: int, iters: int = 15):
    g = torch.Generator(device="cpu").manual_seed(seed + 77)
    perm = torch.randperm(emb.shape[0], generator=g)[:k].to(emb.device)
    cent = emb[perm].clone()
    for _ in range(iters):
        assign = (emb @ cent.T).argmax(dim=1)
        new = torch.zeros_like(cent)
        new.index_add_(0, assign, emb)
        norms = new.norm(dim=1, keepdim=True)
        alive = norms.squeeze(1) > 1e-6
        cent[alive] = new[alive] / norms[alive]
    return (emb @ cent.T).argmax(dim=1), cent


# ────────────────────────────────────────────────────────────────────
# Substrate — now a set of LOCAL reference frames
# ────────────────────────────────────────────────────────────────────

class Substrate:
    """
    n points, each with a unit-norm embedding and a position inside its own
    local frame. Frames are independent coordinate systems: gravity acts
    only within a frame, and positions are never compared across frames.

    cube   : positions in the unit ball, Euclidean distance.
    sphere : positions on the unit sphere, geodesic (angular) distance.
    n_per_frame == n reproduces the original single global cube.
    """

    def __init__(self, kind, data, pos_dim, n_per_frame, seed, device):
        assert kind in SUBSTRATES
        self.kind = kind
        self.device = device
        self.pos_dim = pos_dim
        self.n = data.shape[0]
        self.n_per_frame = n_per_frame
        self.n_frames = max(1, round(self.n / n_per_frame))

        g = torch.Generator(device="cpu").manual_seed(seed + 1000)
        self.embeddings = data.clone()

        # local frames
        if self.n_frames == 1:
            self.frame = torch.zeros(self.n, dtype=torch.long, device=device)
            self.frame_centroid = F.normalize(
                self.embeddings.mean(0, keepdim=True), p=2, dim=1)
        else:
            self.frame, self.frame_centroid = spherical_kmeans(
                self.embeddings, self.n_frames, seed)

        raw = torch.randn(self.n, pos_dim, generator=g).to(device)
        if kind == "sphere":
            self.positions = F.normalize(raw, p=2, dim=1)
        else:
            direction = F.normalize(raw, p=2, dim=1)
            u = torch.rand(self.n, 1, generator=g).to(device) ** (1.0 / pos_dim)
            self.positions = direction * u

        self.initial_positions = self.positions.clone()
        self.gravity = G_BASE * (self.n / 32768.0)
        self.pos_lr = POS_LR
        self.gravity_calls = 0
        self.gravity_fires = 0

    # -- geometry -----------------------------------------------------

    def pos_dist(self, a, b):
        if self.kind == "sphere":
            cos = F.normalize(a, p=2, dim=1) @ F.normalize(b, p=2, dim=1).T
            return torch.arccos(cos.clamp(-1 + 1e-7, 1 - 1e-7))
        return torch.cdist(a, b)

    def _reproject(self):
        if self.kind == "sphere":
            self.positions = F.normalize(self.positions, p=2, dim=1)
        else:
            norms = self.positions.norm(dim=1, keepdim=True).clamp(min=1e-8)
            self.positions = torch.where(norms > 1.0,
                                         self.positions / norms,
                                         self.positions)

    # -- gradient-free writes -----------------------------------------

    def write_batch(self, queries, targets, step):
        sims = self.embeddings @ queries.T
        scores = F.softmax(sims / 0.1, dim=0)
        top_scores, top_idx = torch.topk(scores, TOP_K, dim=0)

        grad = torch.zeros_like(self.embeddings)
        weight = torch.zeros(self.n, 1, device=self.device)
        flat_idx = top_idx.reshape(-1)
        flat_w = top_scores.reshape(-1, 1)
        tgt = targets.unsqueeze(0).expand(TOP_K, -1, -1).reshape(
            -1, targets.shape[1])

        grad.index_add_(0, flat_idx, flat_w * (tgt - self.embeddings[flat_idx]))
        weight.index_add_(0, flat_idx, flat_w)

        touched = weight.squeeze(1) > 0
        if touched.any():
            upd = grad[touched] / weight[touched].clamp(min=1e-8)
            self.embeddings[touched] += ALPHA * upd
            self.embeddings = F.normalize(self.embeddings, p=2, dim=1)

        if step % COHESION_EVERY == 0 and touched.any():
            self._gravity(torch.nonzero(touched).squeeze(1))

    def _gravity(self, active, m: int = 8):
        """
        Gravity acts WITHIN a frame only. Cross-frame pulls are masked out,
        because two frames are different coordinate systems.
        """
        sem = self.embeddings[active] @ self.embeddings.T
        sem.scatter_(1, active.unsqueeze(1), -2.0)
        same = self.frame[active].unsqueeze(1) == self.frame.unsqueeze(0)
        sem = sem.masked_fill(~same, -2.0)

        top_sim, top_j = torch.topk(sem, m, dim=1)
        fired = top_sim > SIM_THRESHOLD
        self.gravity_calls += fired.numel()
        self.gravity_fires += int(fired.sum().item())

        delta = self.positions[top_j] - self.positions[active].unsqueeze(1)
        pull = (fired.unsqueeze(2).float() * top_sim.unsqueeze(2) * delta
                ).sum(dim=1)
        self.positions[active] += self.pos_lr * pull
        self._reproject()

    def refresh_centroids(self):
        """Frames keep their membership (positions live inside them), but
        centroids must reflect the TRAINED embeddings. Without this, frame
        selection uses stale centroids while global IVF re-clusters the
        trained embeddings — an unfair advantage to the baseline."""
        new = torch.zeros(self.n_frames, self.embeddings.shape[1],
                          device=self.device)
        new.index_add_(0, self.frame, self.embeddings)
        norms = new.norm(dim=1, keepdim=True)
        alive = norms.squeeze(1) > 1e-6
        self.frame_centroid = self.frame_centroid.clone()
        self.frame_centroid[alive] = new[alive] / norms[alive]

    def displacement(self) -> float:
        return float(self.pos_dist(self.positions, self.initial_positions)
                     .diagonal().mean().item())


# ────────────────────────────────────────────────────────────────────
# Retrieval
# ────────────────────────────────────────────────────────────────────

def exact_topk(sub, queries, k):
    return torch.topk(queries @ sub.embeddings.T, k, dim=1).indices


def _frame_candidates(sub, queries, n_frames_probed):
    """Pick frames by centroid cosine. Cost = n_frames dots."""
    fs = queries @ sub.frame_centroid.T
    return torch.topk(fs, min(n_frames_probed, sub.frame_centroid.shape[0]),
                      dim=1).indices


def route(sub, queries, k, budget, use_position: bool, seed: int):
    """
    Frame selection, then candidate selection within the chosen frames.

    use_position=True  -> candidates are nearest in the local position space,
                          after estimating the query's position from a small
                          landmark set inside those frames.
    use_position=False -> candidates drawn at random from the same frames.
                          IDENTICAL budget. This is the position ablation.
    """
    q_n = len(queries)
    n_frames_probed = max(1, min(sub.n_frames,
                                 round(sub.n_frames * PROBE_FRACTION)))
    frames = _frame_candidates(sub, queries, n_frames_probed)

    spent_frames = sub.n_frames if sub.n_frames > 1 else 0
    remaining = max(2 * k, budget - spent_frames)
    n_landmarks = remaining // 4 if use_position else 0
    n_candidates = remaining - n_landmarks

    g = torch.Generator(device="cpu").manual_seed(seed + 31)
    out = torch.zeros(q_n, k, dtype=torch.long, device=sub.device)

    for qi in range(q_n):
        pool = torch.nonzero(
            torch.isin(sub.frame, frames[qi])).squeeze(1)
        if pool.numel() == 0:
            pool = torch.arange(sub.n, device=sub.device)

        if use_position and pool.numel() > n_candidates:
            lm = pool[torch.linspace(0, pool.numel() - 1,
                                     min(n_landmarks, pool.numel()),
                                     device=sub.device).long()]
            w = F.softmax((sub.embeddings[lm] @ queries[qi]) / 0.1, dim=0)
            q_pos = (w.unsqueeze(1) * sub.positions[lm]).sum(0, keepdim=True)
            if sub.kind == "sphere":
                q_pos = F.normalize(q_pos, p=2, dim=1)
            d = sub.pos_dist(q_pos, sub.positions[pool]).squeeze(0)
            cand = pool[torch.topk(-d, min(n_candidates, pool.numel())).indices]
        else:
            take = min(n_candidates, pool.numel())
            pick = torch.randperm(pool.numel(), generator=g)[:take]
            cand = pool[pick.to(sub.device)]

        sims = sub.embeddings[cand] @ queries[qi]
        take = min(k, cand.numel())
        sel = cand[torch.topk(sims, take).indices]
        if take < k:
            sel = torch.cat([sel, sel[-1].repeat(k - take)])
        out[qi] = sel

    return out, spent_frames + n_landmarks + n_candidates


def global_ivf(sub, queries, k, budget, seed):
    """Flat baseline: no frames, no position. Global k-means IVF."""
    n_clusters = max(8, int(math.sqrt(sub.n)))
    assign, cent = spherical_kmeans(sub.embeddings, n_clusters, seed)
    nprobe = max(1, round(((budget - n_clusters) / sub.n) * n_clusters))
    probe = torch.topk(queries @ cent.T, min(nprobe, n_clusters), dim=1).indices

    out = torch.zeros(len(queries), k, dtype=torch.long, device=sub.device)
    for qi in range(len(queries)):
        cand = torch.nonzero(torch.isin(assign, probe[qi])).squeeze(1)
        if cand.numel() == 0:
            cand = torch.arange(k, device=sub.device)
        sims = sub.embeddings[cand] @ queries[qi]
        take = min(k, cand.numel())
        sel = cand[torch.topk(sims, take).indices]
        if take < k:
            sel = torch.cat([sel, sel[-1].repeat(k - take)])
        out[qi] = sel
    return out, n_clusters + int(nprobe * sub.n / n_clusters)


def recall_at_k(pred, truth):
    hits = [len(set(p.tolist()) & set(t.tolist())) for p, t in zip(pred, truth)]
    return float(np.mean(hits) / truth.shape[1])


def neighbour_spread(sub, m: int = 5, sample: int = 512):
    """Mean IN-FRAME position distance to top-m semantic neighbours."""
    idx = torch.randperm(sub.n, device=sub.device)[:min(sample, sub.n)]
    sem = sub.embeddings[idx] @ sub.embeddings.T
    sem.scatter_(1, idx.unsqueeze(1), -2.0)
    same = sub.frame[idx].unsqueeze(1) == sub.frame.unsqueeze(0)
    sem = sem.masked_fill(~same, -2.0)
    nb = torch.topk(sem, m, dim=1).indices
    d = sub.pos_dist(sub.positions[idx], sub.positions)
    return float(torch.gather(d, 1, nb).mean().item())


# ────────────────────────────────────────────────────────────────────
# One cell
# ────────────────────────────────────────────────────────────────────

@dataclass
class CellResult:
    substrate: str
    pos_dim: int
    n_per_frame: int
    n_frames: int
    seed: int
    routing_position: float
    routing_random: float
    position_delta: float
    global_ivf: float
    neighbour_spread: float
    gravity_fire_rate: float
    position_displacement: float
    budget_position: int
    budget_random: int
    budget_ivf: int
    budget_ratio_ivf: float
    seconds: float


def run_cell(kind, pos_dim, n_per_frame, seed, data, device,
             steps) -> CellResult:
    t0 = time.time()
    torch.manual_seed(seed)
    n, embed_dim = data.shape
    sub = Substrate(kind, data, pos_dim, n_per_frame, seed, device)

    g = torch.Generator(device="cpu").manual_seed(seed)
    for step in range(1, steps + 1):
        pick = torch.randint(0, n, (BATCH_SIZE,), generator=g).to(device)
        q = data[pick]
        noisy = F.normalize(q + 0.1 * F.normalize(torch.randn_like(q),
                                                  p=2, dim=1), p=2, dim=1)
        sub.write_batch(noisy, q, step)

    sub.refresh_centroids()

    qidx = torch.randperm(n, device=device)[:min(N_QUERIES, n)]
    queries = F.normalize(
        data[qidx] + 0.15 * F.normalize(
            torch.randn(len(qidx), embed_dim, device=device), p=2, dim=1),
        p=2, dim=1)

    truth = exact_topk(sub, queries, TOP_K)

    # IVF's nprobe is discrete, so its spend can't hit an arbitrary target.
    # Run it first, then hand routing EXACTLY the same number of dots.
    ivf_pred, b_ivf = global_ivf(sub, queries, TOP_K,
                                 int(PROBE_FRACTION * n), seed)
    budget = b_ivf

    pos_pred, b_pos = route(sub, queries, TOP_K, budget, True, seed)
    rnd_pred, b_rnd = route(sub, queries, TOP_K, budget, False, seed)

    r_pos = recall_at_k(pos_pred, truth)
    r_rnd = recall_at_k(rnd_pred, truth)

    return CellResult(
        substrate=kind, pos_dim=pos_dim, n_per_frame=n_per_frame,
        n_frames=sub.n_frames, seed=seed,
        routing_position=round(r_pos, 4),
        routing_random=round(r_rnd, 4),
        position_delta=round(r_pos - r_rnd, 4),
        global_ivf=round(recall_at_k(ivf_pred, truth), 4),
        neighbour_spread=round(neighbour_spread(sub), 4),
        gravity_fire_rate=round(sub.gravity_fires /
                                max(1, sub.gravity_calls), 4),
        position_displacement=round(sub.displacement(), 4),
        budget_position=b_pos, budget_random=b_rnd, budget_ivf=b_ivf,
        budget_ratio_ivf=round(b_ivf / max(1, b_pos), 3),
        seconds=round(time.time() - t0, 2))


# ────────────────────────────────────────────────────────────────────
# Verdict
# ────────────────────────────────────────────────────────────────────

def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def verdict(results):
    out = {}
    for kind in SUBSTRATES:
        rows = [r for r in results if r.substrate == kind]
        if not rows:
            continue

        dims = sorted({r.pos_dim for r in rows})
        dim_means = [float(np.mean([r.routing_position for r in rows
                                    if r.pos_dim == d])) for d in dims]
        locs = sorted({r.n_per_frame for r in rows})
        loc_means = [float(np.mean([r.routing_position for r in rows
                                    if r.n_per_frame == L])) for L in locs]

        go_cells = []
        for d in dims:
            for L in locs:
                cell = [r for r in rows
                        if r.pos_dim == d and r.n_per_frame == L]
                ok = sum(1 for r in cell
                         if r.position_delta >= 0.05
                         and r.routing_position >= 0.80)
                if ok >= 2:
                    go_cells.append({"pos_dim": d, "n_per_frame": L})

        max_delta = max(r.position_delta for r in rows)
        if go_cells:
            call = "GO"
        elif max_delta >= 0.05:
            call = "PARTIAL"
        else:
            call = "NO-GO"

        out[kind] = {
            "verdict": call,
            "max_position_delta": round(max_delta, 4),
            "rho_recall_vs_posdim": round(spearman(dims, dim_means), 3),
            "rho_recall_vs_locality": round(spearman(locs, loc_means), 3),
            "go_cells": go_cells,
            "mean_recall_by_posdim": dict(zip(dims, np.round(dim_means, 4))),
            "mean_recall_by_n_per_frame": dict(
                zip(locs, np.round(loc_means, 4))),
        }
    return out


def make_plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    locs = sorted({r.n_per_frame for r in results})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    for kind, ls in zip(SUBSTRATES, ["-", "--"]):
        rows = [r for r in results if r.substrate == kind]
        for L in locs:
            dims, mu, sd = [], [], []
            for d in POS_DIMS:
                v = [r.routing_position for r in rows
                     if r.pos_dim == d and r.n_per_frame == L]
                if v:
                    dims.append(d)
                    mu.append(np.mean(v))
                    sd.append(np.std(v))
            axes[0].errorbar(dims, mu, yerr=sd, ls=ls, marker="o", capsize=2,
                             label=f"{kind}, {L}/frame")
        dims, delta = [], []
        for d in POS_DIMS:
            v = [r.position_delta for r in rows if r.pos_dim == d]
            if v:
                dims.append(d)
                delta.append(np.mean(v))
        axes[1].plot(dims, delta, ls=ls, marker="s", label=kind)

        sp = []
        for L in locs:
            v = [r.neighbour_spread for r in rows if r.n_per_frame == L]
            sp.append(np.mean(v) if v else np.nan)
        axes[2].plot(locs, sp, ls=ls, marker="^", label=kind)

    ivf = np.mean([r.global_ivf for r in results])
    axes[0].axhline(1.0, ls=":", c="grey", lw=1, label="exact cosine")
    axes[0].axhline(ivf, ls=":", c="crimson", lw=1, label="global IVF")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("position dimension")
    axes[0].set_ylabel(f"routing recall@{TOP_K}")
    axes[0].set_title("Recall vs dimensionality and locality")
    axes[0].legend(fontsize=6, ncol=2)

    axes[1].axhline(0.05, ls="-.", c="green", lw=1, label="GO threshold")
    axes[1].axhline(0.0, c="black", lw=0.8)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("position dimension")
    axes[1].set_ylabel("position minus random (same budget)")
    axes[1].set_title("THE decisive panel: what position adds")
    axes[1].legend(fontsize=7)

    axes[2].set_xscale("log", base=2)
    axes[2].set_xlabel("points per frame")
    axes[2].set_ylabel("distance to top-5 semantic neighbours")
    axes[2].set_title("Is the local geometry organising?")
    axes[2].legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"[out] {path}")


# ────────────────────────────────────────────────────────────────────

def main():
    global POS_LR
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic_dim", type=int, default=64)
    ap.add_argument("--positive_control", action="store_true")
    ap.add_argument("--n_clusters", type=int, default=40)
    ap.add_argument("--cluster_spread", type=float, default=0.25)
    ap.add_argument("--pos_lr", type=float, default=0.02)
    ap.add_argument("--n", type=int, default=N_POINTS)
    ap.add_argument("--steps", type=int, default=TRAIN_STEPS)
    ap.add_argument("--device", default=None)
    ap.add_argument("--cache", default=None,
                    help="Explicit path to an embeddings .npz/.npy/.json")
    args = ap.parse_args()

    POS_LR = args.pos_lr
    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[env] device={device} n={args.n} steps={args.steps}")

    if args.positive_control:
        data = make_clustered(args.n, args.synthetic_dim, args.n_clusters,
                              args.cluster_spread, 0, device)
        real = False
        print(f"[data] POSITIVE CONTROL: {args.n_clusters} clusters — "
              f"not a real-data result")
    else:
        data, real = load_embeddings(args.n, args.synthetic,
                                     args.synthetic_dim, 0, device,
                                     cache=args.cache)

    locality = [L for L in LOCALITY if L <= args.n] or [args.n]
    if args.n not in locality:
        locality.append(args.n)

    total = len(SUBSTRATES) * len(POS_DIMS) * len(locality) * len(SEEDS)
    t_start = time.time()
    results = []
    for kind in SUBSTRATES:
        for pos_dim in POS_DIMS:
            for L in locality:
                for seed in SEEDS:
                    r = run_cell(kind, pos_dim, L, seed, data, device,
                                 args.steps)
                    results.append(r)
                    done = len(results)
                    eta = (time.time() - t_start) / done * (total - done)
                    print(f"[{done:3d}/{total}] ETA {eta/60:5.1f}m  "
                          f"{kind:6s} d={pos_dim:2d} L={L:5d} s={seed}  "
                          f"pos={r.routing_position:.3f} "
                          f"rnd={r.routing_random:.3f} "
                          f"Δ={r.position_delta:+.3f}  "
                          f"ivf={r.global_ivf:.3f}  "
                          f"fire={r.gravity_fire_rate:.2f} "
                          f"move={r.position_displacement:.3f} "
                          f"({r.seconds}s)")

    v = verdict(results)
    print("\n=== VERDICT ===")
    for kind, info in v.items():
        print(f"{kind:6s} {info['verdict']:8s} "
              f"max_delta={info['max_position_delta']:+.4f}  "
              f"rho_dim={info['rho_recall_vs_posdim']}  "
              f"rho_local={info['rho_recall_vs_locality']}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    blob = {
        "experiment": "EXP-D2 position dimensionality x locality sweep",
        "real_data": real,
        "positive_control": args.positive_control,
        "config": {"n_points": args.n, "embed_dim": int(data.shape[1]),
                   "pos_dims": POS_DIMS, "locality": locality,
                   "substrates": SUBSTRATES, "seeds": SEEDS, "top_k": TOP_K,
                   "probe_fraction": PROBE_FRACTION,
                   "train_steps": args.steps, "pos_lr": args.pos_lr},
        "verdict": v,
        "results": [asdict(r) for r in results],
    }
    jpath = RESULTS_DIR / f"exp_d2_posdim_locality_{stamp}.json"
    jpath.write_text(json.dumps(blob, indent=2, default=float))
    print(f"[out] {jpath}")
    make_plot(results, RESULTS_DIR / f"exp_d2_posdim_locality_{stamp}.png")


if __name__ == "__main__":
    main()
