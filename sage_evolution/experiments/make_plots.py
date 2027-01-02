"""Figures from the CSV/JSON results. Static PNGs (light surface), palette from
the validated reference set; baselines in neutral grey, SAGE in blue, evolved
SAGE variants in orange/aqua/violet, k-means in dark grey."""
import os, json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS

FIG = os.path.join(RESULTS, "figures"); os.makedirs(FIG, exist_ok=True)
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac",
         green="#008a17", violet="#6a4ce2", red="#ec4647", grey="#9c9c9c", dark="#444444",
         text="#191919", text2="#666666", grid="#e6e6e6")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": C["text2"], "axes.labelcolor": C["text"],
                     "xtick.color": C["text2"], "ytick.color": C["text2"], "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


PRETTY = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar10": "CIFAR-10, PCA-64 pixels",
          "cifar100": "CIFAR-100, PCA-64 pixels", "cifar10_rc": "CIFAR-10, random-conv features",
          "cifar100_rc": "CIFAR-100, random-conv features"}


def color_for(method):
    if "Evo-v2-random" in method or "+Evo-random" in method: return C["yellow"]
    if "Evo-v2" in method: return C["red"]
    if "Evo-v1" in method or "+Evo" in method: return C["violet"]
    if method.startswith("SAGE+Full") or "all 7" in method: return C["violet"]
    if method.startswith("SAGE+Struct"): return C["aqua"]
    if method.startswith("SAGE+EDDN") or "EDDN" in method: return C["orange"]
    if method.startswith("SAGE+Rand") or "random" in method: return C["yellow"]
    if method.startswith("SAGE"): return C["blue"]
    if method.startswith("KMeans"): return C["dark"]
    if method.startswith("LVQ1"): return C["green"]
    if method.startswith("GLVQ"): return C["magenta"]
    return C["grey"]


def ci95(x):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    b = rng.choice(x, (5000, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def dotplot(ax, df, col, order, title, xlabel, ref=None):
    ys = np.arange(len(order))
    for y, m in zip(ys, order):
        mean, lo, hi = ci95(df[df.method == m][col] * 100)
        ax.plot([lo, hi], [y, y], color=color_for(m), lw=2, solid_capstyle="round")
        ax.plot(mean, y, "o", color=color_for(m), ms=5)
        ax.text(hi + 0.15, y, "%.2f" % mean, va="center", fontsize=7.5, color=C["text"])
    if ref is not None:
        ax.axvline(ref, color=C["dark"], lw=1, ls="--", alpha=0.6)
    ax.set_yticks(ys); ax.set_yticklabels(order, fontsize=8); ax.invert_yaxis()
    ax.set_title(title, fontsize=9.5, loc="left", color=C["text"]); ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=C["grid"], lw=0.6); ax.set_axisbelow(True)


def fig_main(dataset="mnist", tag=""):
    p = os.path.join(RESULTS, "exp03_%s_main%s_runs.csv" % (dataset, tag))
    if not os.path.exists(p): return
    df = pd.read_csv(p)
    caps = sorted(df.capacity.unique())
    order = ["SAGE", "NCM-multi", "KMeans", "LVQ1", "GLVQ", "SAGE+Rand", "SAGE+EDDN(a=0.05)", "SAGE+EDDN(a=0.10)",
             "SAGE+EDDN(a=0.20)", "SAGE+EDDN(a=0.30)", "SAGE+EDDN(a=0.50)", "SAGE+EDDN-nosel", "SAGE+Struct",
             "SAGE+Full", "KMeans+Full"]
    order = [m for m in order if m in set(df.method)]
    fig, axes = plt.subplots(1, len(caps), figsize=(4.2 * len(caps), 5.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cap in zip(axes, caps):
        d = df[df.capacity == cap]
        ref = d[d.method == "KMeans"].test_acc.mean() * 100
        dotplot(ax, d, "test_acc", order, "capacity %d slots (%d/class)" % (cap, cap // 10),
                "test accuracy % (mean, 95% bootstrap CI over seeds)", ref=ref)
    n = df.seed.nunique()
    fig.suptitle("%s, offline protocol, %d seeds. Dashed line = per-class k-means." % (PRETTY.get(dataset, dataset.upper()), n),
                 fontsize=10, x=0.02, ha="left", color=C["text"])
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_%s_main%s.png" % (dataset, tag))); plt.close(fig)
    # alpha sweep
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for i, cap in enumerate(caps):
        d = df[df.capacity == cap]
        xs, ms = [], []
        for a in (0.05, 0.10, 0.20, 0.30, 0.50):
            v = d[d.method == "SAGE+EDDN(a=%.2f)" % a].test_acc
            if len(v): xs.append(a); ms.append(v.mean() * 100)
        col = [C["blue"], C["orange"], C["aqua"]][i % 3]
        ax.plot(xs, ms, "-o", color=col, lw=2, ms=5)
        ax.text(xs[-1] + 0.01, ms[-1], "cap %d" % cap, color=col, fontsize=8, va="center")
        km = d[d.method == "KMeans"].test_acc.mean() * 100
        ax.axhline(km, color=col, lw=1, ls="--", alpha=0.5)
    ax.set_xlabel("mutation coefficient alpha"); ax.set_ylabel("test accuracy %")
    ax.set_title("SAGE + error-driven attract mutations vs alpha (dashed: k-means)", fontsize=9, loc="left")
    ax.grid(color=C["grid"], lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_%s_alpha_sweep%s.png" % (dataset, tag))); plt.close(fig)


def fig_incremental(dataset="mnist", tag=""):
    p = os.path.join(RESULTS, "exp04_%s_incremental%s_runs.csv" % (dataset, tag))
    if not os.path.exists(p): return
    df = pd.read_csv(p)
    order = ["SGD-MLP", "Replay", "SAGE", "NCM-multi", "KMeans", "KMeans(+buf)", "LVQ1(task)", "SAGE+Rand", "SAGE+EDDN",
             "SAGE+Struct", "SAGE+Struct-frozen", "SAGE+Full-noprotect", "SAGE+Full", "SAGE+Full-frozen"]
    order = [m for m in order if m in set(df.method)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5), sharey=True)
    d = df[df.ordering == "random"]
    dotplot(axes[0], d, "final_acc", order, "final accuracy (all 10 classes)", "accuracy %",
            ref=d[d.method == "KMeans"].final_acc.mean() * 100)
    dotplot(axes[1], d, "first_task_acc", order, "first-task accuracy after all 5 tasks", "accuracy %")
    fig.suptitle("Class-incremental %s (5 tasks x 2 classes, 100 slots), %d random orderings" %
                 (PRETTY.get(dataset, dataset.upper()), d.seed.nunique()), fontsize=10, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_%s_incremental%s.png" % (dataset, tag))); plt.close(fig)


def fig_curves():
    p = os.path.join(RESULTS, "exp05_ablations_curves.csv")
    if not os.path.exists(p): return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    styles = {("val", "val_acc"): (C["orange"], "-", "selection=val: accuracy on val (selection set)"),
              ("val", "test_acc"): (C["orange"], "--", "selection=val: test"),
              ("train", "sel_acc"): (C["blue"], "-", "selection=train: accuracy on train (selection set)"),
              ("train", "test_acc"): (C["blue"], "--", "selection=train: test")}
    for (sel, col), (color, ls, label) in styles.items():
        g = df[df.sel == sel].groupby("attempt")[col].mean() * 100
        ax.plot(g.index, g.values, ls, color=color, lw=2, label=label)
    ax.set_xlabel("mutation attempts"); ax.set_ylabel("accuracy %")
    ax.set_title("Selection-set overfit: accuracy on the set used for acceptance vs test", fontsize=9, loc="left")
    ax.legend(fontsize=7.5, frameon=False); ax.grid(color=C["grid"], lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_budget_curve.png")); plt.close(fig)


def fig_robustness():
    p = os.path.join(RESULTS, "exp07_robustness_runs.csv")
    if not os.path.exists(p): return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, part, xl in zip(axes[:2], ("label_noise", "feature_noise"), ("label-noise rate", "test feature noise std")):
        d = df[df.part == part]
        for m in ["SAGE", "NCM-multi", "KMeans", "LVQ1", "GLVQ", "SAGE+EDDN", "SAGE+Full"]:
            g = d[d.method == m].groupby("level").test_acc.mean() * 100
            ax.plot(g.index, g.values, "-o", color=color_for(m), lw=1.8, ms=4, label=m)
        ax.set_xlabel(xl); ax.set_ylabel("test accuracy %"); ax.grid(color=C["grid"], lw=0.6); ax.set_axisbelow(True)
        ax.set_title(part.replace("_", " "), fontsize=9, loc="left")
        ax.legend(fontsize=6.5, frameon=False, ncol=2)
    d = df[(df.part == "shift") & (df.phase == 2)]
    order = ["SAGE", "NCM-multi", "KMeans-frozen", "KMeans-refit", "LVQ1", "SAGE+EDDN", "SAGE+Full", "SAGE+Full-nostruct"]
    order = [m for m in order if m in set(d.method)]
    ys = np.arange(len(order)); ax = axes[2]
    for y, m in zip(ys, order):
        c = d[d.method == m].clean_acc.mean() * 100; s = d[d.method == m].shifted_acc.mean() * 100
        ax.plot([c], [y], "o", color=color_for(m), ms=6); ax.plot([s], [y], "s", color=color_for(m), ms=6, mfc="white")
        ax.plot([min(c, s), max(c, s)], [y, y], color=color_for(m), lw=1)
    ax.set_yticks(ys); ax.set_yticklabels(order, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("accuracy % after phase 2 (filled = clean test, hollow = shifted test)")
    ax.set_title("covariate shift: retention vs adaptation", fontsize=9, loc="left")
    ax.grid(axis="x", color=C["grid"], lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_robustness.png")); plt.close(fig)


def fig_confirm(runs=(("mnist", 100), ("fashion", 100), ("mnist", 20), ("mnist", 500)), fname="fig_confirm.png"):
    runs = [(d, c) for d, c in runs if os.path.exists(os.path.join(RESULTS, "exp06_confirm_%s_cap%d_runs.csv" % (d, c)))]
    if not runs: return
    order = ["KMeans", "GLVQ-20", "KMeans+GLVQ-20", "SAGE+Evo-random", "SAGE+Evo", "KMeans+Evo"]
    fig, axes = plt.subplots(1, len(runs), figsize=(3.4 * len(runs) + 0.5, 3.3), squeeze=False)
    for ax, (d, c) in zip(axes[0], runs):
        df = pd.read_csv(os.path.join(RESULTS, "exp06_confirm_%s_cap%d_runs.csv" % (d, c)))
        ref = df[df.method == "KMeans"].test_acc.mean() * 100
        dotplot(ax, df, "test_acc", order, "%s, %d slots, %d fresh seeds\noriginal SAGE write: %.2f" % (
            PRETTY.get(d, d), c, df.seed.nunique(), df[df.method == "SAGE"].test_acc.mean() * 100),
                "test accuracy %", ref=ref)
        lo = df[df.method != "SAGE"].test_acc.min() * 100; hi = df.test_acc.max() * 100
        ax.set_xlim(lo - 0.5, hi + 0.9)
    for ax in axes[0][1:]: ax.set_yticklabels([])
    fig.suptitle("Confirmation of the ablation-selected configuration on fresh seeds (100+)\n"
                 "dot = mean, bar = 95% bootstrap CI, dashed = per-class k-means; violet = directed evolution, yellow = undirected control",
                 fontsize=8.5, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_opsv2():
    runs = [(d, c) for d, c in (("mnist", 100), ("cifar10", 100), ("fashion", 100), ("mnist", 500), ("mnist", 20), ("cifar10_rc", 100), ("cifar100", 500))
            if os.path.exists(os.path.join(RESULTS, "exp10_opsv2_%s_cap%d_runs.csv" % (d, c)))]
    if not runs: return
    order = ["KMeans", "GLVQ-20", "KMeans+GLVQ-20", "Evo-v1", "Evo-v2-random", "Evo-v2-500", "Evo-v2", "KMeans+Evo-v2", "GLVQ-20+Evo-v2"]
    n = len(runs); cols = min(n, 4); rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols + 0.5, 3.2 * rows + 0.4), squeeze=False)
    for k, (d, c) in enumerate(runs):
        ax = axes[k // cols][k % cols]
        df = pd.read_csv(os.path.join(RESULTS, "exp10_opsv2_%s_cap%d_runs.csv" % (d, c)))
        ref = df[df.method == "KMeans"].test_acc.mean() * 100
        dotplot(ax, df, "test_acc", [m for m in order if m in set(df.method)], "%s, %d slots, %d seeds" % (PRETTY.get(d, d), c, df.seed.nunique()),
                "test accuracy %", ref=ref)
        lo = df[df.method != "SAGE"].test_acc.min() * 100; hi = df.test_acc.max() * 100; ax.set_xlim(lo - 0.5, hi + (hi - lo) * 0.35 + 0.5)
        if k % cols: ax.set_yticklabels([])
    for k in range(n, rows * cols): axes[k // cols][k % cols].axis("off")
    fig.suptitle("Second-generation operators: Evo-v2 = Evo-v1 + adaptive pair step + batch pair step (red); yellow = undirected control; dashed = k-means",
                 fontsize=8.5, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_opsv2.png")); plt.close(fig)
    # budget curves, MNIST 100
    p = os.path.join(RESULTS, "exp10_opsv2_mnist_cap100_curves.csv")
    if os.path.exists(p):
        cv = pd.read_csv(p); fig, ax = plt.subplots(figsize=(5.5, 3.3))
        for m, col in (("Evo-v1", C["violet"]), ("Evo-v2", C["red"])):
            g = cv[cv.method == m].groupby("attempt").test_acc.mean() * 100
            ax.plot(g.index, g.values, color=col, lw=2, label=m + " test")
            g2 = cv[cv.method == m].groupby("attempt").sel_acc.mean() * 100
            ax.plot(g2.index, g2.values, color=col, lw=1, ls=":", label=m + " selection (train)")
        rk = pd.read_csv(os.path.join(RESULTS, "exp10_opsv2_mnist_cap100_runs.csv"))
        ax.axhline(rk[rk.method == "KMeans"].test_acc.mean() * 100, color=C["dark"], lw=1, ls="--", label="k-means")
        ax.axhline(rk[rk.method == "GLVQ-20"].test_acc.mean() * 100, color=C["magenta"], lw=1, ls="--", label="GLVQ-20")
        ax.set_xlabel("attempts"); ax.set_ylabel("accuracy %"); ax.legend(fontsize=7, frameon=False)
        ax.set_title("MNIST, 100 slots: accuracy vs mutation budget", fontsize=9, loc="left"); ax.grid(color=C["grid"], lw=0.6); ax.set_axisbelow(True)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_opsv2_budget.png")); plt.close(fig)


def fig_pca():
    p = os.path.join(RESULTS, "exp09_pca_mnist_cap100_runs.csv")
    if not os.path.exists(p): return
    df = pd.read_csv(p); fig, ax = plt.subplots(figsize=(6, 3.5))
    for m in ("KMeans", "GLVQ-20", "Evo-v2-random", "Evo-v2", "KMeans+Evo-v2"):
        g = df[df.method == m].groupby("dim").test_acc
        ax.errorbar(g.mean().index, g.mean().values * 100, yerr=g.std().values * 100, color=color_for(m), lw=2, marker="o", ms=4, capsize=2, label=m)
    ax.set_xscale("log", base=2); ax.set_xticks(sorted(df.dim.unique())); ax.set_xticklabels([str(d) if d < 784 else "784\n(no PCA)" for d in sorted(df.dim.unique())])
    ax.set_xlabel("PCA dimension"); ax.set_ylabel("test accuracy %"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("MNIST, 100 slots: feature dimension x method (%d seeds, mean ± SD)" % df.seed.nunique(), fontsize=9, loc="left")
    ax.grid(color=C["grid"], lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_pca_dims.png")); plt.close(fig)


def fig_grid():
    p = os.path.join(RESULTS, "exp11_grid_layout_curves.csv")
    if not os.path.exists(p): return
    cv = pd.read_csv(p); rr = pd.read_csv(os.path.join(RESULTS, "exp11_grid_layout_runs.csv"))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for what, col in (("proj", C["blue"]), ("pos", C["aqua"]), ("both", C["violet"])):
        g = cv[cv.what == what].groupby("gen").test_acc.mean() * 100
        ax.plot(g.index, g.values, color=col, lw=2, label="evolved " + what)
    off = rr[rr.protocol == "offline"]
    for m, col, ls in (("grid random proj", C["grey"], "--"), ("grid PCA-3 proj", C["dark"], "--"), ("SAGE-pc", C["orange"], "-."), ("KMeans", C["text"], ":")):
        ax.axhline(off[off.method == m].test_acc.mean() * 100, color=col, lw=1, ls=ls, label=m)
    ax.set_xlabel("generation"); ax.set_ylabel("test accuracy % (offline stream)"); ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.set_title("SAGE-grid with an evolved address layout (MNIST, 100 slots, %d seeds)" % rr.seed.nunique(), fontsize=9, loc="left")
    ax.grid(color=C["grid"], lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_grid_layout.png")); plt.close(fig)


def fig_pilot():
    p = os.path.join(RESULTS, "exp02_pilot_digits_runs.csv")
    if not os.path.exists(p): return
    df = pd.read_csv(p); S = json.load(open(os.path.join(RESULTS, "exp02_pilot_digits_summary.json")))
    rep = S["reported"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, exp in zip(axes, (1, 2, 3)):
        d = df[(df.exp == exp) & (df.protocol == "n30") & (df.select_mode == "acc_margin")]
        r = rep["exp%d" % exp]
        for y, (lab, col, key) in enumerate((("k-means", "kmeans", "kmeans"), ("random mutations", "random", "random"),
                                              ("directed mutations", "directed", "directed"))):
            mean, lo, hi = ci95(d[col] * 100)
            ax.plot([lo, hi], [y, y], color=C["blue"], lw=2, solid_capstyle="round"); ax.plot(mean, y, "o", color=C["blue"], ms=5)
            ax.plot(r[key], y, "D", color=C["grey"], ms=5)
            ax.text(hi + 0.05, y, "%.2f (reported %.2f)" % (mean, r[key]), va="center", fontsize=7.5)
        ax.set_yticks(range(3)); ax.set_yticklabels(["k-means", "random mutations", "directed mutations"], fontsize=8)
        ax.invert_yaxis(); ax.set_xlim(95, 97.6)
        ax.set_title("Exp %d" % exp + {1: ": node replacement", 2: ": partial mutation", 3: ": separate val set"}[exp], fontsize=9, loc="left")
        ax.grid(axis="x", color=C["grid"], lw=0.6); ax.set_axisbelow(True); ax.set_xlabel("Digits test accuracy %")
    fig.suptitle("Pilot reproduction: blue = reproduced, 30 seeds, 95% CI; grey diamond = value reported by the pilot",
                 fontsize=9, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_pilot_digits.png")); plt.close(fig)


if __name__ == "__main__":
    fig_pilot(); fig_main("mnist"); fig_main("mnist", "_n30"); fig_main("mnist", "_lowcap"); fig_main("fashion")
    fig_incremental("mnist"); fig_incremental("fashion"); fig_curves(); fig_robustness(); fig_confirm()
    fig_confirm((("cifar10", 100), ("cifar10_rc", 100), ("cifar100", 500), ("cifar100_rc", 500)), "fig_confirm_cifar.png")
    fig_main("cifar10"); fig_main("cifar10_rc"); fig_incremental("cifar10"); fig_incremental("cifar10_rc")
    fig_opsv2(); fig_pca(); fig_grid()
    print("figures:", sorted(os.listdir(FIG)))
