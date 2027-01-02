"""Statistical analysis of the saved runs -> results/analysis.md and analysis.json.
Per experiment: mean, SD, 95% bootstrap CI over seeds; paired Wilcoxon / t-test vs
k-means and vs SAGE; per-seed exact McNemar on paired test predictions (counts of
seeds where each side wins at p<0.05); per-class accuracy tables."""
import os, json, glob
import numpy as np
import pandas as pd
from common import RESULTS
from sage_evolution import stats

out = []; J = {}


def P(s=""):
    out.append(s)


def mcnemar_block(npz_path, a, b):
    if not os.path.exists(npz_path): return None
    z = np.load(npz_path)
    if a not in z or b not in z: return None
    yte = z["yte"]; pa = z[a]; pb = z[b]
    res = [stats.mcnemar(pa[i], pb[i], yte[i]) for i in range(len(yte))]
    a_wins = sum(1 for r in res if r["b"] > r["c"] and r["p"] < 0.05)
    b_wins = sum(1 for r in res if r["c"] > r["b"] and r["p"] < 0.05)
    # pooled over seeds (items are paired within seed)
    B = sum(r["b"] for r in res); Cc = sum(r["c"] for r in res)
    from scipy.stats import binomtest
    pooled_p = binomtest(min(B, Cc), B + Cc, 0.5).pvalue if B + Cc else 1.0
    return dict(n_seeds=len(res), a_sig_wins=a_wins, b_sig_wins=b_wins, pooled_b=B, pooled_c=Cc, pooled_p=pooled_p)


def table_main(csv, npz_fmt, title, key="test_acc", group="capacity"):
    if not os.path.exists(csv): return
    df = pd.read_csv(csv)
    P("## %s" % title); P()
    P("Source: `%s`, %d seeds." % (os.path.basename(csv), df.seed.nunique())); P()
    J[title] = {}
    for g in sorted(df[group].unique()):
        d = df[df[group] == g]
        P("### %s = %s" % (group, g)); P()
        P("| method | mean % | SD | 95% CI | vs KMeans (pp) | Wilcoxon p | W/L/T | McNemar seeds (method wins / KMeans wins, p<.05) | pooled McNemar p |")
        P("|---|---|---|---|---|---|---|---|---|")
        J[title][str(g)] = {}
        methods = list(dict.fromkeys(d.method))
        km = d[d.method == "KMeans"][key].values * 100 if "KMeans" in methods else None
        for m in methods:
            v = d[d.method == m][key].values * 100
            mean, sd, lo, hi = stats.mean_ci(v)
            row = dict(mean=mean, sd=sd, ci=[lo, hi])
            if km is not None and len(km) == len(v):
                ps = stats.paired_summary(v, km); row["vs_kmeans"] = ps
                mc = mcnemar_block(npz_fmt % g if "%" in npz_fmt else npz_fmt, m, "KMeans") if npz_fmt else None
                row["mcnemar_vs_kmeans"] = mc
                P("| %s | %.2f | %.2f | [%.2f, %.2f] | %+.2f | %.3g | %d/%d/%d | %s | %s |" % (
                    m, mean, sd, lo, hi, ps["diff"], ps["wilcoxon_p"], ps["wins"], ps["losses"], ps["ties"],
                    "%d / %d" % (mc["a_sig_wins"], mc["b_sig_wins"]) if mc else "-",
                    "%.2g" % mc["pooled_p"] if mc else "-"))
            else:
                P("| %s | %.2f | %.2f | [%.2f, %.2f] | - | - | - | - | - |" % (m, mean, sd, lo, hi))
            J[title][str(g)][m] = row
        P()
        # per-class accuracy
        cols = [c for c in d.columns if c.startswith("acc_c")]
        if cols:
            P("Per-class test accuracy (%%), %s = %s:" % (group, g)); P()
            P("| method | " + " | ".join(c.replace("acc_c", "class ") for c in cols) + " |")
            P("|---|" + "---|" * len(cols))
            for m in methods:
                P("| %s | " % m + " | ".join("%.1f" % (d[d.method == m][c].mean() * 100) for c in cols) + " |")
            P()


def table_incremental(csv, npz, title):
    if not os.path.exists(csv): return
    df = pd.read_csv(csv)
    P("## %s" % title); P(); P("Source: `%s`, %d seeds per ordering type." % (os.path.basename(csv), df.seed.nunique())); P()
    J[title] = {}
    for ordering in ("random", "adversarial"):
        d = df[df.ordering == ordering]
        P("### %s orderings" % ordering); P()
        P("| method | final % | SD | 95% CI | first-task % | BWT | FORGET | FWT | macro-F1 | bytes | wall s | accept | vs KMeans pp (Wilcoxon p) | vs SAGE pp (p) |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        J[title][ordering] = {}
        methods = list(dict.fromkeys(d.method))
        km = d[d.method == "KMeans"].final_acc.values * 100; sg = d[d.method == "SAGE"].final_acc.values * 100
        for m in methods:
            v = d[d.method == m].final_acc.values * 100
            mean, sd, lo, hi = stats.mean_ci(v); pk = stats.paired_summary(v, km); ps = stats.paired_summary(v, sg)
            g = lambda k: d[d.method == m][k].mean()
            ar = d[d.method == m].accept_rate.dropna()
            J[title][ordering][m] = dict(final=mean, sd=sd, ci=[lo, hi], first=g("first_task_acc") * 100, BWT=g("BWT") * 100,
                                         FORGET=g("FORGET") * 100, FWT=g("FWT") * 100, f1=g("macro_f1") * 100, bytes=g("bytes"),
                                         vs_kmeans=pk, vs_sage=ps)
            P("| %s | %.2f | %.2f | [%.2f, %.2f] | %.2f | %+.2f | %.2f | %+.2f | %.2f | %.0f | %.1f | %s | %+.2f (%.3g) | %+.2f (%.3g) |" % (
                m, mean, sd, lo, hi, g("first_task_acc") * 100, g("BWT") * 100, g("FORGET") * 100, g("FWT") * 100,
                g("macro_f1") * 100, g("bytes"), g("wall"), "%.2f" % ar.mean() if len(ar) else "-",
                pk["diff"], pk["wilcoxon_p"], ps["diff"], ps["wilcoxon_p"]))
        P()


def table_ablation(csv, title):
    if not os.path.exists(csv): return
    df = pd.read_csv(csv)
    P("## %s" % title); P(); P("Source: `%s`, %d seeds. Paired tests vs REF and vs the k-means initialisation." % (os.path.basename(csv), df.seed.nunique())); P()
    P("| variant | test % | SD | val/sel % | vs REF pp | p | vs KMeans pp | p | accept | wall s |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    ref = df[df.variant == "REF (sage, attract, val-sel)"].test_acc.values * 100
    km = df[df.variant == "init only: kmeans"].test_acc.values * 100
    J[title] = {}
    for v in list(dict.fromkeys(df.variant)):
        d = df[df.variant == v]; te = d.test_acc.values * 100
        pr = stats.paired_summary(te, ref); pk = stats.paired_summary(te, km)
        J[title][v] = dict(test=float(te.mean()), sd=float(te.std(ddof=1)), vs_ref=pr, vs_kmeans=pk)
        P("| %s | %.2f | %.2f | %.2f | %+.2f | %.3g | %+.2f | %.3g | %s | %s |" % (
            v, te.mean(), te.std(ddof=1), d.val_acc.mean() * 100, pr["diff"], pr["wilcoxon_p"], pk["diff"], pk["wilcoxon_p"],
            "%.2f" % d.accept_rate.mean() if d.accept_rate.notna().any() else "-",
            "%.0f" % d.wall.mean() if "wall" in d and d.wall.notna().any() else "-"))
    P()


def table_pilot():
    p = os.path.join(RESULTS, "exp02_pilot_digits_summary.json")
    if not os.path.exists(p): return
    S = json.load(open(p)); P("## Pilot reproduction (Digits)"); P()
    P("| experiment | protocol | n | k-means | random | directed | directed-kmeans pp [95% CI] | Wilcoxon p | W/L/T | directed-random pp (p) | reported k-means / random / directed |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for k, s in S["summary"].items():
        exp = k.split("_")[0]; r = S["reported"][exp]
        dk = s["directed_vs_kmeans"]; dr = s["directed_vs_random"]
        P("| %s | %s | %d | %.2f | %.2f | %.2f | %+.2f [%.2f, %.2f] | %.3f | %d/%d/%d | %+.2f (%.3f) | %.2f / %.2f / %.2f |" % (
            exp, k[len(exp) + 1:], s["n"], s["kmeans"], s["random"], s["directed"], dk["diff"], dk["ci_lo"], dk["ci_hi"],
            dk["wilcoxon_p"], dk["wins"], dk["losses"], dk["ties"], dr["diff"], dr["wilcoxon_p"], r["kmeans"], r["random"], r["directed"]))
    P()


def table_pca():
    p = os.path.join(RESULTS, "exp09_pca_mnist_cap100_runs.csv")
    if not os.path.exists(p): return
    df = pd.read_csv(p); dims = sorted(df.dim.unique())
    P("## PCA dimension x evolution (MNIST, capacity 100, exp09)"); P()
    P("Source: `exp09_pca_mnist_cap100_runs.csv`, %d seeds per cell; test accuracy %% (mean ± SD); dim 784 = no PCA." % df.seed.nunique()); P()
    P("| method | " + " | ".join("d=%d" % d for d in dims) + " |"); P("|---|" + "---|" * len(dims))
    J["pca"] = {}
    for m in dict.fromkeys(df.method):
        cells = []
        for d in dims:
            v = df[(df.method == m) & (df.dim == d)].test_acc * 100
            cells.append("%.2f ± %.2f" % (v.mean(), v.std()) if len(v) else "-")
            J["pca"].setdefault(m, {})[str(d)] = float(v.mean()) if len(v) else None
        P("| %s | " % m + " | ".join(cells) + " |")
    P(); P("Wall seconds per model (GLVQ-20 / Evo-v2): " + ", ".join(
        "d=%d: %.0f / %.0f" % (d, df[(df.method == "GLVQ-20") & (df.dim == d)].wall.mean(), df[(df.method == "Evo-v2") & (df.dim == d)].wall.mean()) for d in dims)); P()


def table_grid():
    p = os.path.join(RESULTS, "exp11_grid_layout_runs.csv")
    if not os.path.exists(p): return
    df = pd.read_csv(p)
    P("## Evolved address layout for SAGE-grid (exp11)"); P()
    P("Source: `exp11_grid_layout_runs.csv`, %d seeds; repository MNIST protocol, 100 slots." % df.seed.nunique()); P()
    for proto in ("offline", "incremental"):
        d = df[df.protocol == proto]
        P("### %s" % proto); P()
        P("| layout / method | test % | SD | train % | cell purity % | first-task % | wall s |"); P("|---|---|---|---|---|---|---|")
        for m in dict.fromkeys(d.method):
            x = d[d.method == m]
            ft = x.first_task_acc.mean() * 100 if "first_task_acc" in x and x.first_task_acc.notna().any() else float("nan")
            P("| %s | %.2f | %.2f | %.2f | %s | %s | %.0f |" % (m, x.test_acc.mean() * 100, x.test_acc.std() * 100, x.train_acc.mean() * 100,
              "%.1f" % (x.purity.mean() * 100) if x.purity.notna().any() else "-", "%.1f" % ft if ft == ft else "-", x.wall.mean()))
        P()


def table_anchor():
    p = os.path.join(RESULTS, "exp04_mnist_incremental_anchor_runs.csv")
    if not os.path.exists(p): return
    df = pd.read_csv(p)
    P("## Class-incremental MNIST, anchor trust region (exp04, SE_ANCHOR=1)"); P()
    for ordn in ("random", "adversarial"):
        d = df[df.ordering == ordn]
        P("### %s orderings (n = %d)" % (ordn, d.seed.nunique())); P()
        P("| method | final % | SD | first task % | BWT | forgetting | acceptance |"); P("|---|---|---|---|---|---|---|")
        for m in dict.fromkeys(d.method):
            x = d[d.method == m]
            P("| %s | %.2f | %.2f | %.2f | %+.2f | %.2f | %s |" % (m, x.final_acc.mean() * 100, x.final_acc.std() * 100, x.first_task_acc.mean() * 100,
              x.BWT.mean() * 100, x.FORGET.mean() * 100, "%.2f" % x.accept_rate.mean() if x.accept_rate.notna().any() else "-"))
        P()


def table_robustness():
    p = os.path.join(RESULTS, "exp07_robustness_summary.json")
    if not os.path.exists(p): return
    S = json.load(open(p))["summary"]; P("## Robustness (MNIST, capacity 100)"); P()
    for part in ("label_noise", "feature_noise"):
        P("### %s (test accuracy %%)" % part.replace("_", " ")); P()
        levels = list(next(iter(S[part].values())).keys())
        P("| method | " + " | ".join(levels) + " |"); P("|---|" + "---|" * len(levels))
        for m, vals in S[part].items():
            P("| %s | " % m + " | ".join("%.2f" % vals[l] for l in levels) + " |")
        P()
    P("### covariate shift (accuracy %% after adapting to the shifted stream)"); P()
    P("| method | clean test before | shifted test before | clean test after | shifted test after | harmonic mean | bytes |")
    P("|---|---|---|---|---|---|---|")
    for m, d in S["shift"].items():
        P("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.0f |" % (m, d["clean1"], d["shift1"], d["clean2"], d["shift2"], d["hmean"], d["bytes"]))
    P()


if __name__ == "__main__":
    P("# Statistical analysis (auto-generated by experiments/analyze.py)"); P()
    P("All intervals are 95% bootstrap CIs of the mean over seeds (10,000 resamples). Paired tests are across seeds "
      "(same data split and initialisation order for every method within a seed). McNemar tests are exact binomial "
      "tests on paired item-level test predictions, run per seed and pooled over seeds."); P()
    table_pilot()
    table_main(os.path.join(RESULTS, "exp03_mnist_main_runs.csv"), os.path.join(RESULTS, "exp03_mnist_main_preds_%d.npz"), "MNIST offline, main comparison")
    table_main(os.path.join(RESULTS, "exp03_mnist_main_n30_runs.csv"), os.path.join(RESULTS, "exp03_mnist_main_n30_preds_%d.npz"), "MNIST offline, 30 seeds, capacity 100")
    table_main(os.path.join(RESULTS, "exp03_mnist_main_lowcap_runs.csv"), os.path.join(RESULTS, "exp03_mnist_main_lowcap_preds_%d.npz"), "MNIST offline, limited memory (20 and 50 slots)")
    table_main(os.path.join(RESULTS, "exp03_fashion_main_runs.csv"), os.path.join(RESULTS, "exp03_fashion_main_preds_%d.npz"), "Fashion-MNIST offline")
    table_incremental(os.path.join(RESULTS, "exp04_mnist_incremental_runs.csv"), None, "Class-incremental MNIST")
    table_incremental(os.path.join(RESULTS, "exp04_fashion_incremental_runs.csv"), None, "Class-incremental Fashion-MNIST")
    table_ablation(os.path.join(RESULTS, "exp05_ablations_runs.csv"), "Ablations (MNIST, capacity 100)")
    PRETTY = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar10": "CIFAR-10 (PCA-64 pixels)",
              "cifar100": "CIFAR-100 (PCA-64 pixels)", "cifar10_rc": "CIFAR-10 (random-conv features)",
              "cifar100_rc": "CIFAR-100 (random-conv features)"}
    for ds, cap in (("mnist", 100), ("fashion", 100), ("mnist", 20), ("mnist", 500), ("cifar10", 100),
                    ("cifar100", 500), ("cifar10_rc", 100), ("cifar100_rc", 500)):
        nm = "exp06_confirm_%s_cap%d" % (ds, cap)
        table_main(os.path.join(RESULTS, nm + "_runs.csv"), os.path.join(RESULTS, nm + "_preds.npz"),
                   "Confirmation on fresh seeds (%s, capacity %d)" % (PRETTY[ds], cap))
    for ds, cap in (("mnist", 100), ("cifar10", 100), ("fashion", 100), ("mnist", 500), ("cifar10_rc", 100), ("mnist", 20), ("cifar100", 500)):
        nm = "exp10_opsv2_%s_cap%d" % (ds, cap)
        table_main(os.path.join(RESULTS, nm + "_runs.csv"), os.path.join(RESULTS, nm + "_preds.npz"),
                   "Second-generation operators (%s, capacity %d)" % (PRETTY[ds], cap))
    table_pca(); table_grid(); table_anchor()
    for ds in ("cifar10", "cifar10_rc"):
        table_main(os.path.join(RESULTS, "exp03_%s_main_runs.csv" % ds), os.path.join(RESULTS, "exp03_%s_main_preds_%%d.npz" % ds),
                   "%s offline" % PRETTY[ds])
        table_incremental(os.path.join(RESULTS, "exp04_%s_incremental_runs.csv" % ds), None, "Class-incremental %s" % PRETTY[ds])
    table_robustness()
    open(os.path.join(RESULTS, "analysis.md"), "w").write("\n".join(out))
    json.dump(J, open(os.path.join(RESULTS, "analysis.json"), "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print("wrote results/analysis.md (%d lines)" % len(out))
