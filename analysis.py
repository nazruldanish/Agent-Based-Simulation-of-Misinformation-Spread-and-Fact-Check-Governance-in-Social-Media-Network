"""
Analysis of the batch experiments: summary tables (mean, 95% CI) and report figures.
Usage: python analysis.py   (reads data/*.csv, writes figures/*.png and data/summary_*.csv)
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, FIG = os.path.join(HERE, "data"), os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

# validated categorical order (reference palette) and text inks
C = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#9a9a9a",
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "figure.dpi": 100,
    "lines.linewidth": 2.0,
})
POLICY_NAMES = {"G0": "G0 None", "G1": "G1 Fact-check", "G2": "G2 Bot removal",
                "G3": "G3 Forward limit", "G4": "G4 Prebunk", "G12": "G1+G2", "G14": "G1+G4"}


def ci(x):
    """Mean and half-width of the 95% t confidence interval."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0, 0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def summarise(df, keys, metrics):
    rows = []
    for vals, g in df.groupby(keys):
        vals = vals if isinstance(vals, tuple) else (vals,)
        row = dict(zip(keys, vals), n=len(g))
        for m in metrics:
            row[m], row[m + "_ci"] = ci(g[m])
        if "viral" in g:
            p, lo, hi = wilson(int(g["viral"].sum()), len(g))
            row["viral_p"], row["viral_lo"], row["viral_hi"] = p, lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def line_ci(ax, x, mean, half, colour, label, ls="-"):
    mean, half = np.asarray(mean), np.asarray(half)
    ax.fill_between(x, mean - half, mean + half, color=colour, alpha=0.18, lw=0)
    ax.plot(x, mean, color=colour, ls=ls, label=label, marker="o", ms=4)


def pct(ax, axis="y"):
    from matplotlib.ticker import PercentFormatter
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1.0, 0))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


METRICS = ["fake_reach", "ever_believed", "peak_misinformed", "final_misinformed",
           "true_reach", "correction_reach", "peak_tick", "depth", "origin_misinformed",
           "other_misinformed"]
out = {}

# ------------------------------------------------------------------ Experiment A
A = pd.read_csv(os.path.join(DATA, "exp_A.csv"))
sA = summarise(A, ["bot_share", "gullibility"], METRICS)
sA.to_csv(os.path.join(DATA, "summary_A.csv"), index=False)
piv = sA.pivot(index="bot_share", columns="gullibility", values="viral_p")
fig, ax = plt.subplots(figsize=(6.6, 4.2))
im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto", origin="lower")
ax.set_xticks(range(len(piv.columns)), [f"{c:.1f}" for c in piv.columns])
ax.set_yticks(range(len(piv.index)), [f"{r:.1%}".replace(".0%", "%") for r in piv.index])
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                color="white" if v > 0.55 else INK)
ax.set_xlabel("Mean user gullibility")
ax.set_ylabel("Bot share of accounts")
ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Probability of going viral (reach > 50%)")
cb.outline.set_visible(False)
save(fig, "fig_A_heatmap.png")

fig, ax = plt.subplots(figsize=(6.6, 3.8))
for k, bs in enumerate([0.0, 0.01, 0.05, 0.20]):
    s = sA[sA.bot_share == bs].sort_values("gullibility")
    line_ci(ax, s.gullibility, s.ever_believed, s.ever_believed_ci, C[k],
            f"{bs:.0%} bots")
ax.set_xlabel("Mean user gullibility")
ax.set_ylabel("Users who believed the false post")
pct(ax)
ax.legend(title="Bot share", loc="upper left")
save(fig, "fig_A_believed.png")
out["A"] = sA.round(4).to_dict("records")

# ------------------------------------------------------------------ Experiment B
B = pd.read_csv(os.path.join(DATA, "exp_B.csv"))
sB = summarise(B, ["fc_delay", "label_effect"], METRICS)
sB.to_csv(os.path.join(DATA, "summary_B.csv"), index=False)
E = pd.read_csv(os.path.join(DATA, "exp_E.csv"))
g0 = E[E.policy == "G0"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=False)
for k, lam in enumerate([0.0, 0.5, 1.0]):
    s = sB[sB.label_effect == lam].sort_values("fc_delay")
    line_ci(axes[0], s.fc_delay, s.ever_believed, s.ever_believed_ci, C[k], f"λ = {lam}")
    line_ci(axes[1], s.fc_delay, s.final_misinformed, s.final_misinformed_ci, C[k],
            f"λ = {lam}")
for ax, metric, title in [(axes[0], "ever_believed", "Ever believed"),
                          (axes[1], "final_misinformed", "Still misinformed after 1 week")]:
    m, h = ci(g0[metric])
    ax.axhline(m, color=INK2, ls="--", lw=1.2)
    ax.text(1.05, m + 0.012, "no policy (G0)", va="bottom", ha="left", color=INK2, fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 6, 12, 24, 48], ["1", "3", "6", "12", "24", "48"])
    ax.set_xlabel("Fact-check delay D (hours)")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    pct(ax)
    ax.set_ylim(0, 0.55)
axes[0].set_ylabel("Share of users")
axes[0].legend(title="Label effect", loc="lower right")
save(fig, "fig_B_delay.png")
out["B"] = sB.round(4).to_dict("records")

# ------------------------------------------------------------------ Experiment C
Cx = pd.read_csv(os.path.join(DATA, "exp_C.csv"))
C0 = pd.read_csv(os.path.join(DATA, "exp_C0.csv"))
sC = summarise(Cx, ["cross_links", "forward_limit"], METRICS)
sC0 = summarise(C0, ["cross_links"], METRICS)
sC.to_csv(os.path.join(DATA, "summary_C.csv"), index=False)
sC0.to_csv(os.path.join(DATA, "summary_C0.csv"), index=False)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
for ax, metric, title in [(axes[0], "fake_reach", "False-post reach"),
                          (axes[1], "true_reach", "True-post reach")]:
    for k, cl in enumerate([0.02, 0.1, 0.5]):
        s = sC[sC.cross_links == cl].sort_values("forward_limit")
        line_ci(ax, s.forward_limit, s[metric], s[metric + "_ci"], C[k],
                f"{cl:.0%} cross links")
        b = sC0[sC0.cross_links == cl][metric].iloc[0]
        ax.scatter([40], [b], color=C[k], marker="D", s=26, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 20, 40], ["1", "2", "5", "20", "none"])
    ax.set_xlabel("Forwarding limit k (accounts per share)")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    pct(ax)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("Share of users exposed")
axes[0].legend(loc="upper left", fontsize=8)
save(fig, "fig_C_forward.png")
out["C"] = sC.round(4).to_dict("records")
out["C0"] = sC0.round(4).to_dict("records")

# ------------------------------------------------------------------ Experiment D
D = pd.read_csv(os.path.join(DATA, "exp_D.csv"))
sD = summarise(D, ["bot_detect", "bot_share"], METRICS)
sD.to_csv(os.path.join(DATA, "summary_D.csv"), index=False)
fig, ax = plt.subplots(figsize=(6.6, 3.8))
for k, bs in enumerate([0.02, 0.05, 0.10, 0.20]):
    s = sD[sD.bot_share == bs].sort_values("bot_detect")
    line_ci(ax, s.bot_detect, s.ever_believed, s.ever_believed_ci, C[k], f"{bs:.0%} bots")
ax.set_xscale("log")
ax.set_xticks([0.02, 0.05, 0.1, 0.3, 1.0], ["2%", "5%", "10%", "30%", "100%"])
ax.set_xlabel("Chance a bot is detected and removed each hour")
ax.set_ylabel("Users who believed the false post")
pct(ax)
ax.set_ylim(bottom=0)
ax.legend(title="Bot share", loc="lower left", ncol=2)
save(fig, "fig_D_bots.png")
out["D"] = sD.round(4).to_dict("records")

# ------------------------------------------------------------------ Experiment E
sE = summarise(E, ["policy"], METRICS)
order = ["G0", "G1", "G2", "G3", "G4", "G12"]
sE["policy"] = pd.Categorical(sE.policy, order)
sE = sE.sort_values("policy")
sE.to_csv(os.path.join(DATA, "summary_E.csv"), index=False)
out["E"] = sE.assign(policy=sE.policy.astype(str)).round(4).to_dict("records")
groups = [E[E.policy == p]["ever_believed"].values for p in order]
H, pval = stats.kruskal(*groups)
pairs = {}
for p in order[1:]:
    U, pv = stats.mannwhitneyu(E[E.policy == "G0"]["ever_believed"],
                               E[E.policy == p]["ever_believed"], alternative="two-sided")
    a = E[E.policy == "G0"]["ever_believed"].values
    b = E[E.policy == p]["ever_believed"].values
    pairs[p] = {"U": float(U), "p_bonf": float(min(1, pv * 5)),
                "cliffs_delta": float((np.sign(a[:, None] - b[None, :])).mean())}
groups_t = [E[E.policy == p]["true_reach"].values for p in order]
Ht, pt = stats.kruskal(*groups_t)
# true news: each policy against G0 (Mann-Whitney, Bonferroni x5, Cliff's delta)
pairs_t = {}
a = E[E.policy == "G0"]["true_reach"].values
for p in order[1:]:
    b = E[E.policy == p]["true_reach"].values
    U, pv = stats.mannwhitneyu(a, b, alternative="two-sided")
    pairs_t[p] = {"U": float(U), "p_bonf": float(min(1, pv * 5)),
                  "cliffs_delta": float((np.sign(a[:, None] - b[None, :])).mean())}
out["E_stats"] = {"kruskal_H": float(H), "kruskal_p": float(pval), "pairs_vs_G0": pairs,
                  "kruskal_true_H": float(Ht), "kruskal_true_p": float(pt),
                  "true_pairs_vs_G0": pairs_t}

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7), sharey=True)
for ax, metric, title in [(axes[0], "ever_believed", "Ever believed the false post"),
                          (axes[1], "true_reach", "True-post reach")]:
    data = [E[E.policy == p][metric].values for p in order]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                    medianprops=dict(color=INK, lw=1.6),
                    flierprops=dict(marker="o", ms=3, mfc=INK2, mec="none", alpha=0.5),
                    whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("#d4d4d4" if i == 0 else C[0])
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    ax.set_xticks(range(1, 7), ["G0", "G1", "G2", "G3", "G4", "G1+G2"], fontsize=8.5)
    ax.set_xlabel("Policy")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    pct(ax)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("Share of users")
save(fig, "fig_E_policies.png")

TS = pd.read_csv(os.path.join(DATA, "exp_E_timeseries.csv"))
fig, ax = plt.subplots(figsize=(6.8, 3.9))
for k, p in enumerate(["G0", "G1", "G3", "G12"]):
    s = TS[TS.policy == p]
    piv = s.pivot_table(index="tick", columns="run", values="misinformed")
    piv = piv.reindex(range(0, 169)).ffill(axis=0)   # runs that stopped early keep last value
    m = piv.mean(axis=1)
    h = stats.t.ppf(0.975, piv.shape[1] - 1) * piv.std(axis=1, ddof=1) / math.sqrt(
        piv.shape[1])
    ax.fill_between(piv.index, m - h, m + h, color=C[k], alpha=0.18, lw=0)
    ax.plot(piv.index, m, color=C[k], label=POLICY_NAMES[p])
ax.set_xlabel("Hours since the false post was released")
ax.set_ylabel("Users currently misinformed")
ax.set_xlim(0, 168)
ax.set_xticks(range(0, 169, 24))
pct(ax)
ax.set_ylim(0, 0.55)
ax.legend(loc="upper right", ncol=2)
save(fig, "fig_E_timeseries.png")

# ------------------------------------------------------------------ Experiment F
F = pd.read_csv(os.path.join(DATA, "exp_F.csv"))
sF = summarise(F, ["cross_links", "policy"], METRICS)
sF.to_csv(os.path.join(DATA, "summary_F.csv"), index=False)
out["F"] = sF.round(4).to_dict("records")
fig, ax = plt.subplots(figsize=(6.6, 3.8))
styles = [("G0", "origin_misinformed", C[1], "-", "Origin community, no policy"),
          ("G1", "origin_misinformed", C[1], "--", "Origin community, G1"),
          ("G0", "other_misinformed", C[0], "-", "Other communities, no policy"),
          ("G1", "other_misinformed", C[0], "--", "Other communities, G1")]
for pol, metric, col, ls, lab in styles:
    s = sF[sF.policy == pol].sort_values("cross_links")
    line_ci(ax, s.cross_links, s[metric], s[metric + "_ci"], col, lab, ls=ls)
ax.set_xlabel("Share of links that cross communities (low = strong echo chambers)")
ax.set_ylabel("Still misinformed after 1 week")
pct(ax)
pct(ax, "x")
ax.set_ylim(bottom=0)
ax.set_ylim(0, 1.0)
ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.6), fontsize=8, ncol=2)
save(fig, "fig_F_echo.png")

# ------------------------------------------------------------------ Experiment G
# fact-checking plus prebunking (G14) against each policy alone
G = pd.read_csv(os.path.join(DATA, "exp_G.csv"))
sG = summarise(G, ["policy"], METRICS)
sG["policy"] = pd.Categorical(sG.policy, ["G0", "G1", "G4", "G14"])
sG = sG.sort_values("policy")
sG.to_csv(os.path.join(DATA, "summary_G.csv"), index=False)
out["G"] = sG.assign(policy=sG.policy.astype(str)).round(4).to_dict("records")
g_tests = {}
for metric in ["ever_believed", "final_misinformed", "true_reach"]:
    a = G[G.policy == "G14"][metric].values
    for p in ["G1", "G4"]:
        b = G[G.policy == p][metric].values
        U, pv = stats.mannwhitneyu(a, b, alternative="two-sided")
        g_tests[f"{metric}: G14 vs {p}"] = {
            "U": float(U), "p_bonf": float(min(1, pv * 6)),
            "cliffs_delta": float((np.sign(a[:, None] - b[None, :])).mean())}
out["G_stats"] = g_tests

# ------------------------------------------------------------------ Experiment H
# sensitivity to the novelty time constant tau
Hs = pd.read_csv(os.path.join(DATA, "exp_H.csv"))
sH = summarise(Hs, ["tau", "policy"], METRICS)
sH.to_csv(os.path.join(DATA, "summary_H.csv"), index=False)
out["H"] = sH.round(4).to_dict("records")

with open(os.path.join(DATA, "summary.json"), "w") as f:
    json.dump(out, f, indent=1, default=float)
print("analysis done; figures:", sorted(os.listdir(FIG)))
