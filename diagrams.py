"""Draws the conceptual diagrams used in the report (state diagram and decision loop)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED = "#191919", "#555555"
plt.rcParams["font.family"] = "DejaVu Sans"


def box(ax, x, y, w, h, title, sub, fc, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="none"))
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", color=tc,
            fontsize=12, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", color=tc, fontsize=7.5)


def arrow(ax, x1, y1, x2, y2, label=None, lx=0, ly=0.08, col=INK, ha="center"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha=ha, va="bottom",
                fontsize=7.5, color=MUTED)


fig, ax = plt.subplots(figsize=(9.5, 3.8))
ax.set_xlim(0, 9.6); ax.set_ylim(0, 3.6); ax.axis("off")
y, w, h = 2.3, 1.55, 0.85
xs = [0.05, 2.65, 5.25, 7.85]
specs = [("U", "Unaware", "#7b8794"), ("E", "Exposed", "#d97706"),
         ("B", "Believer (will share)", "#c62828"), ("R", "Inactive believer", "#7f1d1d")]
for x, (t, s, c) in zip(xs, specs):
    box(ax, x, y, w, h, t, s, c)
arrow(ax, xs[0] + w, y + h / 2, xs[1], y + h / 2, "sees the post")
arrow(ax, xs[1] + w, y + h / 2, xs[2], y + h / 2, "P(believe)")
arrow(ax, xs[2] + w, y + h / 2, xs[3], y + h / 2, "stops sharing")
box(ax, 4.0, 0.25, 1.7, 0.85, "S", "Sceptic (corrected)", "#15803d")
arrow(ax, xs[1] + 1.0, y, 4.5, 1.1, "P(correct)", lx=-0.6, ly=-0.05)
arrow(ax, xs[2] + 0.5, y, 5.2, 1.1, "P(correct)", lx=0.5, ly=-0.05)
arrow(ax, xs[3] + 0.6, y, 5.7, 0.8, "P(correct), harder\nwith commitment", lx=1.0, ly=-0.15)
box(ax, 0.05, 0.25, 2.55, 0.85, "Bots", "post repeatedly; never corrected", "#6a4ce2")
arrow(ax, 1.9, 1.1, xs[1] + 0.3, y, col=MUTED)
ax.text(0.1, 1.55, "seed and\nre-expose", fontsize=8, color=MUTED)
box(ax, 7.0, 0.25, 2.55, 0.85, "Fact-checkers", "verify for D hours, then correct", "#0e7490")
arrow(ax, 7.0, 0.55, 5.7, 0.55)
ax.text(6.35, 0.22, "correction\n+ label", ha="center", fontsize=7.5, color=MUTED)
fig.savefig("figures/fig_states.png", dpi=200, bbox_inches="tight", facecolor="white")

fig, ax = plt.subplots(figsize=(9, 2.9))
ax.set_xlim(0, 9.2); ax.set_ylim(0, 2.9); ax.axis("off")
c = "#3b4a8a"
box(ax, 0.1, 1.75, 2.4, 0.95, "SENSE", "new posts, label, friends' shares", c)
box(ax, 3.4, 1.75, 2.4, 0.95, "THINK", "P(believe), P(correct), P(share)", c)
box(ax, 6.7, 1.75, 2.4, 0.95, "ACT", "share once / ignore / correct", c)
arrow(ax, 2.5, 2.22, 3.4, 2.22)
arrow(ax, 5.8, 2.22, 6.7, 2.22)
box(ax, 3.2, 0.1, 2.8, 0.95, "NETWORK", "followers, communities, policies", "#e5e7eb", INK)
arrow(ax, 7.9, 1.75, 6.0, 0.6)
ax.text(7.2, 1.05, "exposes followers", fontsize=8, color=MUTED)
arrow(ax, 3.2, 0.6, 1.3, 1.75)
ax.text(0.1, 0.75, "more friends sharing\n= more social proof", fontsize=8, color=MUTED,
        ha="left")
fig.savefig("figures/fig_loop.png", dpi=200, bbox_inches="tight", facecolor="white")
print("ok")
