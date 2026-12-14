"""Animated GIF of one run with no policy (G0) next to fact-checking (G1)."""
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from PIL import Image
from model import MisinfoModel, User, Bot

COL = {"U": "#cfd4db", "E": "#f2a600", "B": "#ec4647", "R": "#8f1d1d", "S": "#008a17"}
models = {"G0  No policy": MisinfoModel(n_users=500, policy="G0", rng=7),
          "G1  Fact-check + label (D = 6 h)": MisinfoModel(n_users=500, policy="G1", fc_delay=6, rng=7)}
pos = nx.spring_layout(next(iter(models.values())).G, seed=3, k=0.09, iterations=60)
hist = {k: [] for k in models}
frames = []
for hour in range(0, 97, 2):
    for m in models.values():
        while m.steps < hour and m.running:
            m.step()
    fig = plt.figure(figsize=(10, 6.2), dpi=80)
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.3], hspace=0.25)
    for col, (name, m) in enumerate(models.items()):
        ax = fig.add_subplot(gs[0, col])
        nodes, cols, sizes = [], [], []
        for a in m.agents:
            nodes.append(a.cell.coordinate)
            if isinstance(a, User):
                cols.append(COL[a.state]); sizes.append(30 if a.influencer else 6)
            elif isinstance(a, Bot):
                cols.append("#6a4ce2"); sizes.append(14)
            else:
                cols.append("#0e7490"); sizes.append(36)
        nx.draw_networkx_edges(m.G, pos, ax=ax, width=0.1, alpha=0.25)
        nx.draw_networkx_nodes(m.G, pos, nodelist=nodes, node_color=cols, node_size=sizes,
                               linewidths=0, ax=ax)
        ax.set_title(name + ("   [label ON]" if m.labelled else ""), fontsize=10, loc="left")
        ax.axis("off")
        hist[name].append((hour, m.misinformed() / m.n_users))
        ax2 = fig.add_subplot(gs[1, col])
        xs, ys = zip(*hist[name])
        ax2.plot(xs, ys, color="#ec4647", lw=2)
        ax2.set_xlim(0, 96); ax2.set_ylim(0, 0.6)
        ax2.set_xticks(range(0, 97, 24))
        ax2.set_yticks([0, 0.2, 0.4, 0.6], ["0%", "20%", "40%", "60%"])
        ax2.set_xlabel("Hour", fontsize=8); ax2.set_ylabel("Misinformed", fontsize=8)
        ax2.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax2.spines[s].set_visible(False)
        ax2.text(95, 0.52, f"{ys[-1]:.0%}", ha="right", fontsize=11, fontweight="bold")
    fig.suptitle(f"Hour {hour}", fontsize=13, x=0.5, y=0.98)
    handles = [Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
               [("Unaware", COL["U"]), ("Exposed", COL["E"]), ("Believer", COL["B"]),
                ("Inactive believer", COL["R"]), ("Sceptic", COL["S"]), ("Bot", "#6a4ce2"),
                ("Fact-checker", "#0e7490")]]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64))
frames[0].save("misinformation_simulation.gif", save_all=True, append_images=frames[1:],
               duration=[350] * (len(frames) - 1) + [2500], loop=0, optimize=True)
print("frames:", len(frames))
