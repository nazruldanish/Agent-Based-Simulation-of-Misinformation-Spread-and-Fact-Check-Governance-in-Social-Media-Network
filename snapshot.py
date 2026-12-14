"""Draws the network at several hours of one run (Figure for the report)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from model import MisinfoModel, User, Bot

COL = {"U": "#cfd4db", "E": "#f2a600", "B": "#ec4647", "R": "#8f1d1d", "S": "#008a17"}
m = MisinfoModel(n_users=500, policy="G1", fc_delay=12, rng=7)
pos = nx.spring_layout(m.G, seed=3, k=0.09, iterations=60)
fig, axes = plt.subplots(1, 3, figsize=(11, 4.0))
targets = [6, 18, 72]
for ax, hour in zip(axes, targets):
    while m.steps < hour and m.running:
        m.step()
    nodes, cols, sizes = [], [], []
    for a in m.agents:
        nodes.append(a.cell.coordinate)
        if isinstance(a, User):
            cols.append(COL[a.state]); sizes.append(34 if a.influencer else 7)
        elif isinstance(a, Bot):
            cols.append("#6a4ce2" if a.active else "#d9d0fb"); sizes.append(16)
        else:
            cols.append("#0e7490"); sizes.append(40)
    nx.draw_networkx_edges(m.G, pos, ax=ax, width=0.12, alpha=0.3)
    nx.draw_networkx_nodes(m.G, pos, nodelist=nodes, node_color=cols, node_size=sizes,
                           linewidths=0, ax=ax)
    ax.set_title(f"Hour {hour}" + ("  (label on)" if m.labelled else ""), fontsize=10,
                 loc="left")
    ax.axis("off")
handles = [Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
           [("Unaware", COL["U"]), ("Exposed", COL["E"]), ("Believer", COL["B"]),
            ("Inactive believer", COL["R"]), ("Sceptic", COL["S"]),
            ("Bot", "#6a4ce2"), ("Fact-checker", "#0e7490")]]
fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("figures/fig_network_snapshots.png", dpi=200, facecolor="white")
print("saved")
