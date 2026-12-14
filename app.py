"""
Interactive live-demo interface (Mesa SolaraViz).
Run with:   solara run app.py      then open http://localhost:8765 in a browser.

Two kinds of controls:
  * Left sidebar ("Model Parameters")  -> settings for a NEW run: change, then press RESET.
  * "Live interventions" bar (top)     -> act on the RUNNING simulation immediately.
"""
import matplotlib
matplotlib.use("Agg")
import networkx as nx
import numpy as np
import solara
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import mesa.visualization.solara_viz as _sv
from mesa.visualization import Slider, SolaraViz
from mesa.visualization.utils import force_update, update_counter

from model import MisinfoModel, User, Bot, POLICIES

# Fixed full-width layout: live-intervention bar on top, dashboard below
_sv.make_initial_grid_layout = lambda n: [
    {"i": 0, "w": 12, "h": 3, "moved": False, "x": 0, "y": 0},
    {"i": 1, "w": 12, "h": 17, "moved": False, "x": 0, "y": 3},
][:n]

COLOURS = {"U": "#c9ced6", "E": "#f2a600", "B": "#e03131", "R": "#7f1d1d", "S": "#16a34a"}
BOT, BOT_OFF, FACT = "#6a4ce2", "#ddd5fb", "#0e7490"
INK, MUTED = "#1f2933", "#6b7280"
POLICY_NAMES = {"G0": "G0 none", "G1": "G1 fact-check", "G2": "G2 bot removal",
                "G3": "G3 forward limit", "G4": "G4 prebunk", "G12": "G1+G2"}


# --------------------------------------------------------------------------- drawing
def _layout_cache(model):
    """Positions and edge segments are computed once per run, so each frame is fast."""
    if not hasattr(model, "_xy"):
        pos = nx.spring_layout(model.G, seed=1, k=0.08, iterations=50)
        model._xy = np.array([pos[a.cell.coordinate] for a in model.agents])
        model._segs = np.array([(pos[u], pos[v]) for u, v in model.G.edges])
    return model._xy, model._segs


def _agent_style(a):
    if isinstance(a, User):
        return COLOURS[a.state], (55 if a.influencer else 10)
    if isinstance(a, Bot):
        return (BOT if a.active else BOT_OFF), 22
    return FACT, 70


def _tile(ax, x, y, label, value, colour):
    ax.text(x, y + 0.12, value, fontsize=18, fontweight="bold", color=colour,
            ha="center", va="center", transform=ax.transAxes)
    ax.text(x, y - 0.12, label, fontsize=9.5, color=MUTED, ha="center", va="center",
            transform=ax.transAxes)


def _style(ax, title):
    ax.set_title(title, fontsize=10.5, loc="left", color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e5e7eb", lw=0.6)
    ax.tick_params(labelsize=8, colors=MUTED)


def make_figure(model):
    """Network view, key numbers, live charts and event log in one fixed layout."""
    xy, segs = _layout_cache(model)
    df = model.datacollector.get_model_vars_dataframe()
    n = model.n_users
    r = model.results()

    fig = Figure(figsize=(14, 7.6), dpi=90, facecolor="white")
    gs = fig.add_gridspec(4, 2, width_ratios=[1.25, 1],
                          height_ratios=[0.75, 1.05, 1.05, 0.55],
                          wspace=0.12, hspace=0.62, left=0.01, right=0.98, top=0.9,
                          bottom=0.08)
    active_bots = sum(b.active for b in model.bots)
    fig.text(0.01, 0.955,
             f"Hour {model.steps}   |   Policy {POLICY_NAMES[model.policy]}   |   "
             f"Label {'ON' if model.labelled else 'off'}   |   Bots active {active_bots}/"
             f"{len(model.bots)}   |   Label effect {model.label_effect:.2f}   |   "
             f"Forward limit {model.forward_limit}   |   Bot detection "
             f"{model.bot_detect:.0%}/h" + ("" if model.running else "   |   FINISHED"),
             fontsize=11.5, color=INK, fontweight="bold")

    # ---- network -------------------------------------------------------------
    ax = fig.add_subplot(gs[:3, 0])
    ax.add_collection(LineCollection(segs, colors="#9aa3ad", linewidths=0.12, alpha=0.35))
    styles = [_agent_style(a) for a in model.agents]
    ax.scatter(xy[:, 0], xy[:, 1], c=[c for c, _ in styles], s=[s for _, s in styles],
               linewidths=0, zorder=2)
    ax.set_xlim(xy[:, 0].min() - 0.05, xy[:, 0].max() + 0.05)
    ax.set_ylim(xy[:, 1].min() - 0.05, xy[:, 1].max() + 0.05)
    ax.axis("off")
    handles = [Line2D([], [], marker="o", ls="", color=c, label=l, markersize=7) for l, c in
               [("Unaware", COLOURS["U"]), ("Exposed", COLOURS["E"]),
                ("Believer", COLOURS["B"]), ("Inactive believer", COLOURS["R"]),
                ("Sceptic", COLOURS["S"]), ("Bot", BOT), ("Fact-checker", FACT)]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4,
              frameon=False, fontsize=9)

    # ---- event log -------------------------------------------------------------
    ev = fig.add_subplot(gs[3, 0])
    ev.axis("off")
    ev.text(0.0, 0.95, "Event log", fontsize=10, fontweight="bold", color=INK,
            va="top", transform=ev.transAxes)
    lines = [f"Hour {h:>3}:  {t}" for h, t in model.events[-4:]] or ["(no events yet)"]
    for i, line in enumerate(reversed(lines)):
        ev.text(0.0, 0.7 - 0.2 * i, line, fontsize=9, family="monospace",
                color="#b42318" if "LIVE" in line else MUTED, va="top",
                transform=ev.transAxes)

    # ---- key numbers ---------------------------------------------------------
    t = fig.add_subplot(gs[0, 1])
    t.axis("off")
    tiles = [("False-post reach", f"{r['fake_reach']:.0%}", "#e03131"),
             ("Misinformed now", f"{model.misinformed() / n:.0%}", "#7f1d1d"),
             ("True-post reach", f"{r['true_reach']:.0%}", "#2563eb"),
             ("Correction reach", f"{r['correction_reach']:.0%}", "#16a34a"),
             ("Cascade depth", f"{r['depth']}", INK),
             ("Bots removed", f"{r['bots_removed']}/{len(model.bots)}", BOT)]
    for k, (label, value, colour) in enumerate(tiles):
        _tile(t, 0.17 + 0.33 * (k % 3), 0.78 if k < 3 else 0.18, label, value, colour)

    # ---- states over time ----------------------------------------------------
    hours = df.index
    xmax = max(24, model.steps)
    a1 = fig.add_subplot(gs[1, 1])
    for col, key, lab in [("unaware", "U", "Unaware"), ("exposed", "E", "Exposed"),
                          ("believers", "B", "Believer"), ("inactive", "R", "Inactive"),
                          ("sceptics", "S", "Sceptic")]:
        a1.plot(hours, df[col] / n * 100, color=COLOURS[key], lw=2, label=lab)
    _style(a1, "States (%)")
    a1.set_xlim(0, xmax)
    a1.set_ylim(0, 100)
    a1.legend(fontsize=7.5, ncol=5, loc="lower right", bbox_to_anchor=(1.0, 1.0),
              frameon=False, handlelength=1.2, columnspacing=0.8)

    # ---- reach over time -----------------------------------------------------
    a2 = fig.add_subplot(gs[2:, 1])
    a2.plot(hours, df["fake_reach"] * 100, color="#e03131", lw=2, label="False post")
    a2.plot(hours, df["true_reach"] * 100, color="#2563eb", lw=2, label="True post")
    a2.plot(hours, df["misinformed"] / n * 100, color="#7f1d1d", lw=1.5, ls="--",
            label="Misinformed now")
    for h, text in model.events:                 # mark live interventions on the chart
        if text.startswith("LIVE"):
            a2.axvline(h, color="#b42318", lw=1, ls=":")
    _style(a2, "Reach (%)   (dotted lines = live interventions)")
    a2.set_xlim(0, xmax)
    a2.set_ylim(0, 100)
    a2.set_xlabel("Hour", fontsize=8.5, color=MUTED)
    a2.legend(fontsize=8, loc="upper left", frameon=False)
    return fig


# --------------------------------------------------------------------------- components
@solara.component
def LiveInterventions(model):
    """Controls that act on the running simulation immediately (no RESET needed)."""
    update_counter.get()

    def act(fn):
        def handler(*args):
            fn(*args)
            force_update()
        return handler

    with solara.Card("Live interventions (apply immediately, no reset needed)",
                     margin=0, style={"padding": "4px 12px"}):
        with solara.Row(style={"align-items": "center", "flex-wrap": "wrap",
                               "gap": "18px"}):
            solara.Select("Switch policy now", value=model.policy, values=list(POLICIES),
                          on_value=act(model.set_policy), style={"max-width": "170px"})
            with solara.Column(style={"min-width": "190px"}):
                solara.SliderFloat("Label effect", value=model.label_effect, min=0, max=1,
                                   step=0.05, thumb_label="always",
                                   on_value=act(lambda v: model.set_runtime(label_effect=v)))
            with solara.Column(style={"min-width": "190px"}):
                solara.SliderInt("Forwarding limit k", value=model.forward_limit, min=1,
                                 max=20, thumb_label="always",
                                 on_value=act(lambda v: model.set_runtime(forward_limit=v)))
            with solara.Column(style={"min-width": "190px"}):
                solara.SliderFloat("Bot detection / hour", value=model.bot_detect, min=0,
                                   max=1, step=0.05, thumb_label="always",
                                   on_value=act(lambda v: model.set_runtime(bot_detect=v)))
            solara.Button("Publish correction now", color="success",
                          on_click=act(model.intervene_publish_correction))
            solara.Button("Remove all bots now", color="error",
                          on_click=act(model.intervene_remove_bots))


@solara.component
def Dashboard(model):
    update_counter.get()
    solara.FigureMatplotlib(make_figure(model), format="png")


# Sidebar = settings for a NEW run (press RESET after changing them)
model_params = {
    "n_users": Slider("[New run] Users", 500, 200, 1000, 100, dtype=int),
    "policy": {"type": "Select", "value": "G0", "values": list(POLICIES),
               "label": "[New run] Policy: G0 none | G1 fact-check | G2 bot removal | "
                        "G3 forward limit | G4 prebunk | G12 = G1+G2"},
    "bot_share": Slider("[New run] Bot share", 0.05, 0.0, 0.2, 0.01),
    "gullibility": Slider("[New run] Mean gullibility", 0.5, 0.0, 1.0, 0.05),
    "kappa": Slider("[New run] Social proof (kappa)", 2.0, 0.0, 5.0, 0.5),
    "fc_delay": Slider("[New run] Fact-check delay (hours)", 12, 0, 48, 1, dtype=int),
    "label_effect": Slider("[New run] Label effect (lambda)", 0.5, 0.0, 1.0, 0.05),
    "forward_limit": Slider("[New run] Forwarding limit k", 5, 1, 20, 1, dtype=int),
    "cross_links": Slider("[New run] Cross-community links", 0.1, 0.0, 0.5, 0.02),
    "bot_detect": Slider("[New run] Bot detection per hour", 0.1, 0.0, 1.0, 0.05),
    "prebunk_share": Slider("[New run] Prebunked share of users", 0.3, 0.0, 1.0, 0.05),
}

page = SolaraViz(
    MisinfoModel(n_users=500),
    components=[LiveInterventions, Dashboard],
    model_params=model_params,
    play_interval=300,
    name="Misinformation spread and fact-check governance (ISP623)",
)
page  # noqa: B018
