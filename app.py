"""
Interactive live-demo interface (Mesa SolaraViz), dashboard layout with light and dark modes.
Run with:   solara run app.py      then open http://localhost:8765 in a browser.

Two kinds of controls:
  * Left sidebar (Controls + Model Parameters) -> settings for a NEW run: change, then press RESET.
  * "Live interventions" panel                 -> act on the RUNNING simulation immediately.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker as mticker
import numpy as np
import networkx as nx
import solara
from solara.lab import theme
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

import mesa.visualization.solara_viz as _sv
from mesa.visualization import Slider, SolaraViz
from mesa.visualization.utils import force_update, update_counter

from model import MisinfoModel, User, Bot, POLICIES

# ----------------------------------------------------------------------------- palettes
# Page colours (backgrounds, text, borders) live in CSS variables with a light set and a dark
# set, so the sun/moon button switches them instantly in the browser with a short fade.
# The charts and state colours use one palette that reads well on both backgrounds, so they
# never need to be redrawn when the mode changes.
LIGHT = dict(bg="#f5f6f8", panel="#ffffff", line="#e2e5ea", ink="#1f2328", muted="#5b6573",
             faint="#8b95a3", drawer="#fafbfc", appbar="#ffffff", field="#f1f3f5",
             track="#d5d9df", primary="#0e7490", on_primary="#ffffff", live="#b42318")
DARK = dict(bg="#070b16", panel="#0e1526", line="#1e293b", ink="#e2e8f0", muted="#94a3b8",
            faint="#64748b", drawer="#0a1020", appbar="#0a1020", field="#1a2335",
            track="#334155", primary="#22d3ee", on_primary="#04121a", live="#f87171")

_GREY = (0.545, 0.584, 0.639)
C = dict(
    U=(*_GREY, 0.75), U_line="#8b95a3", E="#f59e0b", B="#ef4444", R="#be123c", S="#22c55e",
    true="#3b82f6", bot="#8b5cf6", bot_off=(0.545, 0.361, 0.965, 0.3), fc="#06b6d4",
    fc_edge=None, hub_edge="#8b95a3", edge="#8b95a3", edge_alpha=0.22, mis="#f87171",
    live="#ef4444", depth="#f59e0b", line=(*_GREY, 0.45), grid=(*_GREY, 0.22),
    muted="#8b95a3", R_line="#be123c")


def _hex(c):
    """CSS colour for a palette entry (hex string or RGBA tuple)."""
    if isinstance(c, str):
        return c
    return "rgba({},{},{},{})".format(*(round(v * 255) for v in c[:3]), c[3])


STATE_NAMES = {"U": "Unaware", "E": "Exposed", "B": "Believer", "R": "Inactive believer",
               "S": "Sceptic"}
POLICY_NAMES = {"G0": "G0 · No action", "G1": "G1 · Fact-check + label",
                "G2": "G2 · Bot removal", "G3": "G3 · Forwarding limit",
                "G4": "G4 · Prebunking", "G12": "G1 + G2 combined",
                "G14": "G1 + G4 combined"}

# Light/dark button: two states only (no "auto"); unset counts as light.
_ThemeToggle = solara.lab.ThemeToggle
solara.lab.ThemeToggle = lambda **kw: _ThemeToggle(
    **{**kw, "enable_auto": False, "auto_icon": "mdi-weather-sunny"})
theme.dark = False

# One full-width panel; the CSS below lets it grow with its content.
_sv.make_initial_grid_layout = lambda n: [
    {"i": i, "w": 12, "h": 40, "moved": False, "x": 0, "y": 40 * i} for i in range(n)]


def _rgb(hex_colour):
    h = hex_colour.lstrip("#")
    return ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))


def _vars(P):
    out = "".join(f"--mc-{k}:{v};" for k, v in P.items())
    out += "".join(f"--mc-{k}-rgb:{_rgb(P[k])};" for k in
                   ("bg", "panel", "ink", "muted", "field", "primary", "on_primary"))
    return out


# The navigation drawer carries Vuetify's current theme class, so it tells the CSS which mode
# is active. Everything else reads the --mc-* variables.
CSS = (
    f":root {{ {_vars(LIGHT)} }}\n"
    f"body:has(.v-navigation-drawer.v-theme--dark) {{ {_vars(DARK)} }}\n"
    + """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
.v-application, .v-card-title, .v-btn, .v-label, .v-field {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important; }
.v-theme--light, .v-theme--dark {
  --v-theme-background: var(--mc-bg-rgb) !important; --v-theme-on-background: var(--mc-ink-rgb) !important;
  --v-theme-surface: var(--mc-panel-rgb) !important; --v-theme-on-surface: var(--mc-ink-rgb) !important;
  --v-theme-surface-variant: var(--mc-field-rgb) !important; --v-theme-on-surface-variant: var(--mc-muted-rgb) !important;
  --v-theme-primary: var(--mc-primary-rgb) !important; --v-theme-on-primary: var(--mc-on_primary-rgb) !important;
  --v-theme-success: 34,197,94 !important; --v-theme-on-success: 255,255,255 !important;
  --v-theme-error: 239,68,68 !important; --v-theme-on-error: 255,255,255 !important;
  --v-border-color: var(--mc-muted-rgb) !important; }
.v-application, .v-application__wrap, .v-main, .v-navigation-drawer, .v-app-bar.v-toolbar, .v-card,
.v-field, .mc-panel, .mc-kpi, .mc-chip, .mc-title, .mc-sub, .v-slider-track__background,
.v-slider-track__fill, .v-slider-thumb__surface, .v-btn {
  transition: background-color .35s ease, color .35s ease, border-color .35s ease !important; }
.v-application, .v-application__wrap, .v-main { background: var(--mc-bg) !important; color: var(--mc-ink); }
.v-main .v-sheet, .v-navigation-drawer .v-sheet:not(.v-card) { background: transparent !important; color: var(--mc-ink) !important; }
.v-app-bar.v-toolbar { background: var(--mc-appbar) !important; border-bottom: 1px solid var(--mc-line); box-shadow: none !important; }
.v-toolbar-title { font-weight: 700 !important; color: var(--mc-ink) !important; }
.v-app-bar .v-btn, .v-app-bar .v-icon { color: var(--mc-ink) !important; opacity: 1 !important; }
.v-navigation-drawer { background: var(--mc-drawer) !important; border-right: 1px solid var(--mc-line) !important; }
.v-navigation-drawer .v-card { background: var(--mc-panel) !important; border: 1px solid var(--mc-line);
  border-radius: 10px !important; box-shadow: none !important; margin-bottom: 4px; color: var(--mc-ink); }
.v-navigation-drawer .v-card-title { font-size: 13px !important; text-transform: uppercase;
  letter-spacing: 1.2px; color: var(--mc-muted) !important; font-weight: 700 !important; }
.v-navigation-drawer .v-btn { border-radius: 8px !important; font-weight: 700 !important; box-shadow: none !important; }
.v-navigation-drawer .v-btn, .v-navigation-drawer .v-btn .v-btn__content, .v-navigation-drawer .v-btn .v-icon {
  color: var(--mc-on_primary) !important; opacity: 1 !important; }
.v-field { border-radius: 8px !important; background: var(--mc-field) !important; color: var(--mc-ink) !important; }
.v-slider .v-label { color: var(--mc-muted) !important; font-size: 13px !important; opacity: 1 !important; }
.v-slider-track__background { background: var(--mc-track) !important; opacity: 1 !important; }
.v-slider-track__fill, .v-slider-thumb__surface { background: var(--mc-primary) !important; }
.v-slider-thumb__label { background: var(--mc-panel) !important; color: var(--mc-ink) !important; border: 1px solid var(--mc-line); }
.v-selection-control .v-label, .v-card-text, .v-card-text * { color: var(--mc-muted); }
.v-list { background: var(--mc-panel) !important; color: var(--mc-ink) !important; }
.v-tabs { display: none !important; }
.vue-grid-layout { height: auto !important; }
.vue-grid-item { position: relative !important; transform: none !important; width: 100% !important;
  height: auto !important; touch-action: auto !important; }
.vue-grid-item > .vue-resizable-handle { display: none !important; }
.vue-grid-item > .v-card, .vue-grid-item .v-card--variant-elevated { background: transparent !important; box-shadow: none !important; }

.mc { color: var(--mc-ink); padding: 2px 4px 24px; }
.mc-hero { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin: 4px 0 18px; }
.mc-title { font-size: 26px; font-weight: 700; line-height: 1.15; color: var(--mc-ink); }
.mc-sub { color: var(--mc-muted); font-size: 14px; margin-top: 6px; }
.mc-chips { display: flex; gap: 8px; flex-wrap: wrap; }
.mc-chip { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px;
  background: var(--mc-panel); border: 1px solid var(--mc-line); font-size: 13px; color: var(--mc-ink); font-weight: 600; }
.mc-chip b { color: var(--mc-muted); font-weight: 500; }
.mc-dot { width: 8px; height: 8px; border-radius: 50%; }
.mc-live { background: #22c55e; }
.mc-done { background: var(--mc-faint); }
.mc-kpis { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }
@media (max-width: 1300px) { .mc-kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.mc-kpi { background: var(--mc-panel); border: 1px solid var(--mc-line); border-radius: 10px; padding: 12px 14px 10px; }
.mc-kpi-label { font-size: 11.5px; text-transform: uppercase; letter-spacing: 1px; color: var(--mc-muted); font-weight: 700; }
.mc-kpi-value { font-size: 26px; font-weight: 700; margin-top: 4px; color: var(--c); font-variant-numeric: tabular-nums; }
.mc-bar { height: 4px; border-radius: 4px; background: var(--mc-line); margin-top: 8px; overflow: hidden; }
.mc-bar > i { display: block; height: 100%; background: var(--c); border-radius: 4px; transition: width .3s ease; }
.mc-grid { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 14px; }
@media (max-width: 1200px) { .mc-grid { grid-template-columns: minmax(0, 1fr); } }
.v-main .mc-panel, .mc-panel { background: var(--mc-panel) !important; border: 1px solid var(--mc-line); border-radius: 10px; padding: 14px 16px; }
.mc-panel-h { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; gap: 10px; }
.mc-panel-t { font-size: 13px; text-transform: uppercase; letter-spacing: 1.2px; color: var(--mc-muted); font-weight: 700; }
.mc-panel-n { font-size: 12px; color: var(--mc-faint); text-align: right; }
.mc-legend { display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 6px; font-size: 12.5px; color: var(--mc-muted); }
.mc-legend span { display: inline-flex; align-items: center; gap: 6px; }
.mc-sw { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.mc-stack { display: flex; flex-direction: column; gap: 14px; }
.mc-log { font-family: 'JetBrains Mono', Consolas, monospace; font-size: 12.5px; }
.mc-ev { display: grid; grid-template-columns: 62px 1fr; gap: 10px; padding: 7px 0; border-bottom: 1px dashed var(--mc-line); color: var(--mc-muted); }
.mc-ev:last-child { border-bottom: 0; }
.mc-ev .h { color: var(--mc-faint); }
.mc-ev.live, .mc-ev.live .h { color: var(--mc-live); }
.mc-empty { color: var(--mc-faint); font-style: italic; padding: 8px 0; }
.mc-controls .v-slider .v-label { min-width: 190px; color: var(--mc-ink) !important; }
.mc-controls .v-btn { border-radius: 8px !important; font-weight: 700 !important; text-transform: none !important; box-shadow: none !important; }
.mc-foot { color: var(--mc-faint); font-size: 12px; margin-top: 14px; text-align: center; }
.mc img { max-width: 100%; height: auto; }
""")


# ----------------------------------------------------------------------------- drawing
def _layout_cache(model):
    """Positions and edge segments are computed once per run, so each frame is fast."""
    if not hasattr(model, "_xy"):
        pos = nx.spring_layout(model.G, seed=1, k=0.08, iterations=60)
        model._xy = np.array([pos[a.cell.coordinate] for a in model.agents])
        model._segs = np.array([(pos[u], pos[v]) for u, v in model.G.edges])
    return model._xy, model._segs


def _figure(w, h):
    fig = Figure(figsize=(w, h), dpi=110, facecolor="none")
    fig.patch.set_alpha(0)          # transparent, so the panel colour shows through
    return fig


def network_figure(model, P):
    xy, segs = _layout_cache(model)
    fig = _figure(7.6, 6.3)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("none")
    ax.add_collection(LineCollection(segs, colors=P["edge"], linewidths=0.25,
                                     alpha=P["edge_alpha"]))
    groups = {}
    for i, a in enumerate(model.agents):
        if isinstance(a, User):
            key = ("I" if a.influencer else "u", a.state)
        elif isinstance(a, Bot):
            key = ("bot", a.active)
        else:
            key = ("fc", None)
        groups.setdefault(key, []).append(i)

    def draw(idx, colour, size, marker="o", edge=None):
        pts = xy[idx]
        ax.scatter(pts[:, 0], pts[:, 1], s=size, c=colour, marker=marker, zorder=3,
                   linewidths=0.8 if edge else 0, edgecolors=edge or "none")

    for state in ("U", "E", "R", "S", "B"):           # believers drawn last = on top
        if ("u", state) in groups:
            draw(groups[("u", state)], P[state], 9 if state == "U" else 16)
        if ("I", state) in groups:
            draw(groups[("I", state)], P[state], 70, edge=P["hub_edge"])
    if ("bot", False) in groups:
        draw(groups[("bot", False)], P["bot_off"], 22, marker="D")
    if ("bot", True) in groups:
        draw(groups[("bot", True)], P["bot"], 26, marker="D")
    if ("fc", None) in groups:
        draw(groups[("fc", None)], P["fc"], 110, marker="s", edge=P["fc_edge"])
    pad = 0.04
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    ax.axis("off")
    return fig


def _axes(fig, P, model):
    ax = fig.add_axes([0.075, 0.13, 0.905, 0.83])
    ax.set_facecolor("none")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(P["line"])
    ax.grid(True, axis="y", color=P["grid"], lw=0.8)
    ax.tick_params(labelsize=8.5, colors=P["muted"], length=0, pad=6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(24, model.steps))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    return ax


def _line_colour(P, key):
    return P.get(f"{key}_line", P[key])


def states_figure(model, df, P):
    fig = _figure(6.2, 2.55)
    ax = _axes(fig, P, model)
    hours = np.asarray(df.index)
    for col, key in [("unaware", "U"), ("exposed", "E"), ("believers", "B"),
                     ("inactive", "R"), ("sceptics", "S")]:
        ax.plot(hours, df[col].to_numpy() / model.n_users * 100, color=_line_colour(P, key), lw=2)
    return fig


def reach_figure(model, df, P):
    fig = _figure(6.2, 2.55)
    ax = _axes(fig, P, model)
    h = np.asarray(df.index)
    ax.plot(h, df["fake_reach"].to_numpy() * 100, color=P["B"], lw=2)
    ax.plot(h, df["true_reach"].to_numpy() * 100, color=P["true"], lw=2)
    ax.plot(h, df["misinformed"].to_numpy() / model.n_users * 100, color=P["mis"], lw=1.6,
            ls=(0, (4, 3)))
    for hour, text in model.events:
        if text.startswith("LIVE"):
            ax.axvline(hour, color=P["live"], lw=1, ls=":")
    return fig


# ----------------------------------------------------------------------------- HTML parts
def _kpi(label, value, frac, colour):
    w = max(0.0, min(1.0, frac)) * 100
    return (f'<div class="mc-kpi" style="--c:{_hex(colour)}"><div class="mc-kpi-label">{label}</div>'
            f'<div class="mc-kpi-value">{value}</div>'
            f'<div class="mc-bar"><i style="width:{w:.1f}%"></i></div></div>')


def _legend(items):
    return '<div class="mc-legend">' + "".join(
        f'<span><i class="mc-sw" style="background:{_hex(c)};{extra}"></i>{t}</span>'
        for t, c, extra in items) + "</div>"


def _panel_head(title, note=""):
    return (f'<div class="mc-panel-h"><div class="mc-panel-t">{title}</div>'
            f'<div class="mc-panel-n">{note}</div></div>')


# ----------------------------------------------------------------------------- components
@solara.component
def LiveInterventions(model):
    """Controls that act on the running simulation immediately (no RESET needed)."""

    def act(fn):
        def handler(*args):
            fn(*args)
            force_update()
        return handler

    with solara.Column(classes=["mc-panel", "mc-controls"], gap="4px"):
        solara.HTML(unsafe_innerHTML=_panel_head("Live interventions", "apply instantly, no reset"))
        solara.Select("Switch policy now", value=model.policy, values=list(POLICIES),
                      on_value=act(model.set_policy))
        solara.SliderFloat(f"Label effect λ · {model.label_effect:.2f}", value=model.label_effect,
                           min=0, max=1, step=0.05,
                           on_value=act(lambda v: model.set_runtime(label_effect=v)))
        solara.SliderInt(f"Forwarding limit k · {model.forward_limit}", value=model.forward_limit,
                         min=1, max=20,
                         on_value=act(lambda v: model.set_runtime(forward_limit=v)))
        solara.SliderFloat(f"Bot detection / hour · {model.bot_detect:.0%}", value=model.bot_detect,
                           min=0, max=1, step=0.05,
                           on_value=act(lambda v: model.set_runtime(bot_detect=v)))
        with solara.Row(gap="10px", style={"margin-top": "6px", "flex-wrap": "wrap"}):
            solara.Button("Publish correction now", icon_name="mdi-shield-check",
                          color="success", on_click=act(model.intervene_publish_correction))
            solara.Button("Remove all bots now", icon_name="mdi-robot-off",
                          color="error", on_click=act(model.intervene_remove_bots))


@solara.component
def Dashboard(model):
    update_counter.get()
    P = C                       # chart colours work in both modes; page colours are CSS
    solara.Style(CSS)
    df = model.datacollector.get_model_vars_dataframe()
    n = model.n_users
    r = model.results()
    active_bots = sum(b.active for b in model.bots)

    status = ('<span class="mc-dot mc-live"></span>Running' if model.running
              else '<span class="mc-dot mc-done"></span>Finished')
    chips = [status, f"<b>Hour</b> {model.steps}", f"<b>Policy</b> {POLICY_NAMES[model.policy]}",
             f"<b>Label</b> {'ON' if model.labelled else 'off'}",
             f"<b>Bots active</b> {active_bots}/{len(model.bots)}"]
    hero = ('<div class="mc-hero"><div>'
            '<div class="mc-title">Misinformation spread and fact-check governance</div>'
            '<div class="mc-sub">A false post, a true post and fact-check corrections spreading '
            f'through a {n:,}-user social network.</div></div>'
            '<div class="mc-chips">' + "".join(f'<span class="mc-chip">{c}</span>' for c in chips)
            + "</div></div>")

    mis_now = model.misinformed() / n
    nb = max(1, len(model.bots))
    kpis = '<div class="mc-kpis">' + "".join([
        _kpi("False-post reach", f"{r['fake_reach']:.0%}", r["fake_reach"], P["B"]),
        _kpi("Misinformed now", f"{mis_now:.0%}", mis_now, P["R_line"]),
        _kpi("True-post reach", f"{r['true_reach']:.0%}", r["true_reach"], P["true"]),
        _kpi("Correction reach", f"{r['correction_reach']:.0%}", r["correction_reach"], P["S"]),
        _kpi("Cascade depth", f"{r['depth']}", r["depth"] / 15, P["depth"]),
        _kpi("Bots removed", f"{r['bots_removed']}/{len(model.bots)}", r["bots_removed"] / nb,
             P["bot"]),
    ]) + "</div>"

    log = "".join(
        f'<div class="mc-ev{" live" if t.startswith("LIVE") else ""}">'
        f'<span class="h">h {h:>3}</span><span>{t}</span></div>'
        for h, t in reversed(model.events[-7:])
    ) or '<div class="mc-empty">No events yet. Press ▶ to start the outbreak.</div>'

    with solara.Column(classes=["mc"], gap="0px"):
        solara.HTML(unsafe_innerHTML=hero + kpis)
        with solara.Div(classes=["mc-grid"]):
            with solara.Column(classes=["mc-panel"], gap="0px"):
                solara.HTML(unsafe_innerHTML=_panel_head(
                    "Social network", f"{n:,} users · 5 communities · hubs drawn larger"))
                solara.FigureMatplotlib(network_figure(model, P), format="png")
                solara.HTML(unsafe_innerHTML=_legend(
                    [(STATE_NAMES[k], P[k], "") for k in ("U", "E", "B", "R", "S")]
                    + [("Bot", P["bot"], "border-radius:2px;transform:rotate(45deg)"),
                       ("Fact-checker", P["fc"], "border-radius:2px")]))
            with solara.Column(classes=["mc-stack"], gap="14px"):
                with solara.Column(classes=["mc-panel"], gap="0px"):
                    solara.HTML(unsafe_innerHTML=_panel_head("Belief states over time",
                                                             "% of users"))
                    solara.FigureMatplotlib(states_figure(model, df, P), format="png")
                    solara.HTML(unsafe_innerHTML=_legend(
                        [(STATE_NAMES[k], _line_colour(P, k), "") for k in ("U", "E", "B", "R", "S")]))
                with solara.Column(classes=["mc-panel"], gap="0px"):
                    solara.HTML(unsafe_innerHTML=_panel_head(
                        "Reach of the three posts", "dotted line = live intervention"))
                    solara.FigureMatplotlib(reach_figure(model, df, P), format="png")
                    solara.HTML(unsafe_innerHTML=_legend(
                        [("False post", P["B"], ""), ("True post", P["true"], ""),
                         ("Misinformed now", P["mis"], "")]))
        with solara.Div(classes=["mc-grid"], style={"margin-top": "14px"}):
            LiveInterventions(model)
            with solara.Column(classes=["mc-panel"], gap="0px"):
                solara.HTML(unsafe_innerHTML=_panel_head("Event log", "latest first")
                            + f'<div class="mc-log">{log}</div>')
        solara.HTML(unsafe_innerHTML='<div class="mc-foot">Sidebar settings apply to a new run '
                    '(press RESET). Live interventions act on the running simulation. '
                    'Use the sun/moon button for light or dark mode.</div>')


# Sidebar = settings for a NEW run (press RESET after changing them)
model_params = {
    "n_users": Slider("Users", 500, 200, 1000, 100, dtype=int),
    "policy": {"type": "Select", "value": "G0", "values": list(POLICIES),
               "label": "Policy (G0 none · G1 fact-check · G2 bots · G3 forward · "
                        "G4 prebunk · G12 = G1+G2)"},
    "bot_share": Slider("Bot share", 0.05, 0.0, 0.2, 0.01),
    "gullibility": Slider("Mean gullibility", 0.5, 0.0, 1.0, 0.05),
    "kappa": Slider("Social proof κ", 2.0, 0.0, 5.0, 0.5),
    "fc_delay": Slider("Fact-check delay (h)", 12, 0, 48, 1, dtype=int),
    "label_effect": Slider("Label effect λ", 0.5, 0.0, 1.0, 0.05),
    "forward_limit": Slider("Forwarding limit k", 5, 1, 20, 1, dtype=int),
    "cross_links": Slider("Cross-community links", 0.1, 0.0, 0.5, 0.02),
    "bot_detect": Slider("Bot detection / hour", 0.1, 0.0, 1.0, 0.05),
    "prebunk_share": Slider("Prebunked share", 0.3, 0.0, 1.0, 0.05),
}

page = SolaraViz(
    MisinfoModel(n_users=500),
    components=[Dashboard],
    model_params=model_params,
    play_interval=300,
    name="ISP623 · Misinformation ABM",
)
page  # noqa: B018
