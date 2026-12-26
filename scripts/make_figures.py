"""Render every figure on the documentation site, in light and dark.

Each figure is written twice — `name.png` and `name-dark.png` — because
MkDocs Material swaps images by suffix, and a dark chart is a *selected* set of
steps against a dark surface rather than an inverted light one.

Colours come from the reference data-viz palette, slots 1–3, unchanged. Aqua sits
below 3:1 on the light surface, which puts every chart here under the relief
rule: every bar carries a visible value label and every figure is paired with a
table in the page beside it, so nothing is encoded by colour alone.

    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
FIGS = ROOT / "docs" / "assets" / "figures"


class Theme:
    def __init__(self, dark: bool):
        self.dark = dark
        if dark:
            self.surface = "#1a1a19"
            self.ink = "#ffffff"
            self.muted = "#c3c2b7"
            self.grid = "#3a3a37"
            self.series = ("#3987e5", "#d95926", "#199e70")
            self.mute_fill = "#57564f"
            self.ramp = ["#0d366b", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#b7d3f6"][::-1]
        else:
            self.surface = "#fcfcfb"
            self.ink = "#0b0b0b"
            self.muted = "#52514e"
            self.grid = "#e4e3de"
            self.series = ("#2a78d6", "#eb6834", "#1baf7a")
            self.mute_fill = "#b9b8b2"
            self.ramp = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#0d366b"]

    @property
    def cmap(self):
        return LinearSegmentedColormap.from_list("seq", self.ramp)

    def figure(self, w, h):
        fig, ax = plt.subplots(figsize=(w, h))
        fig.patch.set_facecolor(self.surface)
        ax.set_facecolor(self.surface)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(self.grid)
        ax.tick_params(colors=self.muted, labelsize=9, length=0)
        return fig, ax

    def save(self, fig, name):
        FIGS.mkdir(parents=True, exist_ok=True)
        suffix = "-dark" if self.dark else ""
        path = FIGS / f"{name}{suffix}.png"
        fig.savefig(path, dpi=170, facecolor=self.surface, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
        return path


def load(name):
    return json.loads((DATA / name).read_text())


# --- 1. probe: exact-match, emphasis form ------------------------------------


def fig_probe_exact(t: Theme):
    """One comparison, not eight identities — so: emphasis, not categorical."""
    data = load("probe.json")
    rows = [r for r in data["rows"] if r["group"] != "ceiling"]
    rows = sorted(rows, key=lambda r: r["exact"])
    prior = next(r["exact"] for r in data["rows"] if r["label"] == "hand-coded prior")
    ceiling = next(r["exact"] for r in data["rows"] if r["group"] == "ceiling")

    fig, ax = t.figure(7.6, 5.4)
    ys = range(len(rows))
    colours = [t.series[0] if r["group"] == "factored" else t.mute_fill for r in rows]
    ax.barh(list(ys), [r["exact"] for r in rows], color=colours, height=0.62, zorder=3)

    for y, r in zip(ys, rows):
        ax.text(
            r["exact"] + 0.012,
            y,
            f"{r['exact']:.3f}",
            va="center",
            fontsize=8.5,
            color=t.ink if r["group"] == "factored" else t.muted,
            zorder=4,
        )

    # The two reference lines sit close together, so their labels go on
    # opposite sides of their lines or they print on top of each other.
    for value, label, colour, ha in (
        (prior, "hand-coded prior  ", t.muted, "right"),
        (ceiling, "  oracle ceiling", t.series[2], "left"),
    ):
        ax.axvline(value, color=colour, lw=1.4, ls=(0, (4, 3)), zorder=2)
        ax.text(value, len(rows) - 0.25, label, fontsize=8, color=colour, va="bottom", ha=ha)

    ax.set_yticks(list(ys))
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9, color=t.ink)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("exact-match accuracy on one-step transitions", fontsize=9, color=t.muted)
    ax.xaxis.grid(True, color=t.grid, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(
        "Only the factored world model beats hard-coded priors",
        fontsize=11.5,
        color=t.ink,
        pad=14,
        loc="left",
    )
    return t.save(fig, "probe-exact")


# --- 2. probe: per-event heatmap ---------------------------------------------


def fig_probe_events(t: Theme):
    data = load("probe.json")
    events = data["event_order"]
    rows = data["events"]

    fig, ax = t.figure(8.4, 3.0)
    grid = [[0.0 if v is None else v for v in r["values"]] for r in rows]
    ax.imshow(grid, cmap=t.cmap, vmin=0, vmax=1, aspect="auto")

    for i, r in enumerate(rows):
        for j, v in enumerate(r["values"]):
            if v is None:
                continue
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="#ffffff" if v > 0.55 else ("#0b0b0b" if not t.dark else "#0b0b0b"),
            )

    ax.set_xticks(range(len(events)))
    ax.set_xticklabels([e.replace("_", "\n") for e in events], fontsize=8, color=t.ink)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9, color=t.ink)
    ax.set_xticks([x - 0.5 for x in range(1, len(events))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color=t.surface, lw=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(
        "The gap is entirely in the two hidden rules",
        fontsize=11.5,
        color=t.ink,
        pad=12,
        loc="left",
    )
    return t.save(fig, "probe-events")


# --- 3. planner success by tier ----------------------------------------------


def fig_planner_tiers(t: Theme):
    data = load("planner.json")
    tiers = data["tiers"]
    series = [
        ("planner + oracle rules", t.series[0]),
        ("planner + prior rules", t.series[1]),
    ]

    fig, ax = t.figure(7.0, 3.8)
    width = 0.34
    for k, (name, colour) in enumerate(series):
        xs = [i + (k - 0.5) * (width + 0.02) for i in range(len(tiers))]
        vals = [data["results"][tier][name]["success_rate"] for tier in tiers]
        ax.bar(xs, vals, width=width, color=colour, label=name, zorder=3)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.025, f"{v:.2f}", ha="center", fontsize=9, color=t.ink, zorder=4)

    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels(tiers, fontsize=10, color=t.ink)
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("success rate", fontsize=9, color=t.muted)
    ax.yaxis.grid(True, color=t.grid, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    legend = ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=1)
    for text in legend.get_texts():
        text.set_color(t.ink)
    ax.set_title(
        "Same planner, same navigation — only the belief differs",
        fontsize=11.5,
        color=t.ink,
        pad=14,
        loc="left",
    )
    ax.text(
        0,
        -0.24,
        f"{data['n_worlds']} val worlds per tier · a random agent scores 0.00 on all three",
        transform=ax.transAxes,
        fontsize=8.5,
        color=t.muted,
    )
    return t.save(fig, "planner-tiers")


# --- 4. the horizon sweep that ruled out short-sightedness -------------------


def fig_sweep(t: Theme):
    data = load("sweep.json")
    horizons = sorted({r["horizon"] for r in data["rows"]})
    beams = sorted({r["beam"] for r in data["rows"]})

    fig, ax = t.figure(6.6, 3.6)
    for k, beam in enumerate(beams):
        vals = [
            next(r["success_rate"] for r in data["rows"] if r["beam"] == beam and r["horizon"] == h)
            for h in horizons
        ]
        ax.plot(
            horizons,
            vals,
            marker="o",
            ms=8,
            lw=2,
            color=t.series[k],
            label=f"beam {beam}",
            zorder=3,
        )
        for x, v in zip(horizons, vals):
            ax.text(x, v + 0.03, f"{v:.2f}", ha="center", fontsize=9, color=t.ink, zorder=4)

    ax.set_xticks(horizons)
    ax.set_xlabel("lookahead horizon (imagined steps)", fontsize=9, color=t.muted)
    ax.set_ylabel("success rate on the hard tier", fontsize=9, color=t.muted)
    ax.set_ylim(0, max(0.4, max(r["success_rate"] for r in data["rows"]) + 0.15))
    ax.yaxis.grid(True, color=t.grid, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    legend = ax.legend(frameon=False, fontsize=9, loc="upper left")
    for text in legend.get_texts():
        text.set_color(t.ink)
    ax.set_title(
        "Looking further ahead changes nothing — so the search is not short-sighted",
        fontsize=10.5,
        color=t.ink,
        pad=14,
        loc="left",
    )
    return t.save(fig, "sweep-horizon")


# --- 5. the vault map, as a diagram ------------------------------------------

GLYPH_STYLE = {
    "#": ("wall", None),
    ".": ("floor", None),
    "~": ("cracked", None),
    "E": ("exit", None),
}


def fig_vault_map(t: Theme):
    episodes = load("episodes.json")
    episode = next(e for e in episodes if e["tier"] == "hard")
    world = episode["world"]
    grid = world["grid"]
    h, w = world["height"], world["width"]

    wall = "#4a4945" if not t.dark else "#5c5b54"
    floor = "#f2f1ec" if not t.dark else "#232322"
    crack = "#e8dcc8" if not t.dark else "#3d3628"
    colours = {
        "r": "#e34948",
        "g": "#008300",
        "b": t.series[0],
        "y": "#eda100",
        "p": "#4a3aa7" if not t.dark else "#9085e9",
    }

    fig, ax = t.figure(w * 0.42, h * 0.42 + 1.1)
    for r in range(h):
        for c in range(w):
            g = grid[r][c]
            face = floor
            if g == "#":
                face = wall
            elif g == "~":
                face = crack
            ax.add_patch(Rectangle((c, h - r - 1), 1, 1, facecolor=face, edgecolor=t.surface, lw=1.5))

            label, colour = None, t.ink
            if g == "E":
                label, colour = "EXIT", t.series[2]
            elif g.islower() and g in colours:
                label, colour = "key", colours[g]
            elif g.isupper() and g.lower() in colours:
                label, colour = "door", colours[g.lower()]
            if label:
                ax.add_patch(
                    Rectangle(
                        (c + 0.14, h - r - 1 + 0.14),
                        0.72,
                        0.72,
                        facecolor=colour if label != "EXIT" else t.surface,
                        edgecolor=colour,
                        lw=2,
                    )
                )
                ax.text(
                    c + 0.5,
                    h - r - 1 + 0.5,
                    "K" if label == "key" else ("D" if label == "door" else "E"),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=t.surface if label != "EXIT" else colour,
                    fontweight="bold",
                )

    start = episode["frames"][0]["pos"]
    ax.text(
        start[1] + 0.5,
        h - start[0] - 1 + 0.5,
        "@",
        ha="center",
        va="center",
        fontsize=15,
        color=t.ink,
        fontweight="bold",
    )

    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(
        "A hard-tier vault: @ starts left, EXIT is right",
        fontsize=11,
        color=t.ink,
        pad=10,
        loc="left",
    )
    ax.text(
        0,
        -0.13,
        "K = key   D = locked door   shaded column = cracked floor\n"
        "Every key sits in the first room. The cracked strip lies between the agent and the last door.",
        transform=ax.transAxes,
        fontsize=8.5,
        color=t.muted,
        va="top",
    )
    return t.save(fig, "vault-map")


def main() -> int:
    builders = [fig_probe_exact, fig_probe_events, fig_planner_tiers, fig_sweep, fig_vault_map]
    for dark in (False, True):
        theme = Theme(dark)
        for build in builders:
            print(" ", build(theme))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
