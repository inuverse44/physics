from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

here = Path(__file__).parent
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.size"] = 13

BLACK, GRID, BAND = "#000000", "#C8C8CB", "#d9d9d9"
C_USR, C_NO, C_QUAD = "#0d366b", "#3987e5", "#86b6ef"
LS_USR, LS_NO, LS_QUAD = "-", (0, (8, 3)), (0, (8, 3, 2, 3))
DS = dict(color=BLACK, lw=1.6, ls=(0, (1.5, 2)), zorder=5)

# Plot order: quadratic (bottom), Starobinsky + flat segment, Starobinsky (top)
DRAW_ORDER = [
    ("m2phi2", "quadratic", C_QUAD, LS_QUAD, 1),
    ("starobinsky_usr", "Starobinsky + flat segment", C_USR, LS_USR, 2),
    ("starobinsky", "Starobinsky", C_NO, LS_NO, 3),
]
# Legend order: flat segment, Starobinsky, quadratic
LEGEND_MODELS = [
    ("Starobinsky + flat segment", C_USR, LS_USR),
    ("Starobinsky", C_NO, LS_NO),
    ("quadratic", C_QUAD, LS_QUAD),
]


def load_run(name):
    rows = list(csv.DictReader(open(here / "out" / f"{name}.csv")))
    keys = (
        "n_after_exit",
        "epsilon1",
        "epsilon2",
        "discord",
        "discord_ds",
        "field",
        "potential_minus_v0",
    )
    return {k: np.array([float(r[k]) for r in rows]) for k in keys}


data = {name: load_run(name) for name, *_ in DRAW_ORDER}
usr = [float(v) for v in (here / "out" / "starobinsky_usr_marks.txt").read_text().split()]

(here / "fig").mkdir(exist_ok=True)

# 1. models.png: epsilon1, epsilon2, discord
panels = [
    ("epsilon1", r"$\epsilon_H$", "log", False),
    ("epsilon2", r"$\epsilon_2$", "linear", False),
    ("discord", r"$\delta_k$", "log", True),
]

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True)
for ax, (key, ylabel, yscale, with_ds) in zip(axes, panels):
    ax.axvspan(usr[0], usr[1], color=BAND, zorder=0)
    for name, _, color, ls, z in DRAW_ORDER:
        d = data[name]
        if with_ds:
            ax.plot(d["n_after_exit"], d[key + "_ds"], **DS)
        ax.plot(d["n_after_exit"], d[key], color=color, lw=2.2, ls=ls, zorder=z)
    ax.set_yscale(yscale)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r"$N - N_{\rm exit}$")
    ax.set_xlim(-5, 51)
    ax.grid(True, color=GRID, lw=0.6)

handles = [
    plt.Line2D([], [], color=c, lw=2.2, ls=ls) for _, c, ls in LEGEND_MODELS
] + [
    plt.Line2D([], [], **DS),
    mpatches.Patch(facecolor=BAND, edgecolor="none"),
]
labels = [label for label, _, _ in LEGEND_MODELS] + [
    "de Sitter",
    r"$\epsilon_2 < -3$",
]
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=5,
    frameon=False,
    bbox_to_anchor=(0.5, 1.07),
    handlelength=4,
    columnspacing=1.2,
    handletextpad=0.6,
)
fig.tight_layout()
out_models = here / "fig" / "models.png"
fig.savefig(out_models, dpi=200, facecolor="white", bbox_inches="tight")
plt.close(fig)
print(out_models)

# 2. potentials.png
fig, (axl, axr) = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, names in ((axl, {"m2phi2"}), (axr, {"starobinsky", "starobinsky_usr"})):
    for name, _, color, ls, z in DRAW_ORDER:
        if name not in names:
            continue
        d = data[name]
        phi = d["field"]
        v = d["potential_minus_v0"]
        n = d["n_after_exit"]
        i0 = int(np.argmin(np.abs(n)))
        ax.plot(phi, v, color=color, lw=2.2, ls=ls, zorder=z)
        ax.plot(phi[i0], v[i0], "o", color=color, ms=9, mec=BLACK, mew=0.8, zorder=4)
        ax.plot(phi[-1], v[-1], "s", color=color, ms=8, mec=BLACK, mew=0.8, zorder=4)
    ax.set_xlabel(r"$\phi\ [M_{\rm pl}]$")
    ax.grid(True, color=GRID, lw=0.6)

axl.set_ylabel(r"$V\ [m^2 M_{\rm pl}^2]$")
axr.set_ylabel(r"$V / V_0$")

# Zoom inset for the flat segment
lo, hi = 4.99, 5.06
ins = axr.inset_axes([0.42, 0.12, 0.5, 0.45])
for name, _, color, ls, z in DRAW_ORDER:
    if name not in {"starobinsky_usr", "starobinsky"}:
        continue
    d = data[name]
    sel = (d["field"] >= lo) & (d["field"] <= hi)
    ins.plot(d["field"][sel], d["potential_minus_v0"][sel], color=color, lw=2.2, ls=ls, zorder=z)
ins.set_xlim(lo, hi)
ins.tick_params(labelsize=9)
ins.grid(True, color=GRID, lw=0.5)
axr.indicate_inset_zoom(ins, edgecolor=BLACK)

handles_pot = [
    plt.Line2D([], [], color=c, lw=2.2, ls=ls) for _, c, ls in LEGEND_MODELS
] + [
    plt.Line2D([], [], marker="o", ls="", color="#4D4D4D", ms=9, mec=BLACK, mew=0.8),
    plt.Line2D([], [], marker="s", ls="", color="#4D4D4D", ms=8, mec=BLACK, mew=0.8),
]
labels_pot = [label for label, _, _ in LEGEND_MODELS] + [
    "horizon exit of $k$",
    "end of inflation",
]
fig.legend(
    handles_pot,
    labels_pot,
    loc="upper center",
    ncol=5,
    frameon=False,
    bbox_to_anchor=(0.5, 1.07),
    handlelength=4,
    columnspacing=1.2,
    handletextpad=0.6,
)
fig.tight_layout()
out_potentials = here / "fig" / "potentials.png"
fig.savefig(out_potentials, dpi=200, facecolor="white", bbox_inches="tight")
plt.close(fig)
print(out_potentials)
