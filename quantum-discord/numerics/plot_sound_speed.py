from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.size"] = 13

BLACK, GRAY, GRID = "#000000", "#808080", "#C8C8CB"
C_MAIN, C_SECOND, C_THIRD = "#0d366b", "#3987e5", "#86b6ef"
LS_SECOND = (0, (8, 3))
DOTTED = dict(color=BLACK, lw=1.6, ls=(0, (1.5, 2)), zorder=5)
XLABEL = r"$N - N_{\rm exit}$"
XLIM = (-5, 15.5)
XTICKS = [0, 5, 10, 15]


def load_run(name):
    with open(here / "out" / f"{name}.csv") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def load_marks(name):
    path = here / "out" / f"{name}_marks.txt"
    return [float(v) for v in path.read_text().split()] if path.exists() else []


def style_ax(ax, marks=(), show_xlabel=False):
    for m in marks:
        ax.axvline(m, color=GRAY, lw=1.2, ls=(0, (6, 3)), zorder=0)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_xlim(*XLIM)
    ax.set_xticks(XTICKS)
    if show_xlabel:
        ax.set_xlabel(XLABEL)


def save_fig(fig, filename):
    out_dir = here / "fig"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(out_path)


cs_const = load_run("cs_const")
cs_step = load_run("cs_step")
cs_none = load_run("cs_none")
step_marks = load_marks("cs_step")

# 1. cs_step.png
fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), sharex=True)
panels = [
    ("cs", r"$c_s$", "log", False),
    ("g", r"$g$", "linear", False),
    ("r", r"$r_k$", "log", True),
    ("discord", r"$\delta_k$", "log", True),
]
for i, (ax, (key, ylabel, yscale, with_ref)) in enumerate(zip(axes.flat, panels)):
    ax.plot(cs_step["n_after_exit"], cs_step[key], color=C_MAIN, lw=2.2, ls="-")
    if with_ref:
        ax.plot(cs_none["n_after_exit"], cs_none[key], **DOTTED)
    ax.set_yscale(yscale)
    ax.set_ylabel(ylabel)
    style_ax(ax, marks=step_marks, show_xlabel=(i >= 2))

handles = [
    plt.Line2D([], [], color=C_MAIN, lw=2.2, ls="-"),
    plt.Line2D([], [], **DOTTED),
]
labels = [
    r"$c_s$: $1 \to 0.1$",
    r"$c_s = 1$",
]
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 1.05),
    handlelength=4,
)
fig.tight_layout()
save_fig(fig, "cs_step.png")

# 2. cs_basis.png
fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), sharex=True)
rows = [
    (cs_const, r"$c_s = 0.1$", ()),
    (cs_step, r"$c_s$: $1 \to 0.1$", step_marks),
]
for row_idx, (d, title, marks) in enumerate(rows):
    show_xlabel = row_idx == 1

    ax_l = axes[row_idx][0]
    ax_l.plot(d["n_after_exit"], d["r"], color=C_MAIN, lw=2.2, ls="-")
    ax_l.plot(d["n_after_exit"], d["r_k"], color=C_SECOND, lw=2.2, ls=LS_SECOND)
    ax_l.set_yscale("log")
    ax_l.set_ylabel(r"$r_k$")
    ax_l.set_title(title)
    style_ax(ax_l, marks=marks, show_xlabel=show_xlabel)

    ax_r = axes[row_idx][1]
    ax_r.plot(d["n_after_exit"], d["r_k_minus_r"], color=C_THIRD, lw=2.2, ls="-")
    ax_r.plot(d["n_after_exit"], d["rho"], **DOTTED)
    ax_r.set_yscale("linear")
    ax_r.set_ylim(-0.05, 1.3)
    ax_r.set_ylabel(r"difference in $r_k$")
    ax_r.set_title(title)
    style_ax(ax_r, marks=marks, show_xlabel=show_xlabel)

handles = [
    plt.Line2D([], [], color=C_MAIN, lw=2.2, ls="-"),
    plt.Line2D([], [], color=C_SECOND, lw=2.2, ls=LS_SECOND),
    plt.Line2D([], [], color=C_THIRD, lw=2.2, ls="-"),
    plt.Line2D([], [], **DOTTED),
]
labels = [
    r"$\omega = c_s k$",
    r"$\omega = k$",
    "difference",
    r"$\rho$",
]
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4,
    frameon=False,
    bbox_to_anchor=(0.5, 1.05),
    handlelength=4,
)
fig.tight_layout()
save_fig(fig, "cs_basis.png")
