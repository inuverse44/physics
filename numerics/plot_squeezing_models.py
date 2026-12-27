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
C_USR, C_NO = "#0d366b", "#3987e5"
LS_NO = (0, (8, 3))
DS = dict(color=BLACK, lw=1.6, ls=(0, (1.5, 2)), zorder=5)


def load_run(name):
    rows = list(csv.DictReader(open(here / "out" / f"{name}.csv")))
    keys = ("n_after_exit", "g", "phi", "r", "r_ds")
    return {k: np.array([float(r[k]) for r in rows]) for k in keys}


def wrap_phi(phi):
    return (phi + 0.1) % np.pi - 0.1


(here / "fig").mkdir(exist_ok=True)

u = load_run("starobinsky_usr")
n = load_run("starobinsky")

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True)

for ax in axes:
    ax.axvspan(3.105247, 4.981301, color=BAND, zorder=0)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_xlim(-2, 12)
    ax.set_xlabel(r"$N - N_{\rm exit}$")

axes[0].plot(u["n_after_exit"], u["g"], color=C_USR, lw=2.2, ls="-")
axes[0].plot(n["n_after_exit"], n["g"], color=C_NO, lw=2.2, ls=LS_NO)
axes[0].set_ylim(-3, 14)
axes[0].set_ylabel(r"$g$")

axes[1].plot(u["n_after_exit"], wrap_phi(u["phi"]), color=C_USR, lw=2.2, ls="-")
axes[1].plot(n["n_after_exit"], wrap_phi(n["phi"]), color=C_NO, lw=2.2, ls=LS_NO)
axes[1].set_ylim(-0.1, 1.75)
axes[1].set_yticks([0.0, np.pi / 4.0, np.pi / 2.0])
axes[1].set_yticklabels([r"$0$", r"$\pi/4$", r"$\pi/2$"])
axes[1].set_ylabel(r"$\varphi_k$")

axes[2].plot(u["n_after_exit"], u["r"], color=C_USR, lw=2.2, ls="-")
axes[2].plot(n["n_after_exit"], n["r"], color=C_NO, lw=2.2, ls=LS_NO)
axes[2].plot(u["n_after_exit"], u["r_ds"], **DS)
axes[2].set_ylim(0, 12.5)
axes[2].set_ylabel(r"$r_k$")

handles = [
    plt.Line2D([], [], color=C_USR, lw=2.2, ls="-"),
    plt.Line2D([], [], color=C_NO, lw=2.2, ls=LS_NO),
    plt.Line2D([], [], **DS),
    mpatches.Patch(facecolor=BAND, edgecolor="none"),
]
labels = [
    r"Starobinsky + flat segment",
    r"Starobinsky",
    r"de Sitter",
    r"$\epsilon_2 < -3$",
]
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4,
    frameon=False,
    bbox_to_anchor=(0.5, 1.07),
    handlelength=4,
)
fig.tight_layout()
out_path = here / "fig" / "squeezing_models.png"
fig.savefig(out_path, dpi=200, facecolor="white", bbox_inches="tight")
plt.close(fig)
print(out_path)
