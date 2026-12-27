from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np

here = Path(__file__).parent
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.size"] = 13

BLACK, GRID, BAND = "#000000", "#C8C8CB", "#d9d9d9"
C_USR, C_NO = "#0d366b", "#3987e5"
LS_NO = (0, (8, 3))
PURE = dict(color=BLACK, lw=1.6, ls=(0, (1.5, 2)), zorder=5)


def load_run(model, p):
    rows = list(csv.DictReader(open(here / "out" / f"decoherence_{model}_p{p}_kappa0.1.csv")))
    keys = ("n_after_exit", "det_minus_1", "discord", "discord_lit", "discord_pure", "discord_lit_pure")
    return {k: np.array([float(r[k]) for r in rows]) for k in keys}


(here / "fig").mkdir(exist_ok=True)

ps = [1, 3, 5]
fig, axes = plt.subplots(3, 3, figsize=(12, 8.4), sharex=True)

y2_max = 0.0
y3_max = 0.0
data = {}
for p in ps:
    u = load_run("starobinsky_usr", p)
    n = load_run("starobinsky", p)
    data[p] = (u, n)
    mu = (u["n_after_exit"] >= 0.0) & (u["n_after_exit"] <= 12.0)
    mn = (n["n_after_exit"] >= 0.0) & (n["n_after_exit"] <= 12.0)
    y2_max = max(y2_max, float(u["discord"][mu].max()), float(n["discord"][mn].max()), float(u["discord_pure"][mu].max()))
    y3_max = max(y3_max, float(u["discord_lit"][mu].max()), float(n["discord_lit"][mn].max()), float(u["discord_lit_pure"][mu].max()))

for col, p in enumerate(ps):
    u, n = data[p]
    axes[0, col].set_title(rf"$\nu = {p}$")
    for row in range(3):
        ax = axes[row, col]
        ax.axvspan(3.105247, 4.981301, color=BAND, zorder=0)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_xlim(0, 12)

    mu_pos = u["det_minus_1"] > 0.0
    mn_pos = n["det_minus_1"] > 0.0
    mu_win = (u["n_after_exit"] >= 0.0) & (u["n_after_exit"] <= 12.0) & mu_pos
    mn_win = (n["n_after_exit"] >= 0.0) & (n["n_after_exit"] <= 12.0) & mn_pos
    y1_max = max(float(u["det_minus_1"][mu_win].max()), float(n["det_minus_1"][mn_win].max()))
    axes[0, col].plot(u["n_after_exit"][mu_pos], u["det_minus_1"][mu_pos], color=C_USR, lw=2.2, ls="-")
    axes[0, col].plot(n["n_after_exit"][mn_pos], n["det_minus_1"][mn_pos], color=C_NO, lw=2.2, ls=LS_NO)
    axes[0, col].set_yscale("log")
    axes[0, col].set_ylim(1e-4, y1_max * 3.0)
    axes[0, col].yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=7))
    axes[0, col].yaxis.set_minor_locator(mticker.NullLocator())

    axes[1, col].plot(u["n_after_exit"], u["discord"], color=C_USR, lw=2.2, ls="-")
    axes[1, col].plot(n["n_after_exit"], n["discord"], color=C_NO, lw=2.2, ls=LS_NO)
    axes[1, col].plot(u["n_after_exit"], u["discord_pure"], **PURE)
    axes[1, col].set_ylim(0, y2_max * 1.05)

    axes[2, col].plot(u["n_after_exit"], u["discord_lit"], color=C_USR, lw=2.2, ls="-")
    axes[2, col].plot(n["n_after_exit"], n["discord_lit"], color=C_NO, lw=2.2, ls=LS_NO)
    axes[2, col].plot(u["n_after_exit"], u["discord_lit_pure"], **PURE)
    axes[2, col].set_ylim(0, y3_max * 1.05)

    axes[2, col].set_xlabel(r"$N - N_{\rm exit}$")

axes[0, 0].set_ylabel(r"$\det\gamma - 1$")
axes[1, 0].set_ylabel(r"$\delta_k$")
axes[2, 0].set_ylabel(r"$\tilde\delta_k$")

handles = [
    plt.Line2D([], [], color=C_USR, lw=2.2, ls="-"),
    plt.Line2D([], [], color=C_NO, lw=2.2, ls=LS_NO),
    plt.Line2D([], [], **PURE),
    mpatches.Patch(facecolor=BAND, edgecolor="none"),
]
labels = [
    r"Starobinsky + flat segment, $\kappa = 0.1$",
    r"Starobinsky, $\kappa = 0.1$",
    r"Starobinsky + flat segment, $\kappa = 0$",
    r"$\epsilon_2 < -3$",
]
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 1.06),
    handlelength=4,
)
fig.tight_layout()
out_path = here / "fig" / "decoherence_usr.png"
fig.savefig(out_path, dpi=200, facecolor="white", bbox_inches="tight")
plt.close(fig)
print(out_path)
