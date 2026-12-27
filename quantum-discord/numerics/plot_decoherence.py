"""デコヒーレンスを入れた de Sitter の数値結果を図にする。
out/decoherence_ds_p{1,3,5,7}_kappa1.csv、out/decoherence_ds_p5_kappa{1,0.01,0.0001}.csv、
out/decoherence_ds_scan.csv を読むだけで、計算はしない。

使い方: uv run -q --with matplotlib python -I plot_decoherence.py
出力（dpi 200）: fig/decoherence_nu.png, fig/decoherence_kappa.png, fig/decoherence_map.png
"""
from pathlib import Path
import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

here = Path(__file__).parent
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.size"] = 13
BLACK, GRID, GRAY = "#000000", "#C8C8CB", "#808080"
BLUES = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
STYLES = ["-", (0, (10, 3)), (0, (8, 3, 1.5, 3)), (0, (3, 2))]
PURE = dict(color=BLACK, lw=1.6, ls=(0, (1.5, 2)), zorder=5)


def load_run(name):
    rows = list(csv.DictReader(open(here / "out" / f"decoherence_ds_{name}.csv")))
    keys = ("n_after_exit", "purity", "r", "discord", "r_lit", "discord_lit", "r_pure", "r_pure_lit")
    return {k: [float(r[k]) for r in rows] for k in keys}


def pure_discord(r_vals):
    ln2 = math.log(2.0)
    out = []
    for r in r_vals:
        s = math.sinh(r)
        n = s * s
        if n == 0.0:
            out.append(0.0)
        else:
            out.append((math.log1p(n) + n * math.log1p(1.0 / n)) / ln2)
    return out


(here / "fig").mkdir(exist_ok=True)

nus = [1, 3, 5, 7]
data_nu = {nu: load_run(f"p{nu}_kappa1") for nu in nus}
ref_nu = data_nu[1]
d_pure = pure_discord(ref_nu["r_pure"])
d_pure_lit = pure_discord(ref_nu["r_pure_lit"])

fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), sharex=True)
r_max = max(max(max(d["r"]), max(d["r_lit"])) for d in data_nu.values())
r_max = max(r_max, max(ref_nu["r_pure"]), max(ref_nu["r_pure_lit"]))
for i, nu in enumerate(nus):
    d = data_nu[nu]
    c = BLUES[i]
    ls = STYLES[i]
    axes[0, 0].plot(d["n_after_exit"], d["r"], color=c, lw=2.2, ls=ls)
    axes[0, 1].plot(d["n_after_exit"], d["r_lit"], color=c, lw=2.2, ls=ls)
    axes[1, 0].plot(d["n_after_exit"], d["discord"], color=c, lw=2.2, ls=ls)
    axes[1, 1].plot(d["n_after_exit"], d["discord_lit"], color=c, lw=2.2, ls=ls)

axes[0, 0].plot(ref_nu["n_after_exit"], ref_nu["r_pure"], **PURE)
axes[0, 1].plot(ref_nu["n_after_exit"], ref_nu["r_pure_lit"], **PURE)
axes[1, 0].plot(ref_nu["n_after_exit"], d_pure, **PURE)
axes[1, 1].plot(ref_nu["n_after_exit"], d_pure_lit, **PURE)

axes[0, 0].set_ylabel(r"$r_k$")
axes[0, 1].set_ylabel(r"$\tilde{r}_k$")
axes[1, 0].set_ylabel(r"$\delta_k$")
axes[1, 1].set_ylabel(r"$\tilde{\delta}_k$")

for col in range(2):
    axes[0, col].set_ylim(0, r_max * 1.05)
    axes[1, col].set_yscale("log")
    axes[1, col].set_ylim(1e-4, 1e2)
    axes[1, col].set_xlabel(r"$N - N_{\rm exit}$")
    axes[1, col].set_xlim(-2, 15)
    axes[1, col].set_xticks([0, 5, 10, 15])
    for row in range(2):
        axes[row, col].grid(True, color=GRID, lw=0.6)

fig.legend(
    [plt.Line2D([], [], color=BLUES[i], lw=2.2, ls=STYLES[i]) for i in range(len(nus))]
    + [plt.Line2D([], [], **PURE)],
    [rf"$\nu = {nu}$" for nu in nus] + ["pure"],
    loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.05),
    handlelength=4,
)
fig.tight_layout()
fig.savefig(here / "fig" / "decoherence_nu.png", dpi=200, facecolor="white", bbox_inches="tight")
plt.close(fig)
print("fig/decoherence_nu.png")

kappas = [("0.0001", r"$\kappa = 10^{-4}$"), ("0.01", r"$\kappa = 10^{-2}$"), ("1", r"$\kappa = 1$")]
data_k = {k: load_run(f"p5_kappa{k}") for k, _ in kappas}
ref_k = data_k["1"]
dk_pure = pure_discord(ref_k["r_pure"])
dk_pure_lit = pure_discord(ref_k["r_pure_lit"])
k_colors = [BLUES[0], BLUES[1], BLUES[3]]
k_styles = STYLES[:3]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharex=True)
for i, (k, _) in enumerate(kappas):
    d = data_k[k]
    c = k_colors[i]
    ls = k_styles[i]
    axes[0].plot(d["n_after_exit"], d["purity"], color=c, lw=2.2, ls=ls)
    axes[1].plot(d["n_after_exit"], d["discord"], color=c, lw=2.2, ls=ls)
    axes[2].plot(d["n_after_exit"], d["discord_lit"], color=c, lw=2.2, ls=ls)

axes[0].plot(ref_k["n_after_exit"], [1.0] * len(ref_k["n_after_exit"]), **PURE)
axes[1].plot(ref_k["n_after_exit"], dk_pure, **PURE)
axes[2].plot(ref_k["n_after_exit"], dk_pure_lit, **PURE)

axes[0].set_ylabel(r"${\rm Tr}\,\rho^2$")
axes[1].set_ylabel(r"$\delta_k$")
axes[2].set_ylabel(r"$\tilde{\delta}_k$")
axes[0].set_ylim(1e-16, 3)
axes[1].set_ylim(1e-4, 1e2)
axes[2].set_ylim(1e-4, 1e2)
for ax in axes:
    ax.set_yscale("log")
    ax.set_xlabel(r"$N - N_{\rm exit}$")
    ax.set_xlim(-2, 15)
    ax.grid(True, color=GRID, lw=0.6)

fig.legend(
    [plt.Line2D([], [], color=k_colors[i], lw=2.2, ls=k_styles[i]) for i in range(len(kappas))]
    + [plt.Line2D([], [], **PURE)],
    [lbl for _, lbl in kappas] + ["pure"],
    loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08),
    handlelength=4,
)
fig.tight_layout()
fig.savefig(here / "fig" / "decoherence_kappa.png", dpi=200, facecolor="white", bbox_inches="tight")
plt.close(fig)
print("fig/decoherence_kappa.png")

scan_rows = list(csv.DictReader(open(here / "out" / "decoherence_ds_scan.csv")))
nu_vals = sorted({float(r["nu"]) for r in scan_rows})
k_vals = sorted({float(r["kappa"]) for r in scan_rows})
nu_idx = {v: i for i, v in enumerate(nu_vals)}
k_idx = {v: i for i, v in enumerate(k_vals)}

n_targets = [10.0, 15.0, 30.0]
grids = {
    nt: {
        "log10_purity": [[0.0] * len(nu_vals) for _ in k_vals],
        "discord": [[0.0] * len(nu_vals) for _ in k_vals],
        "discord_lit": [[0.0] * len(nu_vals) for _ in k_vals],
    }
    for nt in n_targets
}
for r in scan_rows:
    n = float(r["n_after_exit"])
    nt = min(n_targets, key=lambda t: abs(t - n))
    i = k_idx[float(r["kappa"])]
    j = nu_idx[float(r["nu"])]
    p = float(r["purity"])
    grids[nt]["log10_purity"][i][j] = math.log10(p) if p > 0.0 else -300.0
    grids[nt]["discord"][i][j] = float(r["discord"])
    grids[nt]["discord_lit"][i][j] = float(r["discord_lit"])

g15 = grids[15.0]
d_max = max(
    max(max(row) for row in g15["discord"]),
    max(max(row) for row in g15["discord_lit"]),
)
d_min = max(
    1e-4,
    min(
        min(min(row) for row in g15["discord"]),
        min(min(row) for row in g15["discord_lit"]),
    ),
)

fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharex=True, sharey=True)

p_min = min(min(row) for row in g15["log10_purity"])
p_max = max(max(row) for row in g15["log10_purity"])
im0 = axes[0].contourf(nu_vals, k_vals, g15["log10_purity"], levels=20, cmap="Blues_r")
axes[0].axvline(2.0, color=GRAY, lw=1.5, ls="-")
axes[0].set_title(r"$\log_{10}{\rm Tr}\,\rho^2$")
fig.colorbar(im0, ax=axes[0])

d_levels = [10.0 ** (-4 + i * 0.3) for i in range(21)]
d_norm = mcolors.LogNorm(vmin=1e-4, vmax=1e2)
d15 = [[max(v, 1e-5) for v in row] for row in g15["discord"]]
dl15 = [[max(v, 1e-5) for v in row] for row in g15["discord_lit"]]

im1 = axes[1].contourf(nu_vals, k_vals, d15, levels=d_levels, cmap="Blues", norm=d_norm, extend="both")
axes[1].axvline(4.0, color=GRAY, lw=1.5, ls="-")
axes[1].set_title(r"$\delta_k$")
cb1 = fig.colorbar(im1, ax=axes[1])
cb1.set_ticks([1e-4, 1e-2, 1.0, 1e2])

im2 = axes[2].contourf(nu_vals, k_vals, dl15, levels=d_levels, cmap="Blues", norm=d_norm, extend="both")
axes[2].axvline(6.0, color=GRAY, lw=1.5, ls="-")
axes[2].set_title(r"$\tilde\delta_k$")
cb2 = fig.colorbar(im2, ax=axes[2])
cb2.set_ticks([1e-4, 1e-2, 1.0, 1e2])

contour_styles = [(10.0, (0, (2, 2))), (15.0, "-"), (30.0, (0, (6, 3)))]
for nt, ls in contour_styles:
    axes[1].contour(nu_vals, k_vals, grids[nt]["discord"], levels=[1.0], colors=[BLACK], linestyles=[ls], linewidths=1.5)
    axes[2].contour(nu_vals, k_vals, grids[nt]["discord_lit"], levels=[1.0], colors=[BLACK], linestyles=[ls], linewidths=1.5)

axes[0].set_ylabel(r"$\kappa = k_\Gamma / k$")
for ax in axes:
    ax.set_yscale("log")
    ax.set_xlim(0, 8)
    ax.set_ylim(1e-4, 10)
    ax.set_xlabel(r"$\nu$")

fig.legend(
    [plt.Line2D([], [], color=BLACK, lw=1.5, ls=ls) for _, ls in contour_styles]
    + [plt.Line2D([], [], color=GRAY, lw=1.5, ls="-")],
    [
        r"$\delta = 1$: $N - N_{\rm exit} = 10$",
        r"$\delta = 1$: $N - N_{\rm exit} = 15$",
        r"$\delta = 1$: $N - N_{\rm exit} = 30$",
        "asymptotic boundary",
    ],
    loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.14),
    handlelength=4,
)

fig.tight_layout()
fig.savefig(here / "fig" / "decoherence_map.png", dpi=200, facecolor="white", bbox_inches="tight")
plt.close(fig)
print("fig/decoherence_map.png")
