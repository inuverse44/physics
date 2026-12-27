import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

SLOPE = np.sqrt(2 / 3)
PHI1, WIDTH, DELTA = 5.03, 0.00962, 1e-4
NAMES = ("starobinsky", "starobinsky_usr")
PS = (1, 3, 5, 7)
KAPPAS = ("0.01", "0.1", "1")
TARGETS = (2, 3.5, 4.5, 6, 10, 20, 50)
LIMIT = 1e-6


def sigmoid(x):
    return 0.5 * (1 + np.tanh(x / 2))


def potential(name, phi):
    psi, dpsi = phi, 1.0
    if name == "starobinsky_usr":
        x = phi - PHI1
        psi = phi - DELTA * (np.logaddexp(0, x / DELTA) - np.logaddexp(0, (x - WIDTH) / DELTA))
        dpsi = 1 - (sigmoid(x / DELTA) - sigmoid((x - WIDTH) / DELTA))
    e = np.exp(-SLOPE * psi)
    return (1 - e) ** 2, 2 * SLOPE * e * (1 - e) * dpsi


def background(name, y):
    v, dv = potential(name, y[0])
    eps = y[1] ** 2 / 2
    return -(3 - eps) * (y[1] + dv / v), v / (3 - eps)


def read(name, p, kappa):
    with open(f"out/decoherence_{name}_p{p}_kappa{kappa}.csv") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def past_end(_, y):
    return y[1] ** 2 / 2 - 1.05


past_end.terminal = True


def check(job):
    name, p = job
    data = {k: read(name, p, k) for k in KAPPAS}
    v0, dv0 = potential(name, 6.0)
    bg = solve_ivp(lambda n, y: [y[1], background(name, y)[0]], (0, 135), [6.0, -dv0 / v0], method="DOP853",
                   rtol=3e-13, atol=1e-16, max_step=0.05, dense_output=True, events=past_end)
    eps_last = data["1"][-1]["epsilon1"]
    n_final = brentq(lambda n: bg.sol(n)[1] ** 2 / 2 - eps_last, bg.t[-1] - 3, bg.t[-1], xtol=1e-13)
    n_exit = n_final - data["1"][-1]["n_after_exit"]
    ln_k = n_exit + 0.5 * np.log(background(name, bg.sol(n_exit))[1])

    def q_g(n):
        y = bg.sol(n)
        ddphi, h2 = background(name, y)
        return np.exp(ln_k - n) / np.sqrt(h2), 1 + ddphi / y[1]

    def source(n, q):
        return 2 * q * np.exp((p - 3) * (n - n_exit))

    def backward(n, z):
        q, g = q_g(n)
        s = source(n, q)
        a1, a2, b1, b2 = z
        return [-(a1 * g - a2 * q), -(a1 * q - a2 * g), -(b1 * g - b2 * q), -(b1 * q - b2 * g)], s

    def backward_with_source(n, z):
        d, s = backward(n, z[:4])
        return d + [-s * z[1] ** 2, -s * z[1] * z[3], -s * z[3] ** 2]

    opt = dict(method="DOP853", rtol=1e-12, atol=1e-25, max_step=0.1)
    n_start = n_exit - np.log(100)
    q0 = q_g(n_start)[0]
    g0 = np.array([[1 + 1 / q0**2, -1 / q0], [-1 / q0, 1.0]])
    out = []
    for kappa in KAPPAS:
        k2 = float(kappa) ** 2
        picks = [min(data[kappa], key=lambda r: abs(r["n_after_exit"] - t)) for t in TARGETS]

        def forward(n, y):
            q, g = q_g(n)
            s = k2 * source(n, q) if n >= n_exit else 0.0
            return [2 * q * y[1] + 2 * g * y[0], q * (y[2] - y[0]), -2 * q * y[1] - 2 * g * y[2] + s, s * y[0]]

        y0 = [g0[0, 0], g0[0, 1], g0[1, 1], 0.0]
        at_exit = solve_ivp(forward, (n_start, n_exit), y0, **opt).y[:, -1]
        at_exit[3] = 0.0
        times = [n_exit + r["n_after_exit"] for r in picks]
        times[-1] = min(times[-1], n_final)
        dets = solve_ivp(forward, (n_exit, n_final), at_exit, t_eval=times, **opt).y[3]
        for r, n, det in zip(picks, times, dets):
            z = solve_ivp(backward_with_source, (n, n_exit), [1, 0, 0, 1, 0, 0, 0], **opt).y[:, -1]
            x = solve_ivp(lambda t, w: backward(t, w)[0], (n_exit, n_start), z[:4], **opt).y[:, -1].reshape(2, 2)
            gamma = x @ g0 @ x.T + k2 * np.array([[z[4], z[5]], [z[5], z[6]]])
            pairs = {"g11": (gamma[0, 0], r["gamma11"]), "g12": (gamma[0, 1], r["gamma12"]),
                     "g22": (gamma[1, 1], r["gamma22"]), "det-1": (det, r["det_minus_1"])}
            for label, (value, ref) in pairs.items():
                out.append((abs(ref / value - 1), label, name, p, kappa, round(r["n_after_exit"], 2)))
    return out


def main():
    jobs = [(m, p) for m in NAMES for p in PS]
    with ProcessPoolExecutor(4) as ex:
        res = [r for part in ex.map(check, jobs) for r in part]
    expected = len(jobs) * len(KAPPAS) * len(TARGETS) * 4
    ok = len(res) == expected and all(np.isfinite(r[0]) and r[0] <= LIMIT for r in res)
    for label in ("g11", "g12", "g22", "det-1"):
        w = max((r for r in res if r[1] == label), key=lambda r: r[0] if np.isfinite(r[0]) else np.inf)
        print(f"{label}: max_rel={w[0]:.3e} ({w[2]},p={w[3]},k={w[4]},N={w[5]})")
    print(f"{'PASS' if ok else 'FAIL'} | backward solution | {len(res)}/{expected} points | <= {LIMIT:g}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
