"""Two-field slow-roll response. Planck units, angles in degrees, K = ln(k/q)."""
import csv
import sys
from math import sin, cos, radians, log

BANDS = (4, 8)
RADII = (14, 15, 16, 17, 18)


def initial(mass, angle, radius):
    """mass denotes m_chi/m_phi, not the squared ratio."""
    if not (mass >= 1 and 0 < angle < 90 and radius > 0):
        raise ValueError("Require mass >= 1, 0 < angle < 90 and radius > 0")
    p, c = radius*cos(radians(angle)), radius*sin(radians(angle))
    return p, c, p*p + mass**2*c*c


def crossing(mass, angle, radius, K, reference_d=None):
    """Return phi_k, chi_k, D_k, r_k^2 and epsilon_k on the inflationary branch.

    Keep reference_d fixed when perturbing the initial angle at fixed k.
    The bracket below is intended for the finite scan in this directory.
    """
    mu = mass**2
    p, c, d0 = initial(mass, angle, radius)
    if reference_d is None:
        reference_d = d0
    lo, hi = 0., 1.
    for _ in range(55):
        z = (lo+hi)/2
        x, y = p*z, c*z**mu
        d, r2 = x*x+mu*y*y, x*x+y*y
        residual = (radius**2-r2)/4 + log(d/reference_d)/2 - K
        if residual < 0:
            hi = z
        else:
            lo = z
    eps = 2*(x*x+mu**2*y*y)/d**2
    if abs(residual) > 1e-10 or eps >= 1:
        raise ValueError("No valid crossing found in the scan bracket")
    return x, y, d, r2, eps


def beta(mass, angle, radius, K):
    mu = mass**2
    p, c, d0 = initial(mass, angle, radius)
    x, y, d, r2, eps = crossing(mass, angle, radius, K)
    return (1+2/r2)/(1-eps)*2*(mu-1)/radius**2 * d0/(p*c)*(x*y/d)**2


def fit(radius, target, seed):
    """Newton solve in mass and degrees. Out-of-domain steps discard the seed."""
    m, t = seed

    def f(a, b):
        return [log(beta(a, b, radius, k)/v) for k, v in zip(BANDS, target)]

    for _ in range(35):
        if not (1 < m < 4 and .1 < t < 89.9):
            return None
        x, y = f(m, t)
        if max(abs(x), abs(y)) < 1e-11:
            return m, t
        h = 1e-5
        a, c = [(u-v)/(2*h) for u, v in zip(f(m+h, t), f(m-h, t))]
        b, d = [(u-v)/(2*h) for u, v in zip(f(m, t+h), f(m, t-h))]
        det = a*d-b*c
        if abs(det) < 1e-12:
            return None
        m, t = m+(b*y-d*x)/det, t+(c*x-a*y)/det
    return None


def tilt(mass, angle, radius):
    p, c, d = initial(mass, angle, radius)
    eps = 2*(p*p+mass**4*c*c)/d**2
    return 1-(2*eps+4/radius**2)/(1-eps)


def scan():
    target = [beta(2, 45, 16, k) for k in BANDS]
    ref = beta(2, 45, 16, 13)**2
    for r in RADII:
        roots = []
        for i in (1.2, 1.6, 2, 2.5, 3):
            for j in (10, 25, 40, 55, 70, 80):
                pair = fit(r, target, (i, j))
                if pair and not any(max(abs(a-b) for a,b in zip(pair,z)) < 1e-7 for z in roots):
                    roots.append(pair)
        if not roots:
            raise RuntimeError(f"No converged fit for radius {r}")
        for m, t in roots:
            a, b, c = (beta(m, t, r, k) for k in (*BANDS, 13))
            yield [r, m, t, a, b, c*c, 100*(c*c/ref-1), tilt(m, t, r), len(roots)]


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['radius_Mpl', 'mass_ratio', 'angle_deg', 'beta4', 'beta8',
                  'E33_K13', 'E33_delta_percent', 'ns_q', 'roots_found'])
    out.writerows(scan())
