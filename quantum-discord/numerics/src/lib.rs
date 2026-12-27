//! 3 段の Radau IIA（5 次、A 安定・L 安定）と、刻み幅を自動で決める積分。
//!
//! 段の値 Z_i = y_i − y0 を、ヤコビアンを使う Newton 法で解く（行列は 3n×3n を Gauss の消去法で）。
//! 局所誤差は、1 歩（幅 h）と半歩 2 歩（幅 h/2）の差を 2^5 − 1 で割って見積もり、半歩 2 歩の値を採る。

use std::f64::consts::LN_2;

pub mod models;

/// 常微分方程式 y' = f(t, y)
pub trait Ode {
    fn dim(&self) -> usize;
    fn f(&self, t: f64, y: &[f64]) -> Vec<f64>;
    /// ∂f/∂y。既定は中心差分
    fn jac(&self, t: f64, y: &[f64]) -> Vec<Vec<f64>> {
        let n = self.dim();
        let mut j = vec![vec![0.0; n]; n];
        for m in 0..n {
            let d = 1e-7 * y[m].abs().max(1.0);
            let (mut yp, mut ym) = (y.to_vec(), y.to_vec());
            yp[m] += d;
            ym[m] -= d;
            let (fp, fm) = (self.f(t, &yp), self.f(t, &ym));
            for i in 0..n {
                j[i][m] = (fp[i] - fm[i]) / (2.0 * d);
            }
        }
        j
    }
    /// 右辺が定義される所か（例：r > 0）
    fn valid(&self, _y: &[f64]) -> bool {
        true
    }
}

pub struct Radau {
    c: [f64; 3],
    a: [[f64; 3]; 3],
}

impl Default for Radau {
    fn default() -> Self {
        let q = 6f64.sqrt();
        Radau {
            c: [(4.0 - q) / 10.0, (4.0 + q) / 10.0, 1.0],
            a: [
                [(88.0 - 7.0 * q) / 360.0, (296.0 - 169.0 * q) / 1800.0, (-2.0 + 3.0 * q) / 225.0],
                [(296.0 + 169.0 * q) / 1800.0, (88.0 + 7.0 * q) / 360.0, (-2.0 - 3.0 * q) / 225.0],
                [(16.0 - q) / 36.0, (16.0 + q) / 36.0, 1.0 / 9.0],
            ],
        }
    }
}

impl Radau {
    /// 1 歩進める。Radau IIA は c_3 = 1 で b = A の 3 行目なので、y1 = y0 + Z_3。収束しなければ None。
    pub fn step<P: Ode>(&self, p: &P, t: f64, y: &[f64], h: f64) -> Option<(Vec<f64>, usize)> {
        let n = p.dim();
        let m = 3 * n;
        let mut z = vec![0.0f64; m];
        for it in 1..=30 {
            let mut fs = Vec::with_capacity(3);
            let mut js = Vec::with_capacity(3);
            for j in 0..3 {
                let yj: Vec<f64> = (0..n).map(|i| y[i] + z[j * n + i]).collect();
                if !p.valid(&yj) {
                    return None;
                }
                fs.push(p.f(t + self.c[j] * h, &yj));
                js.push(p.jac(t + self.c[j] * h, &yj));
            }
            // 残差 G(Z) = Z − h (A ⊗ I) F(Z) と、そのヤコビアン I − h (A ⊗ I) diag(J_j)
            let mut g = vec![0.0; m];
            let mut mat = vec![vec![0.0; m]; m];
            for i in 0..3 {
                for a in 0..n {
                    let row = i * n + a;
                    let mut acc = z[row];
                    for j in 0..3 {
                        acc -= h * self.a[i][j] * fs[j][a];
                        for b in 0..n {
                            mat[row][j * n + b] -= h * self.a[i][j] * js[j][a][b];
                        }
                    }
                    mat[row][row] += 1.0;
                    g[row] = -acc;
                }
            }
            let dz = solve(mat, g)?;
            let mut norm = 0.0f64;
            for i in 0..m {
                z[i] += dz[i];
                let scale = 1e-12 + 1e-12 * (y[i % n].abs() + z[i].abs());
                norm = norm.max((dz[i] / scale).abs());
            }
            if !norm.is_finite() {
                return None;
            }
            if norm < 1.0 {
                return Some(((0..n).map(|i| y[i] + z[2 * n + i]).collect(), it));
            }
        }
        None
    }
}

/// 部分ピボット付きの Gauss の消去法
pub fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let m = b.len();
    for col in 0..m {
        let piv = (col..m).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col] == 0.0 || !a[piv][col].is_finite() {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in col + 1..m {
            let factor = a[row][col] / a[col][col];
            for k in col..m {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; m];
    for row in (0..m).rev() {
        let mut acc = b[row];
        for k in row + 1..m {
            acc -= a[row][k] * x[k];
        }
        x[row] = acc / a[row][row];
    }
    Some(x)
}

pub struct Settings {
    pub rtol: f64,
    pub atol: f64,
    pub h0: f64,
}

#[derive(Default, Debug)]
pub struct Stats {
    pub accepted: usize,
    pub rejected: usize,
    pub newton_fail: usize,
}

/// t0 から t_end まで（または stop が真になるまで）積分する。
/// max_h(t) は刻み幅の上限。採用した歩ごとに on_step(t, y, h, Newton の回数) を呼ぶ。
pub fn integrate<P: Ode>(
    p: &P,
    t0: f64,
    y0: Vec<f64>,
    t_end: f64,
    s: &Settings,
    max_h: impl Fn(f64) -> f64,
    stop: impl Fn(f64, &[f64]) -> bool,
    mut on_step: impl FnMut(f64, &[f64], f64, usize),
) -> (f64, Vec<f64>, Stats) {
    let radau = Radau::default();
    let n = p.dim();
    let (mut t, mut y, mut h) = (t0, y0, s.h0);
    let mut st = Stats::default();
    while t < t_end && !stop(t, &y) {
        if t + h > t_end {
            h = t_end - t;
        }
        let one = radau.step(p, t, &y, h);
        let half = radau
            .step(p, t, &y, h / 2.0)
            .and_then(|(ym, _)| radau.step(p, t + h / 2.0, &ym, h / 2.0));
        let (Some((y_big, _)), Some((y_two, it))) = (one, half) else {
            st.newton_fail += 1;
            h /= 4.0;
            assert!(h > 1e-300, "刻み幅が小さくなりすぎた: t = {t}");
            continue;
        };
        let mut err = 0.0f64;
        for i in 0..n {
            let sc = s.atol + s.rtol * y[i].abs().max(y_two[i].abs());
            err = err.max(((y_two[i] - y_big[i]) / 31.0 / sc).abs());
        }
        if err <= 1.0 {
            t += h;
            y = y_two;
            st.accepted += 1;
            on_step(t, &y, h, it);
        } else {
            st.rejected += 1;
        }
        let fac = if err == 0.0 { 4.0 } else { (0.9 * err.powf(-1.0 / 6.0)).clamp(0.2, 4.0) };
        h = (h * fac).min(max_h(t));
    }
    (t, y, st)
}

/// 量子ディスコード（論文の式 (44)）δ = cosh²r log₂ cosh²r − sinh²r log₂ sinh²r。
/// r が大きいと大きな数の差になるので、s = sinh²r として [ln(1+s) + s ln(1+1/s)]/ln 2 で計算する。
pub fn discord(r: f64) -> f64 {
    let s = r.sinh().powi(2);
    if s == 0.0 {
        return 0.0;
    }
    (s.ln_1p() + s * (1.0 / s).ln_1p()) / LN_2
}

/// 2×2 の行列 [[a, b], [c, d]] の固有値 ((re, im), (re, im))
pub fn eigen2(a: f64, b: f64, c: f64, d: f64) -> ((f64, f64), (f64, f64)) {
    let tr = a + d;
    let disc = (a - d).powi(2) / 4.0 + b * c;
    if disc >= 0.0 {
        let s = disc.sqrt();
        ((tr / 2.0 + s, 0.0), (tr / 2.0 - s, 0.0))
    } else {
        let s = (-disc).sqrt();
        ((tr / 2.0, s), (tr / 2.0, -s))
    }
}

pub struct CovOde<G, Q, S> {
    pub g: G,
    pub q: Q,
    pub source: S,
}

impl<G, Q, S> Ode for CovOde<G, Q, S>
where
    G: Fn(f64) -> f64,
    Q: Fn(f64) -> f64,
    S: Fn(f64) -> f64,
{
    fn dim(&self) -> usize {
        4
    }

    fn f(&self, n: f64, y: &[f64]) -> Vec<f64> {
        let g = (self.g)(n);
        let q = (self.q)(n);
        let s = (self.source)(n);
        let (g11, g12, g22) = (y[0], y[1], y[2]);
        vec![
            2.0 * q * g12 + 2.0 * g * g11,
            q * (g22 - g11),
            -2.0 * q * g12 - 2.0 * g * g22 + s,
            s * g11,
        ]
    }

    fn jac(&self, n: f64, _y: &[f64]) -> Vec<Vec<f64>> {
        let g = (self.g)(n);
        let q = (self.q)(n);
        let s = (self.source)(n);
        vec![
            vec![2.0 * g, 2.0 * q, 0.0, 0.0],
            vec![-q, 0.0, q, 0.0],
            vec![0.0, -2.0 * q, -2.0 * g, 0.0],
            vec![s, 0.0, 0.0, 0.0],
        ]
    }
}

pub fn gamma_from_r_phi(r: f64, phi: f64) -> [f64; 4] {
    let ch = (2.0 * r).cosh();
    let sh = (2.0 * r).sinh();
    let (s2, c2) = (2.0 * phi).sin_cos();
    [ch - c2 * sh, -s2 * sh, ch + c2 * sh, 0.0]
}

pub fn gamma_to_r_phi(g: &[f64]) -> (f64, f64, f64) {
    let delta = 1.0 + g[3];
    let sqrt_d = delta.sqrt();
    let diff_half = 0.5 * (g[0] - g[2]);
    let c = diff_half.hypot(g[1]);
    let r = 0.5 * (c / sqrt_d).asinh();
    let phi = 0.5 * (-g[1]).atan2(-diff_half);
    (r, phi, delta)
}

pub fn gamma_to_lit(g: &[f64], g_over_q: f64) -> [f64; 4] {
    let g11 = g[0];
    let g12_lit = g[1] + g_over_q * g11;
    let delta = 1.0 + g[3];
    let g22_lit = (delta + g12_lit * g12_lit) / g11;
    [g11, g12_lit, g22_lit, g[3]]
}

pub fn h_entropy(n: f64) -> f64 {
    if n <= 0.0 {
        return 0.0;
    }
    (n.ln_1p() + n * (1.0 / n).ln_1p()) / LN_2
}

pub fn f_entropy(x: f64) -> f64 {
    h_entropy(0.5 * (x - 1.0))
}

pub fn discord_cd(c: f64, d: f64) -> f64 {
    let delta = 1.0 + d;
    let sqrt_d = delta.sqrt();
    let s = (delta + c * c).sqrt();
    let n_s = (d + c * c) / (2.0 * (s + 1.0));
    let n_d = d / (2.0 * (sqrt_d + 1.0));
    let n_3 = d / (2.0 * (s + 1.0));
    h_entropy(n_s) - 2.0 * h_entropy(n_d) + h_entropy(n_3)
}

pub fn discord_cov(g: &[f64]) -> f64 {
    let c = (0.5 * (g[0] - g[2])).hypot(g[1]);
    discord_cd(c, g[3])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f_entropy_matches_discord() {
        for &r in &[1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0] {
            let d_ref = discord(r);
            let d_cov = discord_cd((2.0 * r).sinh(), 0.0);
            let rel = ((d_cov - d_ref) / d_ref).abs();
            assert!(rel <= 1e-12, "r={r}, rel={rel}");
        }
    }

    #[test]
    fn gamma_r_phi_roundtrip() {
        for &r in &[1e-3, 0.1, 1.0, 5.0, 12.0] {
            for &phi in &[-1.2, -0.3, 0.0, 0.4, 1.1] {
                let g = gamma_from_r_phi(r, phi);
                let (r2, phi2, delta) = gamma_to_r_phi(&g);
                assert!(((r2 - r) / r).abs() <= 1e-12, "r={r}, r2={r2}");
                assert!((delta - 1.0).abs() <= 1e-15);
                let d2p = ((2.0 * phi2).cos() - (2.0 * phi).cos())
                    .hypot((2.0 * phi2).sin() - (2.0 * phi).sin());
                assert!(d2p <= 1e-12, "phi={phi}, phi2={phi2}, d2p={d2p}");
            }
        }
    }
}
