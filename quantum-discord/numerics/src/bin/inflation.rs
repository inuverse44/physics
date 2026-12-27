//! インフレーションのモデルを選んで、背景とスクイーズパラメータ (r, φ_k, θ) を一緒に数値的に解く。
//!
//! 単位は M_pl = 1。独立変数は e-fold 数 N（a = e^N）。下付きの N は N での微分。
//!
//! スクイーズの方程式（論文の式 (30)–(32)）を N で書くと、
//!   r_N   = −g cos 2φ_k
//!   φ_k,N = −q + g coth 2r · sin 2φ_k
//!   θ_N   =  q − g tanh r · sin 2φ_k
//! ここで g ≡ 1 + ε₂/2 − s/2、q ≡ c_s k/(aH)、ε₁ = ε_H = −d ln H/dN、ε₂ = d ln ε₁/dN、
//! s = d ln c_s/dN（c_s は音速。k-inflation でなければ 1）。
//! z = a√(2ε₁)/c_s なので d ln z/dN = 1 + ε₂/2 − s。ハミルトニアンの k² が c_s²k² になり、
//! 生成・消滅演算子を論文の式 (12)–(13) の k でなく c_s k で定義すると、時間で変わる尺度の変換から
//! (z'/z) に c_s'/(2c_s) が足される。合わせて g = 1 + ε₂/2 − s/2。係数は関数 ε₁(N) と c_s(N) で決まる。
//! この式は、Mukhanov–Sasaki 方程式を直接解く経路（check_ms）と比べて確かめる。
//!
//! モデルは 2 つの形で与えられる。
//!   - ポテンシャル V(φ)：背景 φ_NN = −(3 − ε₁)(φ_N + V_φ/V)、H² = V/(3 − ε₁)、ε₁ = φ_N²/2 を解く
//!   - ε₁(N) を直接：状態 (ln H, ln ε₁) を d ln H/dN = −ε₁、d ln ε₁/dN = ε₂(N) で進める
//!
//! 使い方: inflation <model> [rtol]
//!   model: m2phi2 | starobinsky（R²）| starobinsky92 | eps_usr | eps_usr_long | cs_const | cs_step
//! 出力: out/<model>.csv、out/summary_<model>.txt

use squeeze_numerics::models::{bg_at, build, Full, Model};
use squeeze_numerics::{discord, eigen2, integrate, Ode, Settings};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};

const Q_START: f64 = 100.0; // スクイーズを解き始める q = k/(aH)

/// 検算：スクイーズの方程式を使わず、Mukhanov–Sasaki 方程式を (v, p) の線形の式として直接解く。
/// x = √(2k) v_k、y = √(2/k) p_k、Q = k/(aH)、g_z = (z'/z)/(aH) = 1 + ε₂/2 − s として
///   dx/dN = Q y + g_z x、dy/dN = −c_s² Q x − g_z y
/// （ハミルトニアン H = p p* + (z'/z)(p* v + p v*) + c_s²k² v v*、論文の式 (11) の k² を c_s²k² に）。
/// 演算子を ω = c_s k で定義すると u = (√c_s x + i y/√c_s)/2、v* = (√c_s x − i y/√c_s)/2。
struct Ms<'a> {
    m: &'a dyn Model,
    k: f64,
}

impl Ode for Ms<'_> {
    fn dim(&self) -> usize {
        6
    }
    fn f(&self, n: f64, y: &[f64]) -> Vec<f64> {
        let mut out = self.m.f(n, &y[..2]);
        let (c, s) = self.m.cs(n);
        let qq = self.k / (n.exp() * self.m.hubble(n, &y[..2]));
        let gz = 1.0 + self.m.eps2(n, &y[..2]) / 2.0 - s;
        let (xr, xi, yr, yi) = (y[2], y[3], y[4], y[5]);
        out.extend([qq * yr + gz * xr, qq * yi + gz * xi, -c * c * qq * xr - gz * yr, -c * c * qq * xi - gz * yi]);
        out
    }
}

/// (r, φ, θ) → Ms の (x, y)
fn squeeze_to_ms(c: f64, r: f64, ph: f64, th: f64) -> [f64; 4] {
    let (ur, ui) = (th.cos() * r.cosh(), -th.sin() * r.cosh()); // u = e^{−iθ} cosh r
    let a = th + 2.0 * ph; // v = −e^{ia} sinh r、v* = −e^{−ia} sinh r
    let (vcr, vci) = (-a.cos() * r.sinh(), a.sin() * r.sinh());
    let sc = c.sqrt();
    // x = (u + v*)/√c、y = −i √c (u − v*)
    let (dr, di) = (ur - vcr, ui - vci);
    [(ur + vcr) / sc, (ui + vci) / sc, sc * di, -sc * dr]
}

/// Ms の (x, y) → (r, e^{2iφ})
fn ms_to_squeeze(c: f64, x: [f64; 4]) -> (f64, (f64, f64)) {
    let sc = c.sqrt();
    // i y = (−yi, yr)
    let (ur, ui) = ((sc * x[0] - x[3] / sc) / 2.0, (sc * x[1] + x[2] / sc) / 2.0);
    let (vcr, vci) = ((sc * x[0] + x[3] / sc) / 2.0, (sc * x[1] - x[2] / sc) / 2.0);
    let (vr, vi) = (vcr, -vci); // v = (v*)*
    let (pr, pi) = (ur * vr - ui * vi, ur * vi + ui * vr);
    let nrm = pr.hypot(pi);
    ((vcr.hypot(vci)).asinh(), (-pr / nrm, -pi / nrm))
}

/// ω = k で定義した演算子での r。ω = c_s k の (r, φ, θ) から場と運動量 (v, p) に戻し、ω = k で読み直す（近似なし）
fn r_in_k_basis(c: f64, y: &[f64]) -> f64 {
    ms_to_squeeze(1.0, squeeze_to_ms(c, y[2], y[3], y[4])).0
}

/// 0.25 e-fold ごとに両方の経路を止めて比べる。r の相対差の最大と、e^{2iφ} の差の最大を返す
fn check_ms(m: &dyn Model, k: f64, n0: f64, y0: &[f64], n1: f64, s: &Settings) -> (f64, f64) {
    let full = Full { m, k };
    let ms = Ms { m, k };
    let c0 = m.cs(n0).0;
    let z = squeeze_to_ms(c0, y0[2], y0[3], y0[4]);
    let (mut ya, mut yb) = (y0.to_vec(), vec![y0[0], y0[1], z[0], z[1], z[2], z[3]]);
    let (mut n, mut max_r, mut max_p) = (n0, 0.0f64, 0.0f64);
    while n < n1 - 1e-12 {
        let nn = (n + 0.25).min(n1);
        ya = integrate(&full, n, ya, nn, s, |_| 0.1, |_, _| false, |_, _, _, _| {}).1;
        yb = integrate(&ms, n, yb, nn, s, |_| 0.1, |_, _| false, |_, _, _, _| {}).1;
        n = nn;
        let (r, (er, ei)) = ms_to_squeeze(m.cs(n).0, [yb[2], yb[3], yb[4], yb[5]]);
        max_r = max_r.max(((ya[2] - r) / r).abs());
        max_p = max_p.max(((2.0 * ya[3]).cos() - er).hypot((2.0 * ya[3]).sin() - ei));
    }
    (max_r, max_p)
}

/// de Sitter の厳密解を q = k/(aH)（= −kη）で書いたもの
fn de_sitter(q: f64) -> [f64; 3] {
    let x = -1.0 / (2.0 * q);
    [-x.asinh(), PI / 4.0 - x.atan() / 2.0, -q + x.atan()]
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let name = args.get(1).map(String::as_str).unwrap_or("m2phi2");
    let rtol: f64 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(1e-10);
    let s = Settings { rtol, atol: 1e-12, h0: 1e-4 };
    let model = build(name).unwrap_or_else(|| panic!("知らないモデル: {name}（m2phi2 | starobinsky | starobinsky92 | eps_usr | eps_usr_long | cs_const | cs_step | cs_none）"));
    let m = model.as_ref();

    // ハッブル半径を出る N で k = aH、そこから ln 100 e-fold 前（q ≈ 100）から解き始める
    let (n_exit, n_final) = m.plan(&s);
    let y_exit = bg_at(m, &s, n_exit);
    let k = n_exit.exp() * m.hubble(n_exit, &y_exit) / m.cs(n_exit).0; // 音のホライズンを出る：c_s k = aH
    let n_start = n_exit - Q_START.ln();
    assert!(n_start > 0.0, "解き始めが背景の始まりより前");
    let y_start = bg_at(m, &s, n_start);
    let full = Full { m, k };
    let (q0, _) = full.q_g(n_start, &y_start);
    let ds0 = de_sitter(q0);
    let y0 = vec![y_start[0], y_start[1], ds0[0], ds0[1], ds0[2]];
    let marks: Vec<f64> = m.marks(&s).into_iter().map(|n| n - n_exit).collect();

    fs::create_dir_all("out")?;
    fs::write(
        format!("out/{name}_marks.txt"),
        marks.iter().map(|v| format!("{v:.10}\n")).collect::<String>(),
    )?;
    let mut rows = vec![String::from(
        "n_after_exit,q,epsilon1,epsilon2,g,r,phi,theta,r_ds,phi_ds,theta_ds,discord,discord_ds,h,newton_iter,lambda1_re,lambda1_im,lambda2_re,lambda2_im,bg1_re,bg1_im,bg2_re,bg2_im,h_abs_lambda_max,field,dfield,potential_minus_v0,dfield_sr,cs,r_k,discord_k,r_k_minus_r,rho",
    )];
    let (mut max_h_lambda, mut max_abs_lambda) = (0.0f64, 0.0f64);
    let mut record = |n: f64, y: &[f64], h: f64, it: usize| {
        let (q, g) = full.q_g(n, &y[..2]);
        let ds = de_sitter(q);
        let fld = m.field(&y[..2]).unwrap_or([f64::NAN; 4]);
        let r_k = r_in_k_basis(m.cs(n).0, y);
        let j = full.jac(n, y);
        // 背景はスクイーズの変数に依らず、θ は右辺に現れないので、5×5 のヤコビアンはブロック下三角。
        // 固有値は、背景の 2×2・(r, φ_k) の 2×2 の固有値と 0 で全部になる
        let ((l1r, l1i), (l2r, l2i)) = eigen2(j[2][2], j[2][3], j[3][2], j[3][3]);
        let ((b1r, b1i), (b2r, b2i)) = eigen2(j[0][0], j[0][1], j[1][0], j[1][1]);
        let lam = [l1r.hypot(l1i), l2r.hypot(l2i), b1r.hypot(b1i), b2r.hypot(b2i)].into_iter().fold(0.0, f64::max);
        if h > 0.0 {
            max_abs_lambda = max_abs_lambda.max(lam);
            max_h_lambda = max_h_lambda.max(h * lam);
        }
        rows.push(format!(
            "{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.6e},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e}",
            n - n_exit, q, m.eps1(n, y), m.eps2(n, y), g, y[2], y[3], y[4], ds[0], ds[1], ds[2], discord(y[2]), discord(ds[0]),
            h, it, l1r, l1i, l2r, l2i, b1r, b1i, b2r, b2i, h * lam, fld[0], fld[1], fld[2], fld[3], m.cs(n).0, r_k, discord(r_k), r_k - y[2], 0.5 * (1.0 / m.cs(n).0).ln()
        ));
    };
    let (ms_r, ms_p) = check_ms(m, k, n_start, &y0, n_final, &s);
    record(n_start, &y0, 0.0, 0);
    let (n_last, y_last, st) = integrate(&full, n_start, y0, n_final, &s, |_| 0.1, |_, _| false, &mut record);
    let mut w = BufWriter::new(File::create(format!("out/{name}.csv"))?);
    for row in &rows {
        writeln!(w, "{row}")?;
    }
    w.flush()?;

    let (q_last, _) = full.q_g(n_last, &y_last);
    let ds_last = de_sitter(q_last);
    let path = format!("out/summary_{name}.txt");
    let mut o = BufWriter::new(File::create(&path)?);
    writeln!(o, "{}", m.describe())?;
    writeln!(o, "rtol = {:e}, atol = {:e}", s.rtol, s.atol)?;
    writeln!(o, "ハッブル半径を出る N = {n_exit:.6}、解き始め N − N_exit = {:.4}（q = {q0:.4}）、解き終わり N − N_exit = {:.4}", n_start - n_exit, n_final - n_exit)?;
    writeln!(o, "印（N − N_exit）: {:?}", marks.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>())?;
    writeln!(o, "採用した歩 {}、誤差で棄却 {}、Newton が収束せず刻みを縮めた {}", st.accepted, st.rejected, st.newton_fail)?;
    writeln!(o, "終わりの r = {:.10}（同じ q の de Sitter では {:.10}）", y_last[2], ds_last[0])?;
    writeln!(o, "終わりの φ_k = {:.10}（π/2 = {:.10}）", y_last[3], PI / 2.0)?;
    writeln!(o, "終わりの δ = {:.10}（de Sitter では {:.10}）", discord(y_last[2]), discord(ds_last[0]))?;
    let rk = r_in_k_basis(m.cs(n_last).0, &y_last);
    writeln!(o, "ω = k の基底：終わりの r = {rk:.10}、δ = {:.10}（ω = c_s k との差 Δr = {:.10}、½ln(1/c_s) = {:.10}）", discord(rk), rk - y_last[2], 0.5 * (1.0 / m.cs(n_last).0).ln())?;
    writeln!(o, "終わりの ε₁ = {:.6e}", m.eps1(n_last, &y_last))?;
    writeln!(o, "ヤコビアンの固有値の絶対値の最大: {:.3e}、h·|λ| の最大: {:.3}", max_abs_lambda, max_h_lambda)?;
    writeln!(o, "検算（Mukhanov–Sasaki を直接、0.25 e-fold ごと）: r の相対差の最大 {ms_r:.3e}、e^{{2iφ}} の差の最大 {ms_p:.3e}")?;
    o.flush()?;
    print!("{}", fs::read_to_string(&path)?);
    Ok(())
}
