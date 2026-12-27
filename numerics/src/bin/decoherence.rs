use squeeze_numerics::models::{bg_at, build, Full, Model};
use squeeze_numerics::{
    discord, discord_cd, discord_cov, f_entropy, gamma_from_r_phi, gamma_to_lit, gamma_to_r_phi,
    integrate, CovOde, Ode, Settings,
};
use std::env;
use std::f64::consts::{LN_2, PI};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::process::ExitCode;

struct RfOde<G, Q> {
    g: G,
    q: Q,
}

impl<G, Q> Ode for RfOde<G, Q>
where
    G: Fn(f64) -> f64,
    Q: Fn(f64) -> f64,
{
    fn dim(&self) -> usize {
        2
    }

    fn f(&self, n: f64, y: &[f64]) -> Vec<f64> {
        let g = (self.g)(n);
        let q = (self.q)(n);
        let (r, phi) = (y[0], y[1]);
        let (s2, c2) = (2.0 * phi).sin_cos();
        vec![-g * c2, -q + g * s2 / (2.0 * r).tanh()]
    }

    fn valid(&self, y: &[f64]) -> bool {
        y[0] > 0.0
    }
}

fn ds_exact_r_phi(q: f64) -> (f64, f64) {
    let x = 1.0 / (2.0 * q);
    (x.asinh(), PI / 4.0 + x.atan() / 2.0)
}

fn exact_c_r_phi(c: f64, q: f64) -> (f64, f64) {
    let x = -q;
    let (sn, cs) = (-x).sin_cos();
    let ur = 1.0 + (c - 1.0) / (2.0 * x * x);
    let ui = -(2.0 - c) / (2.0 * x);
    let u0 = cs * ur - sn * ui;
    let u1 = cs * ui + sn * ur;
    let vsr = (1.0 - c) / (2.0 * x * x);
    let vsi = -c / (2.0 * x);
    let vs0 = cs * vsr - sn * vsi;
    let vs1 = cs * vsi + sn * vsr;
    let v0 = vs0;
    let v1 = -vs1;
    let uv0 = u0 * v0 - u1 * v1;
    let uv1 = u0 * v1 + u1 * v0;
    let n = uv0.hypot(uv1);
    let r = v0.hypot(v1).asinh();
    let phi = 0.5 * (-uv1 / n).atan2(-uv0 / n);
    (r, phi)
}

fn integrate_cov_to(
    n0: f64,
    y0: [f64; 4],
    targets: &[f64],
    p_idx: f64,
    kappa: f64,
    g_val: f64,
    rtol: f64,
) -> Vec<(f64, [f64; 4], f64)> {
    let s = Settings {
        rtol,
        atol: 1e-12,
        h0: 1e-3,
    };
    let mut results = Vec::with_capacity(targets.len());
    let mut cur_n = n0;
    let mut cur_y = y0.to_vec();
    for &t in targets {
        if t <= cur_n {
            results.push((t, [cur_y[0], cur_y[1], cur_y[2], cur_y[3]], 0.0));
            continue;
        }
        let segments: Vec<(f64, bool)> = if cur_n < 0.0 && t > 0.0 {
            vec![(0.0, false), (t, true)]
        } else {
            vec![(t, cur_n >= 0.0)]
        };
        let mut last_h = 0.0;
        for (seg_end, has_src) in segments {
            let ode = CovOde {
                g: |_| g_val,
                q: |n: f64| (-n).exp(),
                source: move |n: f64| {
                    if has_src && kappa > 0.0 {
                        2.0 * kappa * kappa * (-n).exp().powf(4.0 - p_idx)
                    } else {
                        0.0
                    }
                },
            };
            let (tn, yn, _) = integrate(
                &ode,
                cur_n,
                cur_y,
                seg_end,
                &s,
                |_| 0.1,
                |_, _| false,
                |_, _, h, _| last_h = h,
            );
            cur_n = tn;
            cur_y = yn;
        }
        results.push((cur_n, [cur_y[0], cur_y[1], cur_y[2], cur_y[3]], last_h));
    }
    results
}

fn integrate_rf_to(n0: f64, y0: [f64; 2], targets: &[f64], g_val: f64, rtol: f64) -> Vec<(f64, [f64; 2])> {
    let s = Settings {
        rtol,
        atol: 1e-12,
        h0: 1e-3,
    };
    let ode = RfOde {
        g: |_| g_val,
        q: |n: f64| (-n).exp(),
    };
    let mut results = Vec::with_capacity(targets.len());
    let mut cur_n = n0;
    let mut cur_y = y0.to_vec();
    for &t in targets {
        if t <= cur_n {
            results.push((t, [cur_y[0], cur_y[1]]));
            continue;
        }
        let (tn, yn, _) = integrate(
            &ode,
            cur_n,
            cur_y,
            t,
            &s,
            |_| 0.1,
            |_, _| false,
            |_, _, _, _| {},
        );
        cur_n = tn;
        cur_y = yn;
        results.push((cur_n, [cur_y[0], cur_y[1]]));
    }
    results
}

fn run_single(p_idx: f64, kappa: f64, n_end: f64, rtol: f64) -> std::io::Result<()> {
    let n0 = -(100.0_f64).ln();
    let q0 = (-n0).exp();
    let (r0, phi0) = ds_exact_r_phi(q0);
    let y0 = gamma_from_r_phi(r0, phi0);

    let mut targets = Vec::new();
    let mut t = n0 + 0.05;
    while t < n_end - 1e-12 {
        if t > 0.0 && (targets.last().copied().unwrap_or(n0) < 0.0) {
            targets.push(0.0);
        }
        targets.push(t);
        t += 0.05;
    }
    targets.push(n_end);

    fs::create_dir_all("out")?;
    let path = format!("out/decoherence_ds_p{p_idx}_kappa{kappa}.csv");
    let mut w = BufWriter::new(File::create(&path)?);
    writeln!(
        w,
        "n_after_exit,q,gamma11,gamma12,gamma22,det_minus_1,purity,r,phi,discord,r_lit,phi_lit,discord_lit,r_pure,r_pure_lit,h"
    )?;

    let mut write_row = |n: f64, g: [f64; 4], h: f64| -> std::io::Result<()> {
        let q = (-n).exp();
        let d = g[3];
        let purity = 1.0 / (1.0 + d);
        let (r, phi, _) = gamma_to_r_phi(&g);
        let disc = discord_cov(&g);
        let g_lit = gamma_to_lit(&g, 1.0 / q);
        let (r_lit, phi_lit, _) = gamma_to_r_phi(&g_lit);
        let disc_lit = discord_cov(&g_lit);
        let (r_pure, phi_pure) = ds_exact_r_phi(q);
        let g_pure = gamma_from_r_phi(r_pure, phi_pure);
        let g_pure_lit = gamma_to_lit(&g_pure, 1.0 / q);
        let (r_pure_lit, _, _) = gamma_to_r_phi(&g_pure_lit);
        writeln!(
            w,
            "{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e}",
            n, q, g[0], g[1], g[2], d, purity, r, phi, disc, r_lit, phi_lit, disc_lit, r_pure, r_pure_lit, h
        )
    };

    write_row(n0, y0, 0.0)?;
    let res = integrate_cov_to(n0, y0, &targets, p_idx, kappa, 1.0, rtol);
    for (n, g, h) in &res {
        write_row(*n, *g, *h)?;
    }
    w.flush()?;

    let &(nf, gf, _) = res.last().unwrap();
    let qf = (-nf).exp();
    let (rf, _, _) = gamma_to_r_phi(&gf);
    let glf = gamma_to_lit(&gf, 1.0 / qf);
    let (rlf, _, _) = gamma_to_r_phi(&glf);
    println!(
        "wrote {path} ({} rows): N={nf:.2}, purity={:.3e}, r={rf:.6}, r_lit={rlf:.6}, D={:.6}, D_lit={:.6}",
        res.len() + 1,
        1.0 / (1.0 + gf[3]),
        discord_cov(&gf),
        discord_cov(&glf),
    );
    Ok(())
}

fn det2(m: [[f64; 2]; 2]) -> f64 {
    m[0][0] * m[1][1] - m[0][1] * m[1][0]
}

fn det4(m: [[f64; 4]; 4]) -> f64 {
    let mut a = m;
    let mut det = 1.0;
    for col in 0..4 {
        let mut piv = col;
        for row in (col + 1)..4 {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        if piv != col {
            a.swap(col, piv);
            det = -det;
        }
        let d = a[col][col];
        det *= d;
        if d == 0.0 {
            return 0.0;
        }
        for row in (col + 1)..4 {
            let f = a[row][col] / d;
            for k in col..4 {
                a[row][k] -= f * a[col][k];
            }
        }
    }
    det
}

fn adesso_datta_discord(s: f64, m1: f64, m2: f64) -> (f64, bool, bool) {
    let sigma = [
        [s, 0.0, m1, m2],
        [0.0, s, m2, -m1],
        [m1, m2, s, 0.0],
        [m2, -m1, 0.0, s],
    ];
    let a = det2([[sigma[0][0], sigma[0][1]], [sigma[1][0], sigma[1][1]]]);
    let b = det2([[sigma[2][2], sigma[2][3]], [sigma[3][2], sigma[3][3]]]);
    let c = det2([[sigma[0][2], sigma[0][3]], [sigma[1][2], sigma[1][3]]]);
    let d = det4(sigma);
    let delta = a + b + 2.0 * c;
    let rad_raw = delta * delta - 4.0 * d;
    let clamped = rad_raw < 0.0;
    let rad = rad_raw.max(0.0).sqrt();
    let nu_m = (0.5 * (delta - rad)).max(1.0).sqrt();
    let nu_p = (0.5 * (delta + rad)).max(1.0).sqrt();
    let lhs = (d - a * b) * (d - a * b);
    let rhs = (1.0 + b) * c * c * (a + d);
    let branch1 = lhs <= rhs;
    let e = if branch1 {
        let num = 2.0 * c * c
            + (b - 1.0) * (d - a)
            + 2.0 * c.abs() * (c * c + (b - 1.0) * (d - a)).max(0.0).sqrt();
        num / ((b - 1.0) * (b - 1.0))
    } else {
        let rad_e = (c * c * c * c + (d - a * b) * (d - a * b) - 2.0 * c * c * (a * b + d))
            .max(0.0)
            .sqrt();
        (a * b - c * c + d - rad_e) / (2.0 * b)
    };
    let disc = f_entropy(b.sqrt()) - f_entropy(nu_m) - f_entropy(nu_p) + f_entropy(e.max(1.0).sqrt());
    (disc, clamped, branch1)
}

fn sin_minus_x_cos(x: f64) -> f64 {
    if x.abs() < 1e-2 {
        let x2 = x * x;
        x * x2 * (1.0 / 3.0 - x2 * (1.0 / 30.0 - x2 / 840.0))
    } else {
        x.sin() - x * x.cos()
    }
}

fn m1_kernel(q: f64, qp: f64) -> f64 {
    let dq = qp - q;
    dq.sin() + sin_minus_x_cos(dq) / (q * qp)
}

fn m2_kernel(q: f64, qp: f64) -> f64 {
    let dq = qp - q;
    dq.cos() - dq.sin() / qp
}

fn gl8_integrate(f: impl Fn(f64) -> f64, a: f64, b: f64, panels: usize) -> f64 {
    const X: [f64; 8] = [
        -0.9602898564975363,
        -0.7966664774136267,
        -0.525532409916329,
        -0.1834346424956498,
        0.1834346424956498,
        0.525532409916329,
        0.7966664774136267,
        0.9602898564975363,
    ];
    const W: [f64; 8] = [
        0.10122853629037626,
        0.22238103445337447,
        0.3137066458778873,
        0.362683783378362,
        0.362683783378362,
        0.3137066458778873,
        0.22238103445337447,
        0.10122853629037626,
    ];
    let h = (b - a) / panels as f64;
    let mut sum = 0.0;
    for i in 0..panels {
        let mid = a + (i as f64 + 0.5) * h;
        let half = 0.5 * h;
        let mut psum = 0.0;
        for j in 0..8 {
            psum += W[j] * f(mid + half * X[j]);
        }
        sum += half * psum;
    }
    sum
}

fn grid_targets(n0: f64, n_end: f64, step: f64) -> Vec<f64> {
    let mut v = Vec::new();
    let mut t = n0 + step;
    while t < n_end - 1e-12 {
        v.push(t);
        t += step;
    }
    v.push(n_end);
    v
}

fn run_checks() -> std::io::Result<bool> {
    let mut lines = Vec::new();
    let mut all_ok = true;
    let mut record = |name: &str, measured: &str, threshold: &str, ok: bool| {
        if !ok {
            all_ok = false;
        }
        lines.push(format!(
            "{} | {} | {} | {}",
            if ok { "PASS" } else { "FAIL" },
            name,
            measured,
            threshold
        ));
    };

    let n0 = -(100.0_f64).ln();
    let targets = grid_targets(n0, 15.0, 0.25);

    {
        let (r0, phi0) = ds_exact_r_phi((-n0).exp());
        let cov = integrate_cov_to(n0, gamma_from_r_phi(r0, phi0), &targets, 1.0, 0.0, 1.0, 1e-12);
        let rf = integrate_rf_to(n0, [r0, phi0], &targets, 1.0, 1e-12);
        let mut max_rel_r = 0.0f64;
        let mut max_e2p = 0.0f64;
        let mut max_rel_exact = 0.0f64;
        for ((n, g, _), (_, y)) in cov.iter().zip(rf.iter()) {
            let (rc, phic, _) = gamma_to_r_phi(g);
            let (re, _) = ds_exact_r_phi((-*n).exp());
            max_rel_r = max_rel_r.max(((rc - y[0]) / y[0]).abs());
            max_rel_exact = max_rel_exact.max(((rc - re) / re).abs());
            let d2p = ((2.0 * phic).cos() - (2.0 * y[1]).cos())
                .hypot((2.0 * phic).sin() - (2.0 * y[1]).sin());
            max_e2p = max_e2p.max(d2p);
        }
        record(
            "check1_ds_kappa0_rf",
            &format!("max_rel_r={max_rel_r:.3e}, max_e2phi={max_e2p:.3e}, max_rel_exact={max_rel_exact:.3e}"),
            "<= 1e-8",
            max_rel_r <= 1e-8 && max_rel_exact <= 1e-8,
        );
    }

    {
        let (r0, phi0) = exact_c_r_phi(-2.0, (-n0).exp());
        let cov = integrate_cov_to(n0, gamma_from_r_phi(r0, phi0), &targets, 1.0, 0.0, -2.0, 1e-12);
        let rf = integrate_rf_to(n0, [r0, phi0], &targets, -2.0, 1e-12);
        let mut max_rel_r = 0.0f64;
        let mut max_e2p = 0.0f64;
        for ((_, g, _), (_, y)) in cov.iter().zip(rf.iter()) {
            let (rc, phic, _) = gamma_to_r_phi(g);
            max_rel_r = max_rel_r.max(((rc - y[0]) / y[0]).abs());
            let d2p = ((2.0 * phic).cos() - (2.0 * y[1]).cos())
                .hypot((2.0 * phic).sin() - (2.0 * y[1]).sin());
            max_e2p = max_e2p.max(d2p);
        }
        record(
            "check1_g_minus2_kappa0_rf",
            &format!("max_rel_r={max_rel_r:.3e}, max_e2phi={max_e2p:.3e}"),
            "<= 1e-8",
            max_rel_r <= 1e-8,
        );
    }

    {
        let mut max_rel = 0.0f64;
        for i in 0..=200 {
            let r = 1e-3 * (50.0_f64 / 1e-3).powf(i as f64 / 200.0);
            let d_ref = discord(r);
            let d_cov = discord_cd((2.0 * r).sinh(), 0.0);
            max_rel = max_rel.max(((d_cov - d_ref) / d_ref).abs());
        }
        record(
            "check1_f_cosh2r_vs_discord",
            &format!("max_rel={max_rel:.3e}"),
            "<= 1e-12",
            max_rel <= 1e-12,
        );
    }

    {
        let (r0, phi0) = ds_exact_r_phi((-n0).exp());
        let y0 = gamma_from_r_phi(r0, phi0);
        let mut max_norm = 0.0f64;
        let mut max_delta_rel = 0.0f64;
        let mut delta_count = 0usize;
        for &p in &[1.0, 3.0, 5.0, 7.0] {
            for &kappa in &[0.1, 1.0] {
                let cov = integrate_cov_to(n0, y0, &targets, p, kappa, 1.0, 1e-10);
                for (_, g, _) in &cov {
                    let prod = g[0] * g[2];
                    let det_direct = prod - g[1] * g[1];
                    let delta = 1.0 + g[3];
                    let diff = (det_direct - delta).abs();
                    max_norm = max_norm.max(diff / prod);
                    if prod <= 1e3 * delta {
                        max_delta_rel = max_delta_rel.max(diff / delta);
                        delta_count += 1;
                    }
                }
            }
        }
        record(
            "check2_det_consistency",
            &format!(
                "max_over_g11g22={max_norm:.3e}, max_over_delta={max_delta_rel:.3e} ({delta_count} pts)"
            ),
            "<= 1e-8 / <= 1e-6",
            max_norm <= 1e-8 && max_delta_rel <= 1e-6,
        );
    }

    {
        let mut max_abs = 0.0f64;
        let mut clamped_cnt = 0usize;
        let mut b1_cnt = 0usize;
        let mut b2_cnt = 0usize;
        for &s in &[1.1_f64, 1.5, 2.0, 5.0, 10.0, 20.0] {
            for &frac in &[0.0_f64, 0.25, 0.5, 0.75, 0.99] {
                let d_lo = 1.01_f64;
                let d_hi = s * s * 0.99;
                if d_hi <= d_lo {
                    continue;
                }
                let delta = d_lo + frac * (d_hi - d_lo);
                let c = (s * s - delta).sqrt();
                for &angle in &[0.0_f64, 0.3, 0.7853981633974483, 1.2, 1.5707963267948966] {
                    let m1 = c * angle.cos();
                    let m2 = c * angle.sin();
                    let (d_ad, clamped, b1) = adesso_datta_discord(s, m1, m2);
                    if clamped {
                        clamped_cnt += 1;
                    }
                    if b1 {
                        b1_cnt += 1;
                    } else {
                        b2_cnt += 1;
                    }
                    let g = [s + m1, m2, s - m1, delta - 1.0];
                    let d_red = discord_cov(&g);
                    max_abs = max_abs.max((d_ad - d_red).abs());
                }
            }
        }
        record(
            "check3_adesso_datta",
            &format!("max_abs={max_abs:.3e}, clamped={clamped_cnt}, branch1={b1_cnt}, branch2={b2_cnt}"),
            "<= 1e-8",
            max_abs <= 1e-8,
        );
    }

    {
        let (r0, phi0) = ds_exact_r_phi((-n0).exp());
        let y0 = gamma_from_r_phi(r0, phi0);
        let pts = [12.0, 15.0];
        let mut max_slope_err = 0.0f64;
        let mut desqueeze_ok = true;
        let mut details = Vec::new();
        for &p in &[1.0, 3.0, 5.0, 7.0] {
            let cov = integrate_cov_to(n0, y0, &pts, p, 1.0, 1.0, 1e-10);
            let (n1, g1, _) = cov[0];
            let (n2, g2, _) = cov[1];
            let dn = n2 - n1;
            let (r1, _, _) = gamma_to_r_phi(&g1);
            let (r2, _, _) = gamma_to_r_phi(&g2);
            let d1 = discord_cov(&g1);
            let d2 = discord_cov(&g2);
            let g1l = gamma_to_lit(&g1, 1.0 / (-n1).exp());
            let g2l = gamma_to_lit(&g2, 1.0 / (-n2).exp());
            let (r1l, _, _) = gamma_to_r_phi(&g1l);
            let (r2l, _, _) = gamma_to_r_phi(&g2l);
            let d1l = discord_cov(&g1l);
            let d2l = discord_cov(&g2l);

            let exp_dr_lit = if p == 1.0 { 2.0 } else { (10.0 - p) / 4.0 };
            max_slope_err = max_slope_err.max(((r2l - r1l) / dn - exp_dr_lit).abs());
            if p <= 5.0 {
                let exp_dd_lit = if p == 1.0 { 4.0 / LN_2 } else { (6.0 - p) / LN_2 };
                max_slope_err = max_slope_err.max(((d2l - d1l) / dn - exp_dd_lit).abs());
            } else {
                let exp_dlnd_lit = 6.0 - p;
                max_slope_err = max_slope_err.max(((d2l.ln() - d1l.ln()) / dn - exp_dlnd_lit).abs());
            }
            if p <= 5.0 {
                let exp_dr = if p == 1.0 { 1.0 } else { (6.0 - p) / 4.0 };
                max_slope_err = max_slope_err.max(((r2 - r1) / dn - exp_dr).abs());
            }
            if p <= 3.0 {
                let exp_dd = if p == 1.0 { 2.0 / LN_2 } else { (4.0 - p) / LN_2 };
                max_slope_err = max_slope_err.max(((d2 - d1) / dn - exp_dd).abs());
            } else if p == 5.0 {
                let exp_dlnd = 4.0 - p;
                max_slope_err = max_slope_err.max(((d2.ln() - d1.ln()) / dn - exp_dlnd).abs());
            }
            if p >= 3.0 {
                let (rp, pp) = ds_exact_r_phi((-n2).exp());
                let gpl = gamma_to_lit(&gamma_from_r_phi(rp, pp), 1.0 / (-n2).exp());
                let (rpl, _, _) = gamma_to_r_phi(&gpl);
                if !(r2l < rpl) {
                    desqueeze_ok = false;
                }
                details.push(format!("p={p}:r_lit={r2l:.3}<{rpl:.3}"));
            }
        }
        record(
            "check4_asymptotic_slopes",
            &format!(
                "max_slope_err={max_slope_err:.3e}, desqueeze={desqueeze_ok} [{}]",
                details.join(", ")
            ),
            "<= 1e-3 & r_lit < r_pure_lit",
            max_slope_err <= 1e-3 && desqueeze_ok,
        );
    }

    {
        let (r0, phi0) = ds_exact_r_phi((-n0).exp());
        let y0 = gamma_from_r_phi(r0, phi0);
        let ns = [1.0, 5.0, 10.0];
        let mut max_rel = 0.0f64;
        for &p in &[1.0, 3.0, 5.0, 7.0] {
            let cov = integrate_cov_to(n0, y0, &ns, p, 1.0, 1.0, 1e-10);
            for (n, g, _) in cov {
                let q = (-n).exp();
                let (rp, pp) = ds_exact_r_phi(q);
                let pure = gamma_from_r_phi(rp, pp);
                let panels = (n * 32.0).ceil() as usize;
                let i11 = gl8_integrate(
                    |np| {
                        let qp = (-np).exp();
                        let s = 2.0 * qp.powf(4.0 - p);
                        let m1 = m1_kernel(q, qp);
                        s * m1 * m1
                    },
                    0.0,
                    n,
                    panels,
                );
                let i12 = gl8_integrate(
                    |np| {
                        let qp = (-np).exp();
                        let s = 2.0 * qp.powf(4.0 - p);
                        let m1 = m1_kernel(q, qp);
                        let m2 = m2_kernel(q, qp);
                        s * m1 * m2
                    },
                    0.0,
                    n,
                    panels,
                );
                let i22 = gl8_integrate(
                    |np| {
                        let qp = (-np).exp();
                        let s = 2.0 * qp.powf(4.0 - p);
                        let m2 = m2_kernel(q, qp);
                        s * m2 * m2
                    },
                    0.0,
                    n,
                    panels,
                );
                let qg = [pure[0] + i11, pure[1] + i12, pure[2] + i22];
                for j in 0..3 {
                    let rel = ((g[j] - qg[j]) / qg[j]).abs();
                    max_rel = max_rel.max(rel);
                }
            }
        }
        record(
            "check5_green_quadrature",
            &format!("max_rel={max_rel:.3e}"),
            "<= 1e-7",
            max_rel <= 1e-7,
        );
    }

    {
        let (r0, phi0) = ds_exact_r_phi((-n0).exp());
        let y0 = gamma_from_r_phi(r0, phi0);
        let nus = [0.0_f64, 2.0, 4.0, 6.0, 8.0];
        let kappas = [1e-4_f64, 1e-2, 1.0, 10.0];
        let ns = [10.0_f64, 15.0, 30.0];
        let mut max_rel = 0.0f64;
        let mut worst = String::new();
        let i_unit = |nu: f64, q: f64, n: f64, panels: usize| -> (f64, f64, f64) {
            let i11 = gl8_integrate(
                |np| {
                    let qp = (-np).exp();
                    let s = 2.0 * qp.powf(4.0 - nu);
                    let m1 = m1_kernel(q, qp);
                    s * m1 * m1
                },
                0.0,
                n,
                panels,
            );
            let i12 = gl8_integrate(
                |np| {
                    let qp = (-np).exp();
                    let s = 2.0 * qp.powf(4.0 - nu);
                    let m1 = m1_kernel(q, qp);
                    let m2 = m2_kernel(q, qp);
                    s * m1 * m2
                },
                0.0,
                n,
                panels,
            );
            let i22 = gl8_integrate(
                |np| {
                    let qp = (-np).exp();
                    let s = 2.0 * qp.powf(4.0 - nu);
                    let m2 = m2_kernel(q, qp);
                    s * m2 * m2
                },
                0.0,
                n,
                panels,
            );
            (i11, i12, i22)
        };
        for &nu in &nus {
            let mut quad_data = Vec::with_capacity(ns.len());
            for &n in &ns {
                let q = (-n).exp();
                let pure = [1.0 + 1.0 / (q * q), -1.0 / q, 1.0];
                let panels = (n * 32.0).ceil() as usize;
                let (i11, i12, i22) = i_unit(nu, q, n, panels);
                let c2 = gl8_integrate(
                    |np| {
                        let qp = (-np).exp();
                        let s0 = 2.0 * qp.powf(4.0 - nu);
                        s0 * (1.0 + 1.0 / (qp * qp))
                    },
                    0.0,
                    n,
                    panels,
                );
                let c4 = gl8_integrate(
                    |np| {
                        let qp = (-np).exp();
                        let s0 = 2.0 * qp.powf(4.0 - nu);
                        let inner_panels = ((np * 8.0).ceil() as usize).max(4);
                        let i11_np = gl8_integrate(
                            |npp| {
                                let qpp = (-npp).exp();
                                let s = 2.0 * qpp.powf(4.0 - nu);
                                let m1 = m1_kernel(qp, qpp);
                                s * m1 * m1
                            },
                            0.0,
                            np,
                            inner_panels,
                        );
                        s0 * i11_np
                    },
                    0.0,
                    n,
                    (n * 8.0).ceil() as usize,
                );
                quad_data.push((pure, i11, i12, i22, c2, c4));
            }
            for &kappa in &kappas {
                let k2 = kappa * kappa;
                let k4 = k2 * k2;
                let cov = integrate_cov_to(n0, y0, &ns, nu, kappa, 1.0, 1e-10);
                for (idx, &(n, g, _)) in cov.iter().enumerate() {
                    let (pure, i11, i12, i22, c2, c4) = quad_data[idx];
                    let expected = [
                        pure[0] + k2 * i11,
                        pure[1] + k2 * i12,
                        pure[2] + k2 * i22,
                        k2 * c2 + k4 * c4,
                    ];
                    let names = ["g11", "g12", "g22", "det-1"];
                    for j in 0..4 {
                        let rel = ((g[j] - expected[j]) / expected[j]).abs();
                        if rel > max_rel {
                            max_rel = rel;
                            worst = format!("nu={nu},k={kappa},N={n},{}", names[j]);
                        }
                    }
                }
            }
        }
        record(
            "check6_scan_quadrature",
            &format!("max_rel={max_rel:.3e} ({worst})"),
            "<= 1e-7",
            max_rel <= 1e-7,
        );
    }

    {
        let (r0, phi0) = ds_exact_r_phi((-n0).exp());
        let y0 = gamma_from_r_phi(r0, phi0);
        let nus = [0.0_f64, 2.0, 4.0, 6.0, 8.0];
        let kappas = [1e-4_f64, 1e-2, 1.0, 10.0];
        let ns = [10.0_f64, 15.0, 30.0];
        let obs = |n: f64, g: &[f64; 4]| -> [f64; 4] {
            let q = (-n).exp();
            let (r, _, _) = gamma_to_r_phi(g);
            let d = discord_cov(g);
            let gl = gamma_to_lit(g, 1.0 / q);
            let (rl, _, _) = gamma_to_r_phi(&gl);
            let dl = discord_cov(&gl);
            [d, dl, r, rl]
        };
        let mut max_rel_10_12 = 0.0f64;
        let mut max_rel_8_12 = 0.0f64;
        let mut max_abs_small_10_12 = 0.0f64;
        let mut worst = String::new();
        let mut worst_small = String::new();
        let obs_names = ["d", "dl", "r", "rl"];
        for &nu in &nus {
            for &kappa in &kappas {
                let c8 = integrate_cov_to(n0, y0, &ns, nu, kappa, 1.0, 1e-8);
                let c10 = integrate_cov_to(n0, y0, &ns, nu, kappa, 1.0, 1e-10);
                let c12 = integrate_cov_to(n0, y0, &ns, nu, kappa, 1.0, 1e-12);
                for i in 0..ns.len() {
                    let o8 = obs(c8[i].0, &c8[i].1);
                    let o10 = obs(c10[i].0, &c10[i].1);
                    let o12 = obs(c12[i].0, &c12[i].1);
                    for j in 0..4 {
                        if j < 2 && o12[j] < 1e-4 {
                            let abs10 = (o10[j] - o12[j]).abs();
                            if abs10 > max_abs_small_10_12 {
                                max_abs_small_10_12 = abs10;
                                worst_small = format!("nu={nu},k={kappa},N={},{}", ns[i], obs_names[j]);
                            }
                        } else {
                            let rel10 = ((o10[j] - o12[j]) / o12[j]).abs();
                            let rel8 = ((o8[j] - o12[j]) / o12[j]).abs();
                            if rel10 > max_rel_10_12 {
                                max_rel_10_12 = rel10;
                                worst = format!("nu={nu},k={kappa},N={},{}", ns[i], obs_names[j]);
                            }
                            max_rel_8_12 = max_rel_8_12.max(rel8);
                        }
                    }
                }
            }
        }
        record(
            "check7_scan_rtol",
            &format!("max_rel_10_12={max_rel_10_12:.3e} ({worst}), max_rel_8_12={max_rel_8_12:.3e}, max_abs_small_10_12={max_abs_small_10_12:.3e} ({worst_small})"),
            "rel <= 1e-6 / abs_small <= 1e-10",
            max_rel_10_12 <= 1e-6 && max_abs_small_10_12 <= 1e-10,
        );
    }

    fs::create_dir_all("out")?;
    let mut o = BufWriter::new(File::create("out/summary_decoherence_check.txt")?);
    for line in &lines {
        writeln!(o, "{line}")?;
        println!("{line}");
    }
    o.flush()?;
    Ok(all_ok)
}

fn run_scan(rtol: f64) -> std::io::Result<()> {
    let t0 = std::time::Instant::now();
    let n0 = -(100.0_f64).ln();
    let q0 = (-n0).exp();
    let (r0, phi0) = ds_exact_r_phi(q0);
    let y0 = gamma_from_r_phi(r0, phi0);
    let targets = [10.0_f64, 15.0, 30.0];
    let n_nu = 81usize;
    let n_k = 41usize;
    let n_threads = 4usize;

    let chunk_rows = (n_nu + n_threads - 1) / n_threads;
    let mut chunks: Vec<Vec<String>> = vec![Vec::new(); n_threads];

    let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    std::thread::scope(|s| {
        for (tid, out_chunk) in chunks.iter_mut().enumerate() {
            let start = tid * chunk_rows;
            let end = (start + chunk_rows).min(n_nu);
            let err_ref = &err;
            s.spawn(move || {
                for i in start..end {
                    let nu = i as f64 / 10.0;
                    for j in 0..n_k {
                        let log10_k = -4.0 + j as f64 / 8.0;
                        let kappa = 10.0_f64.powf(log10_k);
                        let res = integrate_cov_to(n0, y0, &targets, nu, kappa, 1.0, rtol);
                        for (n, g, _) in res {
                            let q = (-n).exp();
                            let d = g[3];
                            let purity = 1.0 / (1.0 + d);
                            let (r, _, _) = gamma_to_r_phi(&g);
                            let disc = discord_cov(&g);
                            let gl = gamma_to_lit(&g, 1.0 / q);
                            let (rl, _, _) = gamma_to_r_phi(&gl);
                            let disc_l = discord_cov(&gl);
                            let vals = [nu, log10_k, kappa, n, d, purity, r, disc, rl, disc_l];
                            if vals.iter().any(|v| !v.is_finite()) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(format!("non-finite value at nu={nu}, log10_kappa={log10_k}, N={n}"));
                                }
                                return;
                            }
                            out_chunk.push(format!(
                                "{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e}",
                                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7], vals[8], vals[9]
                            ));
                        }
                    }
                }
            });
        }
    });

    if let Some(msg) = err.into_inner().unwrap() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, msg));
    }

    fs::create_dir_all("out")?;
    let path = "out/decoherence_ds_scan.csv";
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(
        w,
        "nu,log10_kappa,kappa,n_after_exit,det_minus_1,purity,r,discord,r_lit,discord_lit"
    )?;
    let mut rows = 0usize;
    for chunk in chunks {
        for line in chunk {
            writeln!(w, "{line}")?;
            rows += 1;
        }
    }
    w.flush()?;
    println!("wrote {path} ({rows} rows) in {:.2}s", t0.elapsed().as_secs_f64());
    Ok(())
}

const Q_START: f64 = 100.0;

struct ModelSetup {
    model: Box<dyn Model>,
    n_exit: f64,
    n_final: f64,
    k: f64,
    n_start: f64,
    y_start: Vec<f64>,
    q0: f64,
}

fn setup_model(name: &str, s: &Settings) -> Result<ModelSetup, String> {
    let model = build(name).ok_or_else(|| format!("unknown model: {name}"))?;
    let (n_exit, n_final) = model.plan(s);
    let (c_exit, s_exit) = model.cs(n_exit);
    if c_exit != 1.0 || s_exit != 0.0 {
        return Err(format!("model {name} has c_s != 1 at n_exit: ({c_exit}, {s_exit})"));
    }
    let y_exit = bg_at(model.as_ref(), s, n_exit);
    let k = n_exit.exp() * model.hubble(n_exit, &y_exit) / c_exit;
    let n_start = n_exit - Q_START.ln();
    if n_start <= 0.0 {
        return Err(format!("n_start <= 0 for model {name}: {n_start}"));
    }
    let mut nc = n_start;
    while nc <= n_final + 1e-12 {
        let (cn, sn) = model.cs(nc.min(n_final));
        if cn != 1.0 || sn != 0.0 {
            return Err(format!("model {name} has c_s != 1 at n={nc}: ({cn}, {sn})"));
        }
        nc += 0.01;
    }
    let y_start = bg_at(model.as_ref(), s, n_start);
    let q0 = k / (n_start.exp() * model.hubble(n_start, &y_start));
    Ok(ModelSetup {
        model,
        n_exit,
        n_final,
        k,
        n_start,
        y_start,
        q0,
    })
}

struct ModelCovOde<'a> {
    m: &'a dyn Model,
    k: f64,
    n_exit: f64,
    p_idx: f64,
    kappa: f64,
    active: bool,
}

impl ModelCovOde<'_> {
    fn q_g_s(&self, n: f64, bg: &[f64]) -> (f64, f64, f64) {
        let q = self.k / (n.exp() * self.m.hubble(n, bg));
        let g = 1.0 + self.m.eps2(n, bg) / 2.0;
        let s = if self.active && self.kappa > 0.0 {
            2.0 * self.kappa * self.kappa * q * ((self.p_idx - 3.0) * (n - self.n_exit)).exp()
        } else {
            0.0
        };
        (q, g, s)
    }
}

impl Ode for ModelCovOde<'_> {
    fn dim(&self) -> usize {
        9
    }

    fn f(&self, n: f64, y: &[f64]) -> Vec<f64> {
        let bg = &y[..2];
        let mut out = self.m.f(n, bg);
        let (q, g, s) = self.q_g_s(n, bg);
        let (g11, g12, g22) = (y[2], y[3], y[4]);
        let (p11, p12, p22) = (y[6], y[7], y[8]);
        out.extend([
            2.0 * q * g12 + 2.0 * g * g11,
            q * (g22 - g11),
            -2.0 * q * g12 - 2.0 * g * g22 + s,
            s * g11,
            2.0 * q * p12 + 2.0 * g * p11,
            q * (p22 - p11),
            -2.0 * q * p12 - 2.0 * g * p22,
        ]);
        out
    }

    fn jac(&self, n: f64, y: &[f64]) -> Vec<Vec<f64>> {
        let mut j = vec![vec![0.0; 9]; 9];
        for m in 0..2 {
            let d = 1e-7 * y[m].abs().max(1.0);
            let (mut yp, mut ym) = ([y[0], y[1]], [y[0], y[1]]);
            yp[m] += d;
            ym[m] -= d;
            let (fp, fm) = (self.m.f(n, &yp), self.m.f(n, &ym));
            for i in 0..2 {
                j[i][m] = (fp[i] - fm[i]) / (2.0 * d);
            }
        }
        let (q, g, s) = self.q_g_s(n, &y[..2]);
        j[2][2] = 2.0 * g;
        j[2][3] = 2.0 * q;
        j[3][2] = -q;
        j[3][4] = q;
        j[4][3] = -2.0 * q;
        j[4][4] = -2.0 * g;
        j[5][2] = s;
        j[6][6] = 2.0 * g;
        j[6][7] = 2.0 * q;
        j[7][6] = -q;
        j[7][8] = q;
        j[8][7] = -2.0 * q;
        j[8][8] = -2.0 * g;
        j
    }
}

fn model_y0(setup: &ModelSetup) -> Vec<f64> {
    let q0 = setup.q0;
    let g11 = 1.0 + 1.0 / (q0 * q0);
    let g12 = -1.0 / q0;
    let g22 = 1.0;
    vec![
        setup.y_start[0],
        setup.y_start[1],
        g11,
        g12,
        g22,
        0.0,
        g11,
        g12,
        g22,
    ]
}

fn integrate_model_cov_to(
    setup: &ModelSetup,
    p_idx: f64,
    kappa: f64,
    targets: &[f64],
    rtol: f64,
) -> Vec<(f64, Vec<f64>)> {
    let s = Settings {
        rtol,
        atol: 1e-12,
        h0: 1e-4,
    };
    let mut results = Vec::with_capacity(targets.len());
    let mut cur_n = setup.n_start;
    let mut cur_y = model_y0(setup);
    for &t in targets {
        if t <= cur_n {
            results.push((t, cur_y.clone()));
            continue;
        }
        let segments: Vec<(f64, bool)> = if cur_n < setup.n_exit && t > setup.n_exit {
            vec![(setup.n_exit, false), (t, true)]
        } else {
            vec![(t, cur_n >= setup.n_exit)]
        };
        for (seg_end, active) in segments {
            let ode = ModelCovOde {
                m: setup.model.as_ref(),
                k: setup.k,
                n_exit: setup.n_exit,
                p_idx,
                kappa,
                active,
            };
            let (tn, yn, _) = integrate(
                &ode,
                cur_n,
                cur_y,
                seg_end,
                &s,
                |_| 0.1,
                |_, _| false,
                |_, _, _, _| {},
            );
            cur_n = tn;
            cur_y = yn;
        }
        results.push((cur_n, cur_y.clone()));
    }
    results
}

fn run_model(name: &str, p_idx: f64, kappa: f64, rtol: f64) -> Result<(), String> {
    let s = Settings {
        rtol,
        atol: 1e-12,
        h0: 1e-4,
    };
    let setup = setup_model(name, &s)?;
    fs::create_dir_all("out").map_err(|e| e.to_string())?;
    let path = format!("out/decoherence_{name}_p{p_idx}_kappa{kappa}.csv");
    let mut w = BufWriter::new(File::create(&path).map_err(|e| e.to_string())?);
    writeln!(
        w,
        "n_after_exit,q,g,epsilon1,epsilon2,field,gamma11,gamma12,gamma22,det_minus_1,purity,r,phi,discord,r_lit,discord_lit,r_pure,discord_pure,r_lit_pure,discord_lit_pure"
    )
    .map_err(|e| e.to_string())?;

    let mut rows = 0usize;
    let mut last_summary = String::new();
    let mut write_row = |n: f64, y: &[f64]| -> Result<(), String> {
        let bg = &y[..2];
        let q = setup.k / (n.exp() * setup.model.hubble(n, bg));
        let e1 = setup.model.eps1(n, bg);
        let e2 = setup.model.eps2(n, bg);
        let g = 1.0 + e2 / 2.0;
        let field = setup.model.field(bg).map(|a| a[0]).unwrap_or(f64::NAN);
        let gv = [y[2], y[3], y[4], y[5]];
        let pv = [y[6], y[7], y[8], 0.0];
        let purity = 1.0 / (1.0 + gv[3]);
        let (r, phi, _) = gamma_to_r_phi(&gv);
        let disc = discord_cov(&gv);
        let g_lit = gamma_to_lit(&gv, g / q);
        let (r_lit, _, _) = gamma_to_r_phi(&g_lit);
        let disc_lit = discord_cov(&g_lit);
        let (r_pure, _, _) = gamma_to_r_phi(&pv);
        let disc_pure = discord_cov(&pv);
        let p_lit = gamma_to_lit(&pv, g / q);
        let (r_lit_pure, _, _) = gamma_to_r_phi(&p_lit);
        let disc_lit_pure = discord_cov(&p_lit);
        let n_after = n - setup.n_exit;
        writeln!(
            w,
            "{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e}",
            n_after, q, g, e1, e2, field, gv[0], gv[1], gv[2], gv[3], purity, r, phi, disc, r_lit, disc_lit, r_pure, disc_pure, r_lit_pure, disc_lit_pure
        )
        .map_err(|e| e.to_string())?;
        rows += 1;
        last_summary = format!(
            "N={n_after:.2}, purity={purity:.3e}, r={r:.6}, r_lit={r_lit:.6}, D={disc:.6}, D_lit={disc_lit:.6}, r_pure={r_pure:.6}, r_lit_pure={r_lit_pure:.6}, D_pure={disc_pure:.6}, D_lit_pure={disc_lit_pure:.6}"
        );
        Ok(())
    };

    let y0 = model_y0(&setup);
    let mut err: Option<String> = None;
    if let Err(e) = write_row(setup.n_start, &y0) {
        return Err(e);
    }
    let ode1 = ModelCovOde {
        m: setup.model.as_ref(),
        k: setup.k,
        n_exit: setup.n_exit,
        p_idx,
        kappa,
        active: false,
    };
    let (n1, y1, _) = integrate(
        &ode1,
        setup.n_start,
        y0,
        setup.n_exit,
        &s,
        |_| 0.1,
        |_, _| false,
        |n, y, _, _| {
            if err.is_none() {
                if let Err(e) = write_row(n, y) {
                    err = Some(e);
                }
            }
        },
    );
    if let Some(e) = err {
        return Err(e);
    }
    let ode2 = ModelCovOde {
        m: setup.model.as_ref(),
        k: setup.k,
        n_exit: setup.n_exit,
        p_idx,
        kappa,
        active: true,
    };
    let (_, _, _) = integrate(
        &ode2,
        n1,
        y1,
        setup.n_final,
        &s,
        |_| 0.1,
        |_, _| false,
        |n, y, _, _| {
            if err.is_none() {
                if let Err(e) = write_row(n, y) {
                    err = Some(e);
                }
            }
        },
    );
    if let Some(e) = err {
        return Err(e);
    }
    w.flush().map_err(|e| e.to_string())?;
    println!("wrote {path} ({rows} rows): {last_summary}");
    Ok(())
}

struct FundOde<'a> {
    m: &'a dyn Model,
    k: f64,
    n_exit: f64,
    p_idx: f64,
    kappa: f64,
    active: bool,
}

impl Ode for FundOde<'_> {
    fn dim(&self) -> usize {
        9
    }

    fn f(&self, n: f64, y: &[f64]) -> Vec<f64> {
        let bg = &y[..2];
        let mut out = self.m.f(n, bg);
        let q = self.k / (n.exp() * self.m.hubble(n, bg));
        let g = 1.0 + self.m.eps2(n, bg) / 2.0;
        let s = if self.active && self.kappa > 0.0 {
            2.0 * self.kappa * self.kappa * q * ((self.p_idx - 3.0) * (n - self.n_exit)).exp()
        } else {
            0.0
        };
        let (x11, x21, x12, x22) = (y[2], y[3], y[4], y[5]);
        let w1 = -x12;
        let w2 = x11;
        out.extend([
            q * x21 + g * x11,
            -q * x11 - g * x21,
            q * x22 + g * x12,
            -q * x12 - g * x22,
            s * w1 * w1,
            s * w1 * w2,
            s * w2 * w2,
        ]);
        out
    }

    fn jac(&self, n: f64, y: &[f64]) -> Vec<Vec<f64>> {
        let mut j = vec![vec![0.0; 9]; 9];
        for m in 0..2 {
            let d = 1e-7 * y[m].abs().max(1.0);
            let (mut yp, mut ym) = ([y[0], y[1]], [y[0], y[1]]);
            yp[m] += d;
            ym[m] -= d;
            let (fp, fm) = (self.m.f(n, &yp), self.m.f(n, &ym));
            for i in 0..2 {
                j[i][m] = (fp[i] - fm[i]) / (2.0 * d);
            }
        }
        let q = self.k / (n.exp() * self.m.hubble(n, &y[..2]));
        let g = 1.0 + self.m.eps2(n, &y[..2]) / 2.0;
        j[2][2] = g;
        j[2][3] = q;
        j[3][2] = -q;
        j[3][3] = -g;
        j[4][4] = g;
        j[4][5] = q;
        j[5][4] = -q;
        j[5][5] = -g;
        j
    }
}

fn integrate_fund_to(
    setup: &ModelSetup,
    p_idx: f64,
    kappa: f64,
    targets: &[f64],
    rtol: f64,
) -> Vec<(f64, [f64; 4], [f64; 4])> {
    let s = Settings {
        rtol,
        atol: 1e-12,
        h0: 1e-4,
    };
    let q0 = setup.q0;
    let g0 = [1.0 + 1.0 / (q0 * q0), -1.0 / q0, 1.0];
    let mut cur_n = setup.n_start;
    let mut cur_y = vec![
        setup.y_start[0],
        setup.y_start[1],
        1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
    ];
    let mut results = Vec::with_capacity(targets.len());
    for &t in targets {
        if t <= cur_n {
            continue;
        }
        let segments: Vec<(f64, bool)> = if cur_n < setup.n_exit && t > setup.n_exit {
            vec![(setup.n_exit, false), (t, true)]
        } else {
            vec![(t, cur_n >= setup.n_exit)]
        };
        for (seg_end, active) in segments {
            let ode = FundOde {
                m: setup.model.as_ref(),
                k: setup.k,
                n_exit: setup.n_exit,
                p_idx,
                kappa,
                active,
            };
            let (tn, yn, _) = integrate(
                &ode,
                cur_n,
                cur_y,
                seg_end,
                &s,
                |_| 0.1,
                |_, _| false,
                |_, _, _, _| {},
            );
            cur_n = tn;
            cur_y = yn;
        }
        let (x11, x21, x12, x22) = (cur_y[2], cur_y[3], cur_y[4], cur_y[5]);
        let (j11, j12, j22) = (cur_y[6], cur_y[7], cur_y[8]);
        let m11 = g0[0] + j11;
        let m12 = g0[1] + j12;
        let m22 = g0[2] + j22;
        let g11_terms = [
            x11 * m11 * x11,
            x11 * m12 * x12,
            x12 * m12 * x11,
            x12 * m22 * x12,
        ];
        let g12_terms = [
            x11 * m11 * x21,
            x11 * m12 * x22,
            x12 * m12 * x21,
            x12 * m22 * x22,
        ];
        let g22_terms = [
            x21 * m11 * x21,
            x21 * m12 * x22,
            x22 * m12 * x21,
            x22 * m22 * x22,
        ];
        let g11: f64 = g11_terms.iter().sum();
        let g12: f64 = g12_terms.iter().sum();
        let g22: f64 = g22_terms.iter().sum();
        let cancel_of = |terms: &[f64], val: f64| -> f64 {
            let abs_sum: f64 = terms.iter().map(|v| v.abs()).sum();
            if val.abs() > 0.0 {
                abs_sum / val.abs()
            } else {
                f64::INFINITY
            }
        };
        let terms = [
            g0[0] * j22,
            g0[2] * j11,
            -2.0 * g0[1] * j12,
            j11 * j22,
            -j12 * j12,
        ];
        let det_m1: f64 = terms.iter().sum();
        let cancels = [
            cancel_of(&g11_terms, g11),
            cancel_of(&g12_terms, g12),
            cancel_of(&g22_terms, g22),
            cancel_of(&terms, det_m1),
        ];
        results.push((cur_n, [g11, g12, g22, det_m1], cancels));
    }
    results
}

fn obs_model(m: &dyn Model, k: f64, n: f64, bg: &[f64], g: &[f64; 4]) -> [f64; 5] {
    let q = k / (n.exp() * m.hubble(n, bg));
    let gv = 1.0 + m.eps2(n, bg) / 2.0;
    let (r, _, _) = gamma_to_r_phi(g);
    let d = discord_cov(g);
    let gl = gamma_to_lit(g, gv / q);
    let (rl, _, _) = gamma_to_r_phi(&gl);
    let dl = discord_cov(&gl);
    [g[3], r, rl, d, dl]
}

fn run_check_model() -> std::io::Result<bool> {
    let mut lines = Vec::new();
    let mut all_ok = true;
    let mut record = |name: &str, measured: &str, threshold: &str, ok: bool| {
        if !ok {
            all_ok = false;
        }
        lines.push(format!(
            "{} | {} | {} | {}",
            if ok { "PASS" } else { "FAIL" },
            name,
            measured,
            threshold
        ));
    };

    let models = ["starobinsky", "starobinsky_usr"];
    let ps = [1.0_f64, 3.0, 5.0, 7.0];
    let kappas = [1e-2_f64, 1.0];
    let offsets = [2.0_f64, 3.5, 4.5, 6.0, 10.0, 20.0, 50.0];
    let s10 = Settings {
        rtol: 1e-10,
        atol: 1e-12,
        h0: 1e-4,
    };

    {
        let mut max_rel = 0.0f64;
        let mut worst = String::new();
        let mut non_finite = Option::<String>::None;
        for &mname in &models {
            let setup = setup_model(mname, &s10).unwrap();
            let targets: Vec<f64> = offsets
                .iter()
                .map(|&off| if off == 50.0 { setup.n_final } else { setup.n_exit + off })
                .collect();
            let cov = integrate_model_cov_to(&setup, 1.0, 0.0, &targets, 1e-10);
            let full = Full {
                m: setup.model.as_ref(),
                k: setup.k,
            };
            let x0 = -1.0 / (2.0 * setup.q0);
            let mut cur_n = setup.n_start;
            let mut cur_y = vec![
                setup.y_start[0],
                setup.y_start[1],
                -x0.asinh(),
                PI / 4.0 - x0.atan() / 2.0,
                -setup.q0 + x0.atan(),
            ];
            for (i, &t) in targets.iter().enumerate() {
                let (tn, yn, _) = integrate(&full, cur_n, cur_y, t, &s10, |_| 0.1, |_, _| false, |_, _, _, _| {});
                cur_n = tn;
                cur_y = yn;
                let y_cov = &cov[i].1;
                let (r_cov, _, _) = gamma_to_r_phi(&[y_cov[6], y_cov[7], y_cov[8], 0.0]);
                let rel = ((r_cov - cur_y[2]) / cur_y[2]).abs();
                if !rel.is_finite() {
                    if non_finite.is_none() {
                        non_finite = Some(format!("{mname},N={:.1}", t - setup.n_exit));
                    }
                } else if rel > max_rel {
                    max_rel = rel;
                    worst = format!("{mname},N={:.1}", t - setup.n_exit);
                }
            }
        }
        let ok = non_finite.is_none() && max_rel <= 1e-6;
        let msg = if let Some(pt) = non_finite {
            format!("non-finite at {pt}, max_rel_r={max_rel:.3e} ({worst})")
        } else {
            format!("max_rel_r={max_rel:.3e} ({worst})")
        };
        record("modelcheck1_pure_vs_rf", &msg, "<= 1e-6", ok);
    }

    {
        let mut jobs = Vec::new();
        for &mname in &models {
            for &p in &ps {
                for &kappa in &kappas {
                    jobs.push((mname, p, kappa));
                }
            }
        }
        let n_threads = 4usize;
        let chunk = (jobs.len() + n_threads - 1) / n_threads;
        let mut out_c2 = vec![(0.0f64, String::new(), 0.0f64, String::new(), [0usize; 4], [0usize; 4], Option::<String>::None); n_threads];
        let mut out_c4 = vec![(0.0f64, String::new(), 0.0f64, String::new(), 0.0f64, Option::<String>::None); n_threads];
        std::thread::scope(|sc| {
            for (tid, (r2, r4)) in out_c2.iter_mut().zip(out_c4.iter_mut()).enumerate() {
                let start = tid * chunk;
                let end = (start + chunk).min(jobs.len());
                let slice = &jobs[start..end];
                sc.spawn(move || {
                    let obs_names = ["det-1", "r", "r_lit", "discord", "discord_lit"];
                    let g_names = ["g11", "g12", "g22"];
                    let s10 = Settings {
                        rtol: 1e-10,
                        atol: 1e-12,
                        h0: 1e-4,
                    };
                    for &(mname, p, kappa) in slice {
                        let setup = setup_model(mname, &s10).unwrap();
                        let targets: Vec<f64> = offsets
                            .iter()
                            .map(|&off| if off == 50.0 { setup.n_final } else { setup.n_exit + off })
                            .collect();
                        let c8 = integrate_model_cov_to(&setup, p, kappa, &targets, 1e-8);
                        let c10 = integrate_model_cov_to(&setup, p, kappa, &targets, 1e-10);
                        let c12 = integrate_model_cov_to(&setup, p, kappa, &targets, 1e-12);
                        let fund = integrate_fund_to(&setup, p, kappa, &targets, 1e-10);
                        for i in 0..targets.len() {
                            let n_off = offsets[i];
                            let y10 = &c10[i].1;
                            let fg = &fund[i].1;
                            let cancels = fund[i].2;
                            for j in 0..3 {
                                if cancels[j] <= 1e4 {
                                    r2.4[j] += 1;
                                    let rel = ((y10[2 + j] - fg[j]) / fg[j]).abs();
                                    if !rel.is_finite() {
                                        if r2.6.is_none() {
                                            r2.6 = Some(format!("{mname},p={p},k={kappa},N={n_off},{}", g_names[j]));
                                        }
                                    } else if rel > r2.0 {
                                        r2.0 = rel;
                                        r2.1 = format!("{mname},p={p},k={kappa},N={n_off},{}", g_names[j]);
                                    }
                                } else {
                                    r2.5[j] += 1;
                                }
                            }
                            if cancels[3] <= 1e4 {
                                r2.4[3] += 1;
                                let rel_d = ((y10[5] - fg[3]) / fg[3]).abs();
                                if !rel_d.is_finite() {
                                    if r2.6.is_none() {
                                        r2.6 = Some(format!("{mname},p={p},k={kappa},N={n_off},det-1"));
                                    }
                                } else if rel_d > r2.2 {
                                    r2.2 = rel_d;
                                    r2.3 = format!("{mname},p={p},k={kappa},N={n_off},det-1");
                                }
                            } else {
                                r2.5[3] += 1;
                            }

                            let g8 = [c8[i].1[2], c8[i].1[3], c8[i].1[4], c8[i].1[5]];
                            let g10 = [y10[2], y10[3], y10[4], y10[5]];
                            let g12 = [c12[i].1[2], c12[i].1[3], c12[i].1[4], c12[i].1[5]];
                            let o8 = obs_model(setup.model.as_ref(), setup.k, targets[i], &c8[i].1[..2], &g8);
                            let o10 = obs_model(setup.model.as_ref(), setup.k, targets[i], &y10[..2], &g10);
                            let o12 = obs_model(setup.model.as_ref(), setup.k, targets[i], &c12[i].1[..2], &g12);
                            for j in 0..5 {
                                if !o10[j].is_finite() || !o12[j].is_finite() {
                                    if r4.5.is_none() {
                                        r4.5 = Some(format!("{mname},p={p},k={kappa},N={n_off},{}", obs_names[j]));
                                    }
                                } else if j >= 3 && o12[j] < 1e-4 {
                                    let abs10 = (o10[j] - o12[j]).abs();
                                    if !abs10.is_finite() {
                                        if r4.5.is_none() {
                                            r4.5 = Some(format!("{mname},p={p},k={kappa},N={n_off},{}", obs_names[j]));
                                        }
                                    } else if abs10 > r4.2 {
                                        r4.2 = abs10;
                                        r4.3 = format!("{mname},p={p},k={kappa},N={n_off},{}", obs_names[j]);
                                    }
                                } else {
                                    let rel10 = ((o10[j] - o12[j]) / o12[j]).abs();
                                    let rel8 = ((o8[j] - o12[j]) / o12[j]).abs();
                                    if !rel10.is_finite() {
                                        if r4.5.is_none() {
                                            r4.5 = Some(format!("{mname},p={p},k={kappa},N={n_off},{}", obs_names[j]));
                                        }
                                    } else if rel10 > r4.0 {
                                        r4.0 = rel10;
                                        r4.1 = format!("{mname},p={p},k={kappa},N={n_off},{}", obs_names[j]);
                                    }
                                    if rel8.is_finite() && rel8 > r4.4 {
                                        r4.4 = rel8;
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });

        let mut max_g = 0.0f64;
        let mut worst_g = String::new();
        let mut max_d = 0.0f64;
        let mut worst_d = String::new();
        let mut included = [0usize; 4];
        let mut excluded = [0usize; 4];
        let mut nf2 = Option::<String>::None;
        for (mg, wg, md, wd, inc, exc, nf) in out_c2 {
            if nf2.is_none() {
                nf2 = nf;
            }
            if mg > max_g {
                max_g = mg;
                worst_g = wg;
            }
            if md > max_d {
                max_d = md;
                worst_d = wd;
            }
            for j in 0..4 {
                included[j] += inc[j];
                excluded[j] += exc[j];
            }
        }
        let any_zero = included.iter().any(|&c| c == 0);
        let ok2 = nf2.is_none() && !any_zero && max_g <= 1e-6 && max_d <= 1e-6;
        let counts = format!(
            "g11={}/{}, g12={}/{}, g22={}/{}, det-1={}/{}",
            included[0], excluded[0], included[1], excluded[1], included[2], excluded[2], included[3], excluded[3]
        );
        let msg2 = if let Some(pt) = nf2 {
            format!("non-finite at {pt}, max_rel_g={max_g:.3e} ({worst_g}), max_rel_det={max_d:.3e} ({worst_d}), inc/exc=[{counts}]")
        } else {
            format!("max_rel_g={max_g:.3e} ({worst_g}), max_rel_det={max_d:.3e} ({worst_d}), inc/exc=[{counts}]")
        };
        record("modelcheck2_fundamental", &msg2, "<= 1e-6", ok2);

        {
            let setup = setup_model("eps_ds", &s10).unwrap();
            let n0_ds = -(100.0_f64).ln();
            let (r0, phi0) = ds_exact_r_phi((-n0_ds).exp());
            let y0_ds = gamma_from_r_phi(r0, phi0);
            let obs_names = ["det-1", "r", "r_lit", "discord", "discord_lit"];
            let mut max_rel = 0.0f64;
            let mut worst = String::new();
            let mut max_abs_small = 0.0f64;
            let mut worst_small = String::new();
            let mut nf3 = Option::<String>::None;
            for &p in &[1.0_f64, 3.0, 5.0] {
                for &kappa in &kappas {
                    let c = integrate_model_cov_to(&setup, p, kappa, &[setup.n_final], 1e-10);
                    let g = [c[0].1[2], c[0].1[3], c[0].1[4], c[0].1[5]];
                    let om = obs_model(setup.model.as_ref(), setup.k, setup.n_final, &c[0].1[..2], &g);
                    let ds = integrate_cov_to(n0_ds, y0_ds, &[15.0], p, kappa, 1.0, 1e-10);
                    let gd = ds[0].1;
                    let qd = (-15.0_f64).exp();
                    let (rd, _, _) = gamma_to_r_phi(&gd);
                    let dd = discord_cov(&gd);
                    let gdl = gamma_to_lit(&gd, 1.0 / qd);
                    let (rdl, _, _) = gamma_to_r_phi(&gdl);
                    let ddl = discord_cov(&gdl);
                    let od = [gd[3], rd, rdl, dd, ddl];
                    for j in 0..5 {
                        if !om[j].is_finite() || !od[j].is_finite() {
                            if nf3.is_none() {
                                nf3 = Some(format!("eps_ds,p={p},k={kappa},N=15,{}", obs_names[j]));
                            }
                        } else if j >= 3 && od[j] < 1e-4 {
                            let abs = (om[j] - od[j]).abs();
                            if !abs.is_finite() {
                                if nf3.is_none() {
                                    nf3 = Some(format!("eps_ds,p={p},k={kappa},N=15,{}", obs_names[j]));
                                }
                            } else if abs > max_abs_small {
                                max_abs_small = abs;
                                worst_small = format!("eps_ds,p={p},k={kappa},N=15,{}", obs_names[j]);
                            }
                        } else {
                            let rel = ((om[j] - od[j]) / od[j]).abs();
                            if !rel.is_finite() {
                                if nf3.is_none() {
                                    nf3 = Some(format!("eps_ds,p={p},k={kappa},N=15,{}", obs_names[j]));
                                }
                            } else if rel > max_rel {
                                max_rel = rel;
                                worst = format!("eps_ds,p={p},k={kappa},N=15,{}", obs_names[j]);
                            }
                        }
                    }
                }
            }
            let ok3 = nf3.is_none() && max_rel <= 1e-6 && max_abs_small <= 1e-10;
            let msg3 = if let Some(pt) = nf3 {
                format!("non-finite at {pt}, max_rel={max_rel:.3e} ({worst}), max_abs_small={max_abs_small:.3e} ({worst_small})")
            } else {
                format!("max_rel={max_rel:.3e} ({worst}), max_abs_small={max_abs_small:.3e} ({worst_small})")
            };
            record("modelcheck3_de_sitter", &msg3, "rel <= 1e-6 / abs_small <= 1e-10", ok3);
        }

        let mut max_rel_10_12 = 0.0f64;
        let mut worst_10_12 = String::new();
        let mut max_abs_small = 0.0f64;
        let mut worst_small = String::new();
        let mut max_rel_8_12 = 0.0f64;
        let mut nf4 = Option::<String>::None;
        for (mr10, wr10, ma, wa, mr8, nf) in out_c4 {
            if nf4.is_none() {
                nf4 = nf;
            }
            if mr10 > max_rel_10_12 {
                max_rel_10_12 = mr10;
                worst_10_12 = wr10;
            }
            if ma > max_abs_small {
                max_abs_small = ma;
                worst_small = wa;
            }
            if mr8 > max_rel_8_12 {
                max_rel_8_12 = mr8;
            }
        }
        let ok4 = nf4.is_none() && max_rel_10_12 <= 1e-6 && max_abs_small <= 1e-10;
        let msg4 = if let Some(pt) = nf4 {
            format!("non-finite at {pt}, max_rel_10_12={max_rel_10_12:.3e} ({worst_10_12}), max_rel_8_12={max_rel_8_12:.3e}, max_abs_small_10_12={max_abs_small:.3e} ({worst_small})")
        } else {
            format!("max_rel_10_12={max_rel_10_12:.3e} ({worst_10_12}), max_rel_8_12={max_rel_8_12:.3e}, max_abs_small_10_12={max_abs_small:.3e} ({worst_small})")
        };
        record("modelcheck4_rtol", &msg4, "rel <= 1e-6 / abs_small <= 1e-10", ok4);
    }

    fs::create_dir_all("out")?;
    let mut o = BufWriter::new(File::create("out/summary_decoherence_check_model.txt")?);
    for line in &lines {
        writeln!(o, "{line}")?;
        println!("{line}");
    }
    o.flush()?;
    Ok(all_ok)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("check");
    match mode {
        "run" => {
            let p: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let kappa: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let n_end: f64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(15.0);
            let rtol: f64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1e-10);
            if let Err(e) = run_single(p, kappa, n_end, rtol) {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        "check" => match run_checks() {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::FAILURE,
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
        "scan" => {
            let rtol: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1e-10);
            if let Err(e) = run_scan(rtol) {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        "model" => {
            let Some(name) = args.get(2) else {
                eprintln!("usage: decoherence model <name> <p> <kappa> [rtol=1e-10]");
                return ExitCode::FAILURE;
            };
            let p: f64 = match args.get(3).and_then(|s| s.parse().ok()) {
                Some(v) => v,
                None => {
                    eprintln!("usage: decoherence model <name> <p> <kappa> [rtol=1e-10]");
                    return ExitCode::FAILURE;
                }
            };
            let kappa: f64 = match args.get(4).and_then(|s| s.parse().ok()) {
                Some(v) => v,
                None => {
                    eprintln!("usage: decoherence model <name> <p> <kappa> [rtol=1e-10]");
                    return ExitCode::FAILURE;
                }
            };
            let rtol: f64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1e-10);
            if let Err(e) = run_model(name, p, kappa, rtol) {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        "check-model" => match run_check_model() {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::FAILURE,
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("usage: decoherence run <p> <kappa> [N_end=15] [rtol=1e-10] | decoherence check | decoherence scan [rtol=1e-10] | decoherence model <name> <p> <kappa> [rtol=1e-10] | decoherence check-model");
            ExitCode::FAILURE
        }
    }
}
