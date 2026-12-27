use crate::{integrate, Ode, Settings};

/// 背景のモデル。状態は 2 つ（ポテンシャルなら (φ, φ_N)、ε₁(N) なら (ln H, ln ε₁)）
pub trait Model {
    fn y0(&self) -> Vec<f64>;
    fn f(&self, n: f64, y: &[f64]) -> Vec<f64>;
    fn hubble(&self, n: f64, y: &[f64]) -> f64;
    fn eps1(&self, n: f64, y: &[f64]) -> f64;
    fn eps2(&self, n: f64, y: &[f64]) -> f64;
    /// ハッブル半径を出る N（k = aH となる所）と、解き終える N
    fn plan(&self, s: &Settings) -> (f64, f64);
    /// 図に印を付ける N（USR の始まりと終わりなど）。無ければ空
    fn marks(&self, _s: &Settings) -> Vec<f64> {
        vec![]
    }
    fn describe(&self) -> String;
    /// ポテンシャルのモデルだけ：[φ, φ_N, V − V0, スローロールの速さ −V_φ/V]
    fn field(&self, _y: &[f64]) -> Option<[f64; 4]> {
        None
    }
    /// 音速 c_s(N) と s = d ln c_s/dN（k-inflation でなければ 1 と 0）
    fn cs(&self, _n: f64) -> (f64, f64) {
        (1.0, 0.0)
    }
}

pub struct Bg<'a>(pub &'a dyn Model);

impl Ode for Bg<'_> {
    fn dim(&self) -> usize {
        2
    }
    fn f(&self, n: f64, y: &[f64]) -> Vec<f64> {
        self.0.f(n, y)
    }
}

/// 背景だけを解き、h(N, y) が負から正に変わる N を直線補間で返す
pub fn crossing(m: &dyn Model, s: &Settings, n_max: f64, h: impl Fn(f64, &[f64]) -> f64) -> f64 {
    let y0 = m.y0();
    let mut prev = (0.0, h(0.0, &y0));
    let mut found = f64::NAN;
    integrate(&Bg(m), 0.0, y0, n_max, s, |_| 0.01, |n, y| h(n, y) >= 0.0, |n, y, _, _| {
        let v = h(n, y);
        if v >= 0.0 && found.is_nan() {
            found = prev.0 + (0.0 - prev.1) * (n - prev.0) / (v - prev.1);
        }
        prev = (n, v);
    });
    assert!(!found.is_nan(), "背景の中で印の所が見つからない");
    found
}

pub fn bg_at(m: &dyn Model, s: &Settings, n: f64) -> Vec<f64> {
    integrate(&Bg(m), 0.0, m.y0(), n, s, |_| 0.1, |_, _| false, |_, _, _, _| {}).1
}

// ---------- ポテンシャルのモデル ----------

pub struct Potential {
    pub name: &'static str,
    pub v: Box<dyn Fn(f64) -> f64>,
    pub dv: Box<dyn Fn(f64) -> f64>,
    pub phi_init: f64,
    pub v0: f64, // 図で V − V0 を出すための定数（V の形は変えない）
    pub plan: Box<dyn Fn(&Potential, &Settings) -> (f64, f64)>,
    pub marks: Box<dyn Fn(&Potential, &Settings) -> Vec<f64>>,
    pub describe: String,
}

impl Potential {
    fn parts(&self, y: &[f64]) -> (f64, f64, f64) {
        let (phi, dphi) = (y[0], y[1]);
        let eps = dphi * dphi / 2.0;
        let v = (self.v)(phi);
        let ddphi = -(3.0 - eps) * (dphi + (self.dv)(phi) / v);
        (eps, (v / (3.0 - eps)).sqrt(), ddphi)
    }
}

impl Model for Potential {
    fn y0(&self) -> Vec<f64> {
        let phi = self.phi_init;
        vec![phi, -(self.dv)(phi) / (self.v)(phi)] // スローロールの近似 φ_N ≈ −V_φ/V で始める
    }
    fn f(&self, _n: f64, y: &[f64]) -> Vec<f64> {
        vec![y[1], self.parts(y).2]
    }
    fn hubble(&self, _n: f64, y: &[f64]) -> f64 {
        self.parts(y).1
    }
    fn eps1(&self, _n: f64, y: &[f64]) -> f64 {
        self.parts(y).0
    }
    fn field(&self, y: &[f64]) -> Option<[f64; 4]> {
        let phi = y[0];
        Some([phi, y[1], (self.v)(phi) - self.v0, -(self.dv)(phi) / (self.v)(phi)])
    }
    fn eps2(&self, _n: f64, y: &[f64]) -> f64 {
        2.0 * self.parts(y).2 / y[1]
    }
    fn plan(&self, s: &Settings) -> (f64, f64) {
        (self.plan)(self, s)
    }
    fn marks(&self, s: &Settings) -> Vec<f64> {
        (self.marks)(self, s)
    }
    fn describe(&self) -> String {
        format!("{}: {}", self.name, self.describe)
    }
}

/// m²φ²（m は q = k/(aH) に効かないので 1）。終わり（ε₁ = 1）の 50 e-fold 前にハッブル半径を出る k
pub fn m2phi2() -> Potential {
    Potential {
        name: "m2phi2",
        v: Box::new(|p| p * p / 2.0),
        dv: Box::new(|p| p),
        phi_init: 17.0,
        v0: 0.0,
        plan: Box::new(|m, s| {
            let n_end = crossing(m, s, 200.0, |n, y| m.eps1(n, y) - 1.0);
            (n_end - 50.0, n_end)
        }),
        marks: Box::new(|_, _| vec![]),
        describe: "V = m²φ²/2, φ0 = 17, k は ε₁ = 1 の 50 e-fold 前に出る".into(),
    }
}

/// Starobinsky の R² インフレーション（Einstein フレーム）：V = (1 − e^{−√(2/3)φ})²（全体の大きさは q に効かないので 1）。
/// 終わり（ε₁ = 1）の 50 e-fold 前にハッブル半径を出る k
pub fn starobinsky_r2() -> Potential {
    let a = (2.0f64 / 3.0).sqrt();
    Potential {
        name: "starobinsky",
        v: Box::new(move |p| (1.0 - (-a * p).exp()).powi(2)),
        dv: Box::new(move |p| 2.0 * a * (-a * p).exp() * (1.0 - (-a * p).exp())),
        phi_init: 6.0,
        v0: 0.0,
        plan: Box::new(|m, s| {
            let n_end = crossing(m, s, 300.0, |n, y| m.eps1(n, y) - 1.0);
            (n_end - 50.0, n_end)
        }),
        marks: Box::new(|_, _| vec![]),
        describe: "V ∝ (1 − e^{−√(2/3)φ})², φ0 = 6, k は ε₁ = 1 の 50 e-fold 前に出る".into(),
    }
}

/// ln(1 + e^x) を桁あふれなく
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

// R² の Starobinsky に、V が一定の区間 [φ1, φ1 + L] を挟んだモデル。
// ψ(φ) = φ − R(φ − φ1)、R(x) は x を [0, L] に幅 δ でなめらかに切り詰めたもの。V(φ) = V_R²(ψ(φ))。
// 区間の外では V_R² をずらしただけ、区間の中では ψ = φ1 で一定。場は大きい φ から転がり込み、区間で USR になる。
// 区間の幅 L は、入る時の速さ |φ_N| の 1/3（摩擦だけで進める距離、約 0.0090）より少し長い。場は出口の手前でほぼ止まり、端の丸みに残る小さい勾配で出る。
const SU_PHI1: f64 = 5.03;
const SU_L: f64 = 0.00962;
const SU_DELTA: f64 = 1e-4;

pub fn starobinsky_usr() -> Potential {
    let a = (2.0f64 / 3.0).sqrt();
    let clip = |x: f64| SU_DELTA * (softplus(x / SU_DELTA) - softplus((x - SU_L) / SU_DELTA));
    let dclip = |x: f64| sigmoid(x / SU_DELTA) - sigmoid((x - SU_L) / SU_DELTA);
    let psi = move |p: f64| p - clip(p - SU_PHI1);
    Potential {
        name: "starobinsky_usr",
        v: Box::new(move |p| (1.0 - (-a * psi(p)).exp()).powi(2)),
        dv: Box::new(move |p| {
            let e = (-a * psi(p)).exp();
            2.0 * a * e * (1.0 - e) * (1.0 - dclip(p - SU_PHI1))
        }),
        phi_init: 6.0,
        v0: 0.0,
        plan: Box::new(|m, s| {
            let n_end = crossing(m, s, 300.0, |n, y| m.eps1(n, y) - 1.0);
            (n_end - 50.0, n_end)
        }),
        marks: Box::new(|m, s| {
            // ε₂ が −3 を下に越える所と、上に越えて戻る所
            let n0 = crossing(m, s, 300.0, |n, y| -3.0 - m.eps2(n, y));
            let n1 = crossing(m, s, 300.0, |n, y| if n < n0 + 0.1 { -1.0 } else { m.eps2(n, y) + 3.0 });
            vec![n0, n1]
        }),
        describe: format!("V ∝ (1 − e^{{−√(2/3)ψ}})², ψ = φ − clip(φ − φ1), φ1 = {SU_PHI1}, L = {SU_L}, δ = {SU_DELTA}, φ0 = 6, k は ε₁ = 1 の 50 e-fold 前に出る"),
    }
}

/// log cosh x を桁あふれなく
fn log_cosh(x: f64) -> f64 {
    let a = x.abs();
    a + (-2.0 * a).exp().ln_1p() - std::f64::consts::LN_2
}

/// Starobinsky (1992) の折れ線ポテンシャル V = V0 + A(φ)·φ。φ = 0 で傾きが A+ から A− に変わる。
/// 折れ目は幅 Δ の tanh で滑らかにする：V_φ = A− + (A+ − A−)(1 + tanh(φ/Δ))/2
const SB_V0: f64 = 1.0;
const SB_AP: f64 = 1.414_213_562e-2; // ε₁ ≈ (A+/V0)²/2 = 1e-4
const SB_AM: f64 = 1.414_213_562e-5; // A−/A+ = 1e-3（USR は約 ln(A+/A−)/3 ≈ 2.3 e-fold）
const SB_DELTA: f64 = 1e-5;

pub fn starobinsky92() -> Potential {
    let v = |p: f64| {
        SB_V0 + SB_AM * p + (SB_AP - SB_AM) / 2.0 * (p + SB_DELTA * log_cosh(p / SB_DELTA))
    };
    let dv = |p: f64| SB_AM + (SB_AP - SB_AM) * (1.0 + (p / SB_DELTA).tanh()) / 2.0;
    Potential {
        name: "starobinsky92",
        v: Box::new(v),
        dv: Box::new(dv),
        phi_init: 0.2,
        v0: SB_V0,
        plan: Box::new(|m, s| {
            let n_kink = crossing(m, s, 100.0, |_, y| -y[0]);
            (n_kink - 3.0, n_kink + 12.0)
        }),
        marks: Box::new(|m, s| {
            // 折れ目と、ε₂ が −3 を上に越えて戻る所（USR の終わりの目安）
            let n_kink = crossing(m, s, 100.0, |_, y| -y[0]);
            let n_usr_end = crossing(m, s, n_kink + 30.0, |n, y| if n < n_kink + 0.1 { -1.0 } else { m.eps2(n, y) + 3.0 });
            vec![n_kink, n_usr_end]
        }),
        describe: format!("V0 = {SB_V0}, A+ = {SB_AP:e}, A− = {SB_AM:e}, Δ = {SB_DELTA:e}, φ_init = 0.2, k は折れ目の 3 e-fold 前に出る"),
    }
}

// ---------- ε₁(N) を直接与えるモデル ----------

/// ε₁ と c_s を N の関数で直接与える。
///   ε₂(N) = −6 w(N)：w は N1〜N2 の箱を幅 σ の tanh で滑らかにしたもの（usr が None なら ε₂ = 0）
///   c_s(N) = c1 + (c2 − c1)(1 + tanh((N − Nc)/σc))/2（c1 = c2 なら一定）
pub struct EpsUsr {
    pub name: &'static str,
    pub eps_sr: f64,
    pub usr: Option<(f64, f64, f64)>,
    pub cs: (f64, f64, f64, f64), // (c1, c2, Nc, σc)
    pub exit: f64,
    pub end: f64,
}

impl Model for EpsUsr {
    fn cs(&self, n: f64) -> (f64, f64) {
        let (c1, c2, nc, sc) = self.cs;
        let t = ((n - nc) / sc).tanh();
        let c = c1 + (c2 - c1) * (1.0 + t) / 2.0;
        (c, (c2 - c1) * (1.0 - t * t) / (2.0 * sc) / c)
    }
    fn y0(&self) -> Vec<f64> {
        vec![0.0, self.eps_sr.ln()] // (ln H, ln ε₁)
    }
    fn f(&self, n: f64, y: &[f64]) -> Vec<f64> {
        vec![-y[1].exp(), self.eps2(n, y)]
    }
    fn hubble(&self, _n: f64, y: &[f64]) -> f64 {
        y[0].exp()
    }
    fn eps1(&self, _n: f64, y: &[f64]) -> f64 {
        y[1].exp()
    }
    fn eps2(&self, n: f64, _y: &[f64]) -> f64 {
        match self.usr {
            Some((n1, n2, sg)) => -6.0 * (((n - n1) / sg).tanh() - ((n - n2) / sg).tanh()) / 2.0,
            None => 0.0,
        }
    }
    fn plan(&self, _s: &Settings) -> (f64, f64) {
        (self.exit, self.end)
    }
    fn marks(&self, _s: &Settings) -> Vec<f64> {
        let mut v = match self.usr {
            Some((n1, n2, _)) => vec![n1, n2],
            None => vec![],
        };
        if self.cs.0 != self.cs.1 {
            v.push(self.cs.2);
        }
        v
    }
    fn describe(&self) -> String {
        format!(
            "{}: ε₁ = {:e}、USR（N1, N2, σ）= {:?}、c_s（c1, c2, Nc, σc）= {:?}、c_s k = aH となる N = {}",
            self.name, self.eps_sr, self.usr, self.cs, self.exit
        )
    }
}

pub struct Full<'a> {
    pub m: &'a dyn Model,
    pub k: f64,
}

impl Full<'_> {
    pub fn q_g(&self, n: f64, y: &[f64]) -> (f64, f64) {
        let (c, s) = self.m.cs(n);
        (c * self.k / (n.exp() * self.m.hubble(n, y)), 1.0 + self.m.eps2(n, y) / 2.0 - s / 2.0)
    }
}

impl Ode for Full<'_> {
    fn dim(&self) -> usize {
        5
    }
    fn f(&self, n: f64, y: &[f64]) -> Vec<f64> {
        let mut out = self.m.f(n, &y[..2]);
        let (q, g) = self.q_g(n, &y[..2]);
        let (r, ph) = (y[2], y[3]);
        let (s2, c2) = (2.0 * ph).sin_cos();
        out.extend([-g * c2, -q + g * s2 / (2.0 * r).tanh(), q - g * r.tanh() * s2]);
        out
    }
    fn valid(&self, y: &[f64]) -> bool {
        y[2] > 0.0
    }
}

pub fn build(name: &str) -> Option<Box<dyn Model>> {
    let model: Box<dyn Model> = match name {
        "m2phi2" => Box::new(m2phi2()),
        "starobinsky92" => Box::new(starobinsky92()),
        "starobinsky" => Box::new(starobinsky_r2()),
        "starobinsky_usr" => Box::new(starobinsky_usr()),
        "eps_usr" => Box::new(EpsUsr {
            name: "eps_usr", eps_sr: 1e-3, usr: Some((10.0, 12.5, 0.1)), cs: (1.0, 1.0, 0.0, 1.0), exit: 7.0, end: 24.5,
        }),
        // eps_usr と同じで、出てから 50 e-fold 後まで解く（記事の図で quadratic・Starobinsky と横軸をそろえる）
        "eps_usr_long" => Box::new(EpsUsr {
            name: "eps_usr_long", eps_sr: 1e-3, usr: Some((10.0, 12.5, 0.1)), cs: (1.0, 1.0, 0.0, 1.0), exit: 7.0, end: 57.0,
        }),
        // eps_usr と同じ USR で、k は USR に入って 1 e-fold 後に出る（Raveendran ら 2022 の図 1 の赤に当たる）
        "eps_usr_in" => Box::new(EpsUsr {
            name: "eps_usr_in", eps_sr: 1e-3, usr: Some((10.0, 12.5, 0.1)), cs: (1.0, 1.0, 0.0, 1.0), exit: 11.0, end: 24.5,
        }),
        // USR の 8 e-fold 前に出る k（同じ図 1 の青に当たる）。A.5 の「約半分を失う」を確かめる
        "eps_usr_early" => Box::new(EpsUsr {
            name: "eps_usr_early", eps_sr: 1e-3, usr: Some((15.0, 17.5, 0.1)), cs: (1.0, 1.0, 0.0, 1.0), exit: 7.0, end: 29.5,
        }),
        // c_s = 0.1 で一定、ε₁ = 1e−12 でほぼ de Sitter（厳密解 r = −arcsinh(1/(2 c_s k η)) と比べる）
        "cs_const" => Box::new(EpsUsr {
            name: "cs_const", eps_sr: 1e-12, usr: None, cs: (0.1, 0.1, 0.0, 1.0), exit: 7.0, end: 22.0,
        }),
        // ε₁ = 1e−3 のスローロールで、音のホライズンを出た 3 e-fold 後に c_s が 1 → 0.1（幅 0.1 の tanh）
        "cs_step" => Box::new(EpsUsr {
            name: "cs_step", eps_sr: 1e-3, usr: None, cs: (1.0, 0.1, 10.0, 0.1), exit: 7.0, end: 22.0,
        }),
        // cs_step と同じで、c_s = 1 のまま（比べる相手）
        "cs_none" => Box::new(EpsUsr {
            name: "cs_none", eps_sr: 1e-3, usr: None, cs: (1.0, 1.0, 0.0, 1.0), exit: 7.0, end: 22.0,
        }),
        "eps_ds" => Box::new(EpsUsr {
            name: "eps_ds", eps_sr: 1e-12, usr: None, cs: (1.0, 1.0, 0.0, 1.0), exit: 7.0, end: 22.0,
        }),
        _ => return None,
    };
    Some(model)
}
