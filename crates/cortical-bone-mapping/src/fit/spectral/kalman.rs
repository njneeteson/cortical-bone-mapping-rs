//! One profile's negative log-likelihood under the spectral model, by a
//! Kalman filter, with its gradient and a generalised Gauss–Newton block.
//!
//! State `s_j = (ε_j, ε_{j−1}, ν_j, ν_{j−1})`: the trabecular texture and
//! the scanner noise, both AR(2) ([`super::Ar2`]); transition and process
//! noise
//!
//! ```text
//! F = [[a1, a2, 0, 0], [1, 0, 0, 0], [0, 0, b1, b2], [0, 0, 1, 0]],
//! Q = diag(s², 0, sn², 0),
//! ```
//!
//! started from their stationary distribution. Observation
//! `y_j − μ_j = h_jᵀ s_j`, `h_j = (g_j, 0, 1, 0)`, with the texture's amplitude
//!
//! ```text
//! g(x) = κ Φ((x − p)/w) + (1 − κ) Φ((x − e)/w),   p = m − t/2,  e = m + t/2:
//! ```
//!
//! none in soft tissue, `κ` (the cortex's texture relative to the
//! trabeculae's: pores) in the cortex, full beyond the endosteal edge, each
//! switching over the blur's width `w`. Samples without data (zero weight)
//! are predicted over but not observed.
//!
//! The cost is `Σ_j ½ v_j²/S_j + ½ ln(S_j / S°_j)` over the innovations `v_j`
//! and their variances `S_j`, where `S°_j` is the innovation variance of the
//! noise alone (a constant of the data's layout, so the cost is zero-based:
//! without texture its log term vanishes, and with white noise it is
//! `½ Σ r²/σn²`).
//!
//! **Derivatives.** The filter's gains depend only on `m` and `t` (through
//! `g`), not on the mean, so `v` is linear in the mean `μ`: its derivative
//! with respect to a mean parameter is the same filter applied to that
//! column of `−∂μ/∂p` (with the gains of the data pass). The derivatives
//! through `g` are carried by forward-mode dual numbers in `(m, t)`. With
//! `u_j = ∂v_j/∂p + ∂_g v_j` (the gate's part on `m`, `t` only), the gradient
//! is `Σ (v/S) ∂v/∂p + ∂_g C` and the curvature block is the generalised
//! Gauss–Newton `Σ_j u_j u_jᵀ / S_j + ½ Σ_j (∂_g S_j / S_j)(∂_g S_j / S_j)ᵀ`
//! (positive semi-definite; the Fisher information's structure, at the
//! observed rather than the expected innovations).
//!
//! **Cortical pores** (optional; [`super::Pores`]). Each sample of the
//! cortex is bone or pore, a hidden two-state Markov chain `z_j` (pores a
//! fraction `π` of the cortex, `L` samples long on average). A pore lowers
//! the sample by `c_j u_j`, `u_j ~ N(δ, τ²)` (its depth, uniform over the
//! contrast: partial volume), with
//!
//! ```text
//! c(x) = Φ((x − p)/w) − Φ((x − e)/w)
//! ```
//!
//! the cortex's indicator, so outside the cortex both states predict the
//! same and the chain has no effect. The filter is the first-order
//! generalised pseudo-Bayesian one (a Gaussian sum collapsed at every
//! sample): with the predicted state, the bone state's innovation is
//! `(v, S)` as above, the pore state's `(v + c δ, S + c² τ²)`; the cost is
//! the negative log of their mixture, weighted by the chain's prior `α_j`;
//! each state updates the filter, and the two are merged by their posterior
//! weights `β_j` (means and covariances matched). The mixture is not linear
//! in the mean, so all derivatives are carried by dual numbers in all five
//! parameters, and the curvature block is the generalised Gauss–Newton of
//! the two states weighted by `β_j` (that of EM's expected complete-data
//! likelihood).

use std::ops::{Add, Div, Mul, Sub};

use super::dual::Dual;
use super::{Noise, Pores, Texture};
use crate::model::{eval, eval_grad, Params, NPARAM};
use crate::util::sym5;

/// The scalars the filter runs on: plain values, or values with their
/// derivatives (dual numbers).
pub(crate) trait Num:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Mul<f64, Output = Self>
{
    fn c(v: f64) -> Self;
    fn val(self) -> f64;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
}

impl Num for f64 {
    #[inline]
    fn c(v: f64) -> Self {
        v
    }
    #[inline]
    fn val(self) -> f64 {
        self
    }
    #[inline]
    fn exp(self) -> Self {
        f64::exp(self)
    }
    #[inline]
    fn ln(self) -> Self {
        f64::ln(self)
    }
}

impl<const N: usize> Num for Dual<N> {
    #[inline]
    fn c(v: f64) -> Self {
        Dual::c(v)
    }
    #[inline]
    fn val(self) -> f64 {
        self.v
    }
    #[inline]
    fn exp(self) -> Self {
        Dual::exp(self)
    }
    #[inline]
    fn ln(self) -> Self {
        Dual::ln(self)
    }
}

/// What the filter reports at an observed sample.
pub(crate) struct Step<S> {
    pub v: S,
    pub s: S,
    pub k: [S; 4],
    pub g: S,
    /// `S°_j`.
    pub s_noise: f64,
}

/// The transition `F` of the texture and the noise (module documentation).
#[derive(Clone, Copy)]
struct Transition {
    a: [f64; 2],
    b: [f64; 2],
}

impl Transition {
    fn new(tex: &Texture, noise: &Noise) -> Self {
        Transition {
            a: [tex.ar.a1, tex.ar.a2],
            b: [noise.ar.a1, noise.ar.a2],
        }
    }

    /// `F x`.
    #[inline]
    fn apply<S: Num>(&self, x: [S; 4]) -> [S; 4] {
        [
            x[0] * self.a[0] + x[1] * self.a[1],
            x[0],
            x[2] * self.b[0] + x[3] * self.b[1],
            x[2],
        ]
    }
}

/// A 2×2 stationary covariance block `[[γ0, γ1], [γ1, γ0]]`.
#[inline]
fn block(ar: &super::Ar2) -> [[f64; 2]; 2] {
    let (g0, g1) = ar.stationary();
    [[g0, g1], [g1, g0]]
}

/// The filter's state and covariance, started from the stationary
/// distributions, and the noise alone's covariance (for `S°`).
struct Filter<S> {
    f: Transition,
    q: [f64; 4],
    s: [S; 4],
    p: [[S; 4]; 4],
    noise: [f64; 2],
    pn: [[f64; 2]; 2],
}

impl<S: Num> Filter<S> {
    fn new(tex: &Texture, noise: &Noise) -> Self {
        let z = S::c(0.0);
        let (bt, bn) = (block(&tex.ar), block(&noise.ar));
        let mut p = [[z; 4]; 4];
        for a in 0..2 {
            for b in 0..2 {
                p[a][b] = S::c(bt[a][b]);
                p[2 + a][2 + b] = S::c(bn[a][b]);
            }
        }
        Filter {
            f: Transition::new(tex, noise),
            q: [tex.ar.s2, 0.0, noise.ar.s2, 0.0],
            s: [z; 4],
            p,
            noise: [noise.ar.a1, noise.ar.a2],
            pn: bn,
        }
    }

    /// Predict one sample on: `s ← F s`, `P ← F P Fᵀ + Q`; the noise alone
    /// likewise.
    fn predict(&mut self) {
        let f = self.f;
        self.s = f.apply(self.s);
        let p = &mut self.p;
        let mut fp = [[S::c(0.0); 4]; 4];
        for b in 0..4 {
            let col = f.apply([p[0][b], p[1][b], p[2][b], p[3][b]]);
            for a in 0..4 {
                fp[a][b] = col[a];
            }
        }
        for a in 0..4 {
            p[a] = f.apply(fp[a]);
            p[a][a] = p[a][a] + S::c(self.q[a]);
        }
        let b = self.noise;
        let fnoise = |x: [f64; 2]| [x[0] * b[0] + x[1] * b[1], x[0]];
        let pn = self.pn;
        let c0 = fnoise([pn[0][0], pn[1][0]]);
        let c1 = fnoise([pn[0][1], pn[1][1]]);
        let r0 = fnoise([c0[0], c1[0]]);
        let r1 = fnoise([c0[1], c1[1]]);
        self.pn = [[r0[0] + self.q[2], r0[1]], [r1[0], r1[1]]];
    }

    /// `S°_j`, the noise alone's innovation variance, after which `ν_j` is
    /// known exactly.
    fn observe_noise(&mut self) -> f64 {
        let pn = self.pn;
        let s_noise = pn[0][0];
        let k1 = pn[1][0] / s_noise;
        self.pn = [[0.0, 0.0], [0.0, pn[1][1] - k1 * pn[0][1]]];
        s_noise
    }

    /// `P h` for `h = (g, 0, 1, 0)`, and the innovation's prediction
    /// `hᵀ s`.
    fn project(&self, g: S) -> ([S; 4], S) {
        let p = &self.p;
        (
            std::array::from_fn(|a| p[a][0] * g + p[a][2]),
            self.s[0] * g + self.s[2],
        )
    }
}

/// Run the filter over `n` samples: `resid(j)` is `y_j − μ_j`, `gate(j)` the
/// texture's gate, `obs(j)` whether the sample has data; `each` is called at
/// every observed sample with its innovation.
pub(crate) fn filter<S: Num>(
    n: usize,
    obs: impl Fn(usize) -> bool,
    resid: impl Fn(usize) -> f64,
    gate: impl Fn(usize) -> S,
    tex: &Texture,
    noise: &Noise,
    mut each: impl FnMut(usize, Step<S>),
) {
    let mut fl = Filter::<S>::new(tex, noise);
    for j in 0..n {
        if j > 0 {
            fl.predict();
        }
        if !obs(j) {
            continue;
        }
        let g = gate(j);
        let (ph, pred) = fl.project(g);
        let sv = ph[0] * g + ph[2];
        let v = S::c(resid(j)) - pred;
        let k: [S; 4] = std::array::from_fn(|a| ph[a] / sv);
        for a in 0..4 {
            fl.s[a] = fl.s[a] + k[a] * v;
            for b in 0..4 {
                fl.p[a][b] = fl.p[a][b] - ph[a] * ph[b] / sv;
            }
        }
        let s_noise = fl.observe_noise();
        each(
            j,
            Step {
                v,
                s: sv,
                k,
                g,
                s_noise,
            },
        );
    }
}

/// What the filter with pores reports at an observed sample: the cost
/// (zero-based, as without pores), each state's innovation and its variance
/// (bone, pore) and the pore state's posterior weight.
pub(crate) struct PoreStep<S> {
    pub cost: S,
    pub v: [S; 2],
    pub s: [S; 2],
    pub post: f64,
}

/// [`filter`] with cortical pores (module documentation): `resid(j)` is
/// `y_j − μ_j` (with its derivatives), `cortex(j)` the cortex's indicator.
#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_pores<S: Num>(
    n: usize,
    obs: impl Fn(usize) -> bool,
    resid: impl Fn(usize) -> S,
    gate: impl Fn(usize) -> S,
    cortex: impl Fn(usize) -> S,
    tex: &Texture,
    noise: &Noise,
    pores: &Pores,
    mut each: impl FnMut(usize, PoreStep<S>),
) {
    let mut fl = Filter::<S>::new(tex, noise);
    let (enter, leave) = (pores.enter(), pores.leave());
    let (depth, spread2) = (pores.depth, pores.spread * pores.spread);
    let one = S::c(1.0);
    // the pore state's probability: prior, then posterior at each sample
    let mut beta = S::c(pores.fraction);
    for j in 0..n {
        if j > 0 {
            fl.predict();
            beta = (one - beta) * enter + beta * (1.0 - leave);
        }
        if !obs(j) {
            continue;
        }
        let (g, c) = (gate(j), cortex(j));
        let (ph, pred) = fl.project(g);
        let s0 = ph[0] * g + ph[2];
        let v0 = resid(j) - pred;
        let (v1, s1) = (v0 + c * depth, s0 + c * c * spread2);
        let s_noise = fl.observe_noise();
        let c0 = v0 * v0 / s0 * 0.5 + (s0 * (1.0 / s_noise)).ln() * 0.5;
        let c1 = v1 * v1 / s1 * 0.5 + (s1 * (1.0 / s_noise)).ln() * 0.5;
        // − ln((1 − α) e^{−c0} + α e^{−c1}), shifted by the smaller cost
        let shift = S::c(c0.val().min(c1.val()));
        let l0 = (one - beta) * (shift - c0).exp();
        let l1 = beta * (shift - c1).exp();
        let mix = l0 + l1;
        let cost = shift - mix.ln();
        beta = l1 / mix;
        // each state's update, merged by the posterior weights
        let w0 = one - beta;
        let (k0, k1): ([S; 4], [S; 4]) = (std::array::from_fn(|a| ph[a] / s0), std::array::from_fn(|a| ph[a] / s1));
        let m0: [S; 4] = std::array::from_fn(|a| fl.s[a] + k0[a] * v0);
        let m1: [S; 4] = std::array::from_fn(|a| fl.s[a] + k1[a] * v1);
        let dm: [S; 4] = std::array::from_fn(|a| m0[a] - m1[a]);
        let spread = w0 * beta;
        let shrink = w0 / s0 + beta / s1;
        for a in 0..4 {
            fl.s[a] = w0 * m0[a] + beta * m1[a];
            for b in 0..4 {
                fl.p[a][b] = fl.p[a][b] - ph[a] * ph[b] * shrink + spread * dm[a] * dm[b];
            }
        }
        each(
            j,
            PoreStep {
                cost,
                v: [v0, v1],
                s: [s0, s1],
                post: beta.val(),
            },
        );
    }
}

/// The standard normal density and distribution at `u`.
#[inline]
fn normal(u: f64) -> (f64, f64) {
    let pdf = (-0.5 * u * u).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let cdf = 0.5 * (1.0 + libm::erf(u * std::f64::consts::FRAC_1_SQRT_2));
    (pdf, cdf)
}

/// One profile: sample positions `x`, values `y`, weights `w` (zero: no
/// data), the node's parameters `p`.
pub(crate) struct Profile<'a> {
    pub x: &'a [f64],
    pub y: &'a [f32],
    pub w: &'a [f64],
    pub p: &'a Params,
    pub rho_c: f64,
    pub tex: &'a Texture,
    pub noise: &'a Noise,
    /// The gate's width `w`.
    pub gate: f64,
    /// Cortical pores, if modelled.
    pub pores: Option<&'a Pores>,
}

/// `d` lifted to derivatives in all five parameters (`m`, `t` first).
#[inline]
fn lift(d: Dual) -> Dual<NPARAM> {
    let mut out = Dual::<NPARAM>::c(d.v);
    out.d[0] = d.d[0];
    out.d[1] = d.d[1];
    out
}

impl Profile<'_> {
    /// The texture's amplitude at `x` and its derivatives with respect to
    /// `m` and `t` (module documentation).
    fn gate(&self, x: f64) -> Dual {
        let (m, t) = (self.p[0], self.p[1]);
        let kappa = self.tex.cortex;
        let w = self.gate;
        let (pp, cp) = normal((x - (m - 0.5 * t)) / w);
        let (pe, ce) = normal((x - (m + 0.5 * t)) / w);
        // dΦ((x − m ± t/2)/w)/dm = −φ/w, d/dt = ±φ/(2w)
        Dual {
            v: kappa * cp + (1.0 - kappa) * ce,
            d: [
                -(kappa * pp + (1.0 - kappa) * pe) / w,
                (kappa * pp - (1.0 - kappa) * pe) / (2.0 * w),
            ],
        }
    }

    /// The cortex's indicator `c(x)` (module documentation) and its
    /// derivatives with respect to `m` and `t`.
    fn cortex(&self, x: f64) -> Dual {
        let (m, t) = (self.p[0], self.p[1]);
        let w = self.gate;
        let (pp, cp) = normal((x - (m - 0.5 * t)) / w);
        let (pe, ce) = normal((x - (m + 0.5 * t)) / w);
        Dual {
            v: cp - ce,
            d: [(pe - pp) / w, (pp + pe) / (2.0 * w)],
        }
    }

    /// The negative log-likelihood (unscaled, zero-based; module documentation).
    pub fn cost(&self) -> f64 {
        if let Some(pores) = self.pores {
            let mut c = 0.0;
            filter_pores::<f64>(
                self.x.len(),
                |j| self.w[j] > 0.0,
                |j| self.y[j] as f64 - eval(self.x[j], self.p, self.rho_c),
                |j| self.gate(self.x[j]).v,
                |j| self.cortex(self.x[j]).v,
                self.tex,
                self.noise,
                pores,
                |_, st| c += st.cost,
            );
            return c;
        }
        let mut c = 0.0;
        filter::<f64>(
            self.x.len(),
            |j| self.w[j] > 0.0,
            |j| self.y[j] as f64 - eval(self.x[j], self.p, self.rho_c),
            |j| self.gate(self.x[j]).v,
            self.tex,
            self.noise,
            |_, st| c += 0.5 * st.v * st.v / st.s + 0.5 * (st.s / st.s_noise).ln(),
        );
        c
    }

    /// The negative log-likelihood, its gradient over `(m, t, σ, ρs, ρb)`
    /// and the generalised Gauss–Newton block (packed 5×5).
    pub fn terms(&self) -> (f64, [f64; NPARAM], [f64; 15]) {
        if let Some(pores) = self.pores {
            return self.terms_pores(pores);
        }
        let n = self.x.len();
        let f = Transition::new(self.tex, self.noise);
        // derivatives of the mean: μ_j and ∂μ_j/∂p at the observed samples
        let mut mu = vec![0.0; n];
        let mut dmu = vec![[0.0; NPARAM]; n];
        for j in 0..n {
            if self.w[j] > 0.0 {
                (mu[j], dmu[j]) = eval_grad(self.x[j], self.p, self.rho_c);
            }
        }
        let mut cost = 0.0;
        // the cost's derivatives with respect to m and t through the gate
        let mut dcg = [0.0; 2];
        let mut grad = [0.0; NPARAM];
        let mut block = [0.0; 15];
        // ∂ŝ/∂p (4 × 5), propagated by F between observed samples
        let mut ds = [[0.0; NPARAM]; 4];
        let mut last = 0usize;
        filter::<Dual>(
            n,
            |j| self.w[j] > 0.0,
            |j| self.y[j] as f64 - mu[j],
            |j| self.gate(self.x[j]),
            self.tex,
            self.noise,
            |j, st| {
                for _ in last..j {
                    for c in 0..NPARAM {
                        let col = f.apply([ds[0][c], ds[1][c], ds[2][c], ds[3][c]]);
                        for (a, row) in ds.iter_mut().enumerate() {
                            row[c] = col[a];
                        }
                    }
                }
                last = j;
                let (v, s) = (st.v.v, st.s.v);
                cost += 0.5 * v * v / s + 0.5 * (s / st.s_noise).ln();
                for (a, d) in dcg.iter_mut().enumerate() {
                    *d += v / s * st.v.d[a] - 0.5 * v * v / (s * s) * st.s.d[a] + 0.5 * st.s.d[a] / s;
                }
                // the innovation's derivatives with respect to the mean
                // parameters, at fixed e; then the filter's update of ∂ŝ/∂p
                let mut dv = [0.0; NPARAM];
                let mut u = [0.0; NPARAM];
                for c in 0..NPARAM {
                    dv[c] = -dmu[j][c] - (st.g.v * ds[0][c] + ds[2][c]);
                    grad[c] += v / s * dv[c];
                    u[c] = dv[c] + if c < 2 { st.v.d[c] } else { 0.0 };
                    for (a, row) in ds.iter_mut().enumerate() {
                        row[c] += st.k[a].v * dv[c];
                    }
                }
                let ds = [st.s.d[0] / s, st.s.d[1] / s];
                for a in 0..NPARAM {
                    for b in a..NPARAM {
                        let logdet = if b < 2 { 0.5 * ds[a] * ds[b] } else { 0.0 };
                        block[sym5(a, b)] += u[a] * u[b] / s + logdet;
                    }
                }
            },
        );
        grad[0] += dcg[0];
        grad[1] += dcg[1];
        (cost, grad, block)
    }

    /// [`Profile::terms`] with cortical pores: everything by dual numbers in
    /// all five parameters, the block the two states' Gauss–Newton weighted
    /// by their posterior (module documentation).
    fn terms_pores(&self, pores: &Pores) -> (f64, [f64; NPARAM], [f64; 15]) {
        let (mut cost, mut grad, mut block) = (0.0, [0.0; NPARAM], [0.0; 15]);
        filter_pores::<Dual<NPARAM>>(
            self.x.len(),
            |j| self.w[j] > 0.0,
            |j| {
                let (mu, dmu) = eval_grad(self.x[j], self.p, self.rho_c);
                Dual {
                    v: self.y[j] as f64 - mu,
                    d: dmu.map(|d| -d),
                }
            },
            |j| lift(self.gate(self.x[j])),
            |j| lift(self.cortex(self.x[j])),
            self.tex,
            self.noise,
            pores,
            |_, st| {
                cost += st.cost.v;
                for (g, d) in grad.iter_mut().zip(st.cost.d) {
                    *g += d;
                }
                for (k, w) in [(0, 1.0 - st.post), (1, st.post)] {
                    let s = st.s[k].v;
                    let (u, ds) = (st.v[k].d, st.s[k].d.map(|d| d / s));
                    for a in 0..NPARAM {
                        for b in a..NPARAM {
                            block[sym5(a, b)] += w * (u[a] * u[b] / s + 0.5 * ds[a] * ds[b]);
                        }
                    }
                }
            },
        );
        (cost, grad, block)
    }
}
