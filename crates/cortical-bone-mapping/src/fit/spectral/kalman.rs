//! One profile's negative log-likelihood under the spectral model, by a
//! Kalman filter, with its gradient and a generalised Gauss–Newton block.
//!
//! State `s_j = (ε_j, ε_{j−1}, ν_j)`: the trabecular texture (AR(2)) and the
//! scanner noise (AR(1)); transition and process noise
//!
//! ```text
//! F = [[a1, a2, 0], [1, 0, 0], [0, 0, φ]],   Q = diag(s², 0, σn² (1 − φ²)),
//! ```
//!
//! started from their stationary distribution. Observation
//! `y_j − μ_j = h_jᵀ s_j`, `h_j = (g_j, 0, 1)`, with the texture's amplitude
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

use std::ops::{Add, Div, Mul, Sub};

use super::dual::Dual;
use super::{Noise, Texture};
use crate::model::{eval, eval_grad, Params, NPARAM};
use crate::util::sym5;

/// The scalars the filter runs on: plain values, or values with their
/// derivatives with respect to `m` and `t`.
pub(crate) trait Num:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Mul<f64, Output = Self>
{
    fn c(v: f64) -> Self;
}

impl Num for f64 {
    #[inline]
    fn c(v: f64) -> Self {
        v
    }
}

impl Num for Dual {
    #[inline]
    fn c(v: f64) -> Self {
        Dual::c(v)
    }
}

/// What the filter reports at an observed sample.
pub(crate) struct Step<S> {
    pub v: S,
    pub s: S,
    pub k: [S; 3],
    pub g: S,
    /// `S°_j`.
    pub s_noise: f64,
}

/// The transition `F` of the texture and noise.
#[inline]
fn transition(tex: &Texture, noise: &Noise) -> [[f64; 3]; 3] {
    [[tex.a1, tex.a2, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, noise.phi]]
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
    let f = transition(tex, noise);
    let q = [tex.s2, 0.0, noise.var * (1.0 - noise.phi * noise.phi)];
    let (g0, g1) = tex.stationary();
    let z = S::c(0.0);
    let mut s = [z; 3];
    let mut p = [
        [S::c(g0), S::c(g1), z],
        [S::c(g1), S::c(g0), z],
        [z, z, S::c(noise.var)],
    ];
    // the noise alone: its prior variance (observed exactly at a sample)
    let mut pn = noise.var;
    for j in 0..n {
        if j > 0 {
            // predict: s ← F s, P ← F P Fᵀ + Q
            let sp = [s[0] * f[0][0] + s[1] * f[0][1], s[0], s[2] * f[2][2]];
            s = sp;
            let mut fp = [[z; 3]; 3];
            for (a, row) in fp.iter_mut().enumerate() {
                for (b, x) in row.iter_mut().enumerate() {
                    *x = p[0][b] * f[a][0] + p[1][b] * f[a][1] + p[2][b] * f[a][2];
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    p[a][b] = fp[a][0] * f[b][0] + fp[a][1] * f[b][1] + fp[a][2] * f[b][2];
                }
                p[a][a] = p[a][a] + S::c(q[a]);
            }
            pn = noise.phi * noise.phi * pn + q[2];
        }
        if !obs(j) {
            continue;
        }
        let g = gate(j);
        // P h with h = (g, 0, 1)
        let ph = [p[0][0] * g + p[0][2], p[1][0] * g + p[1][2], p[2][0] * g + p[2][2]];
        let sv = ph[0] * g + ph[2];
        let v = S::c(resid(j)) - (s[0] * g + s[2]);
        let k = [ph[0] / sv, ph[1] / sv, ph[2] / sv];
        for a in 0..3 {
            s[a] = s[a] + k[a] * v;
            for b in 0..3 {
                p[a][b] = p[a][b] - ph[a] * ph[b] / sv;
            }
        }
        each(
            j,
            Step {
                v,
                s: sv,
                k,
                g,
                s_noise: pn,
            },
        );
        pn = 0.0;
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

    /// The negative log-likelihood (unscaled, zero-based; module documentation).
    pub fn cost(&self) -> f64 {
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
        let n = self.x.len();
        let f = transition(self.tex, self.noise);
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
        // ∂ŝ/∂p (3 × 5), propagated by F between observed samples
        let mut ds = [[0.0; NPARAM]; 3];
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
                    let mut nd = [[0.0; NPARAM]; 3];
                    for c in 0..NPARAM {
                        nd[0][c] = f[0][0] * ds[0][c] + f[0][1] * ds[1][c];
                        nd[1][c] = ds[0][c];
                        nd[2][c] = f[2][2] * ds[2][c];
                    }
                    ds = nd;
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
}
