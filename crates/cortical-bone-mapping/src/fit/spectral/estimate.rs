//! The scan's noise and trabecular texture, from the residuals of the
//! method's start (module documentation of [`super`]).
//!
//! Per node, the residuals `r_j = y_j − μ(x_j; p)` of its start (the step
//! model's fit) are split into a soft-tissue segment (`x < m − t/2 − 3σ`), a
//! cortical segment (`m − t/2 + 2σ < x < m + t/2 − 2σ`, clear of both
//! blurred edges) and a trabecular segment (`x > m + t/2 + 3σ`); each
//! segment's mean is removed (the start's densities are only approximate),
//! and the lag-0, 1, 2 products of consecutive used samples are summed.
//!
//! Removing a segment's mean lowers its autocovariance by the variance of
//! that mean, about `S / L` for a segment of `L` samples, `S` the process's
//! long-run variance (`σn² (1 + φ)/(1 − φ)` for the noise, `s²/(1 − a₁ − a₂)²`
//! for the texture); it is added back, from the current estimate, over a few
//! rounds.
//!
//! The noise is the soft tissue's: `σn² = γ₀`, `φ = γ₁/γ₀` (clamped to
//! `[0, 0.95]`). The texture's autocovariance is the trabecular one less the
//! noise's (`σn² φ^k`), and its AR(2) coefficients and innovation variance
//! follow by Yule–Walker:
//!
//! ```text
//! [γ₀ γ₁; γ₁ γ₀] (a₁, a₂) = (γ₁, γ₂),     s² = γ₀ − a₁ γ₁ − a₂ γ₂.
//! ```
//!
//! The cortex's texture amplitude relative to the trabeculae's is
//! `κ = √((γ₀,cortex − σn²) / γ₀,texture)`, clamped to `[0, 1]` (0 without
//! cortical samples above the noise).
//!
//! Per scan, the sums are pooled over all nodes; per node, over its
//! neighbours within `3σ_pool` with Gaussian weights. A texture whose
//! autocovariance is not that of a stationary AR(2) resonance (complex
//! poles) with positive innovation variance (no texture above the noise, a
//! smooth drift rather than an oscillation, too few samples) is off. So is
//! one that no trabecular bone could produce: a variance above
//! `(ρc − ρs)²/4` (the Bhatia–Davis bound for a mixture of marrow, about
//! `ρs`, and bone, at most `ρc`; `ρs` the starts' median), or fewer than two
//! periods in a mean trabecular segment (then an oscillation cannot be told
//! from a drift: pooled over a few neighbours, the misfit of a dense plateau
//! passes for a texture of a several-mm period and thousands of HU).

use rayon::prelude::*;

use super::{Noise, SpectralModel, Texture};
use crate::fit::profiles::Profiles;
use crate::model::{eval, Params, M, RHO_S, SIGMA, T};
use crate::operators::Neighbours;

/// Fewest lag-0 products for an estimate.
const MIN_SAMPLES: f64 = 20.0;
/// Largest noise correlation between neighbouring samples.
const MAX_PHI: f64 = 0.95;
/// Rounds of the mean-removal correction.
const ROUNDS: usize = 4;
/// Fewest periods of a texture in a mean trabecular segment: with fewer, an
/// oscillation cannot be told from a drift.
const MIN_PERIODS: f64 = 2.0;

/// Sums of lag-0, 1, 2 products of segments' samples, their counts, and
/// `Σ count_k / L` over the segments (for the mean-removal correction).
#[derive(Clone, Copy, Debug, Default)]
struct Moments {
    sum: [f64; 3],
    count: [f64; 3],
    inv_len: [f64; 3],
}

impl Moments {
    fn add(&mut self, o: &Moments, w: f64) {
        for k in 0..3 {
            self.sum[k] += w * o.sum[k];
            self.count[k] += w * o.count[k];
            self.inv_len[k] += w * o.inv_len[k];
        }
    }

    /// The autocovariance at lags 0, 1, 2, its mean-removal bias corrected
    /// for a process of long-run variance `long_run` (`None` with too few
    /// samples).
    fn acov(&self, long_run: f64) -> Option<[f64; 3]> {
        (self.count[0] >= MIN_SAMPLES && self.count[2] > 0.0)
            .then(|| std::array::from_fn(|k| (self.sum[k] + long_run * self.inv_len[k]) / self.count[k]))
    }

    /// The used samples `keep` of `r` as one segment, its mean removed.
    fn segment(r: &[f64], used: &[bool], keep: impl Fn(usize) -> bool) -> Moments {
        let idx: Vec<usize> = (0..r.len()).filter(|&j| used[j] && keep(j)).collect();
        let mut out = Moments::default();
        if idx.len() < 3 {
            return out;
        }
        let len = idx.len() as f64;
        let mean = idx.iter().map(|&j| r[j]).sum::<f64>() / len;
        for (a, &j) in idx.iter().enumerate() {
            let rj = r[j] - mean;
            for lag in 0..3 {
                if a >= lag && idx[a - lag] == j - lag {
                    out.sum[lag] += rj * (r[j - lag] - mean);
                    out.count[lag] += 1.0;
                }
            }
        }
        for k in 0..3 {
            out.inv_len[k] = out.count[k] / len;
        }
        out
    }
}

/// One node's soft-tissue, cortical and trabecular moments at its start.
fn node_moments(profiles: &Profiles, x: &[f64], w: &[f64], p: &Params, rho_c: f64, i: usize) -> [Moments; 3] {
    let y = profiles.row(i);
    let wr = profiles.row_weights(i, w);
    let used: Vec<bool> = wr.iter().map(|&v| v > 0.0).collect();
    let r: Vec<f64> = (0..x.len())
        .map(|j| {
            if used[j] {
                y[j] as f64 - eval(x[j], p, rho_c)
            } else {
                0.0
            }
        })
        .collect();
    let s = p[SIGMA].abs();
    let (peri, endo) = (p[M] - 0.5 * p[T], p[M] + 0.5 * p[T]);
    [
        Moments::segment(&r, &used, |j| x[j] < peri - 3.0 * s),
        Moments::segment(&r, &used, |j| x[j] > peri + 2.0 * s && x[j] < endo - 2.0 * s),
        Moments::segment(&r, &used, |j| x[j] > endo + 3.0 * s),
    ]
}

impl Noise {
    /// The long-run variance `Σ_h γ_h`.
    pub(crate) fn long_run(&self) -> f64 {
        self.var * (1.0 + self.phi) / (1.0 - self.phi)
    }
}

impl Texture {
    /// The long-run variance `s² / (1 − a₁ − a₂)²` (0 when off).
    fn long_run(&self) -> f64 {
        if self.is_on() {
            self.s2 / (1.0 - self.a1 - self.a2).powi(2)
        } else {
            0.0
        }
    }
}

/// The noise of soft-tissue moments `m`.
fn noise(m: &Moments) -> Option<Noise> {
    let mut est: Option<Noise> = None;
    for _ in 0..ROUNDS {
        let g = m.acov(est.map_or(0.0, |n| n.long_run()))?;
        if !(g[0] > 0.0) {
            return None;
        }
        est = Some(Noise {
            var: g[0],
            phi: (g[1] / g[0]).clamp(0.0, MAX_PHI),
        });
    }
    est
}

/// The AR(2) of autocovariances `g` (`None` if not a stationary resonance
/// with positive innovation variance).
///
/// A texture is an oscillation, so its poles are complex (`a₁² + 4a₂ < 0`).
/// Real poles are a smooth drift, not a texture: where the trabeculae are
/// not resolved (clinical CT) the trabecular residuals are a slowly varying
/// misfit of the plateau, and a near-unit-root drift of a few hundred HU
/// gated into the cortex would explain the cortex away.
fn yule_walker(g: [f64; 3]) -> Option<Texture> {
    let det = g[0] * g[0] - g[1] * g[1];
    if !(g[0] > 0.0 && det > 0.0) {
        return None;
    }
    let a1 = (g[1] * g[0] - g[1] * g[2]) / det;
    let a2 = (g[0] * g[2] - g[1] * g[1]) / det;
    let s2 = g[0] - a1 * g[1] - a2 * g[2];
    let stationary = a2 > -1.0 && a2 + a1 < 1.0 && a2 - a1 < 1.0;
    let resonant = a1 * a1 + 4.0 * a2 < 0.0;
    (stationary && resonant && s2 > 0.0).then_some(Texture {
        a1,
        a2,
        s2,
        cortex: 0.0,
    })
}

/// The texture of trabecular moments `trab` over the noise `noise`, with
/// its amplitude in the cortex from cortical moments `cortex`; off if its
/// variance exceeds `max_var` or its segments hold fewer than
/// [`MIN_PERIODS`] of its periods.
fn texture(trab: &Moments, cortex: &Moments, noise: &Noise, max_var: f64) -> Texture {
    let mut est = Texture::OFF;
    for _ in 0..ROUNDS {
        let Some(g) = trab.acov(noise.long_run() + est.long_run()) else {
            return Texture::OFF;
        };
        let g: [f64; 3] = std::array::from_fn(|k| g[k] - noise.var * noise.phi.powi(k as i32));
        match yule_walker(g) {
            Some(t) => est = t,
            None => return Texture::OFF,
        }
    }
    let (g0, _) = est.stationary();
    // the segments' mean length (each segment adds 1 to inv_len[0])
    let length = trab.count[0] / trab.inv_len[0];
    if g0 > max_var || est.period(1.0) * MIN_PERIODS > length {
        return Texture::OFF;
    }
    let mut kappa = 0.0;
    for _ in 0..ROUNDS {
        let long_run = noise.long_run() + kappa * kappa * est.long_run();
        kappa = match cortex.acov(long_run) {
            Some(c) => ((c[0] - noise.var).max(0.0) / g0).sqrt().min(1.0),
            None => 0.0,
        };
    }
    Texture { cortex: kappa, ..est }
}

/// The spectral model of a scan from its profiles and the method's start
/// `starts` (module documentation): per scan, or per node pooled over
/// `pool` (the nodes' neighbours and the Gaussian's σ). `gate` is the
/// texture gate's width.
pub(crate) fn estimate(
    profiles: &Profiles,
    x: &[f64],
    w: &[f64],
    starts: &[Params],
    rho_c: f64,
    pool: Option<(&Neighbours, f64)>,
    gate: f64,
) -> SpectralModel {
    let n = starts.len();
    let moments: Vec<[Moments; 3]> = (0..n)
        .into_par_iter()
        .map(|i| node_moments(profiles, x, w, &starts[i], rho_c, i))
        .collect();
    let [mut soft, mut cort, mut trab] = [Moments::default(); 3];
    for [s, c, t] in &moments {
        soft.add(s, 1.0);
        cort.add(c, 1.0);
        trab.add(t, 1.0);
    }
    let noise = noise(&soft).unwrap_or_else(|| {
        // no soft tissue sampled: the trabecular residuals as white noise
        let var = trab.acov(0.0).map_or(1.0, |g| g[0].max(f64::MIN_POSITIVE));
        log::warn!("spectral model: too little soft tissue to measure the noise; white noise of variance {var:.3e}");
        Noise { var, phi: 0.0 }
    });
    // Bhatia–Davis: a mixture of marrow (about ρs) and bone (at most ρc)
    // varies by at most a quarter of the squared range
    let mut contrast: Vec<f64> = starts.iter().map(|p| rho_c - p[RHO_S]).collect();
    let mid = contrast.len() / 2;
    let max_var = if contrast.is_empty() {
        f64::INFINITY
    } else {
        0.25 * contrast.select_nth_unstable_by(mid, f64::total_cmp).1.powi(2)
    };
    let textures = match pool {
        None => vec![texture(&trab, &cort, &noise, max_var)],
        Some((near, sigma)) => {
            let inv = 1.0 / (2.0 * sigma * sigma);
            (0..n)
                .into_par_iter()
                .map_init(
                    || (Vec::new(), near.scratch()),
                    |(cand, s), i| {
                        near.within(i, 3.0 * sigma, cand, s);
                        let (mut c, mut t) = (Moments::default(), Moments::default());
                        for &(k, d2) in cand.iter() {
                            let wk = (-d2 * inv).exp();
                            c.add(&moments[k as usize][1], wk);
                            t.add(&moments[k as usize][2], wk);
                        }
                        texture(&t, &c, &noise, max_var)
                    },
                )
                .collect()
        }
    };
    let model = SpectralModel { noise, textures, gate };
    log::debug!("spectral model: {}", model.describe(x.get(1).map_or(1.0, |b| b - x[0])));
    model
}
