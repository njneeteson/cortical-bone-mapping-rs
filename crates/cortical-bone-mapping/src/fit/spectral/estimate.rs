//! The scan's noise and trabecular texture, from the residuals of the
//! method's start (module documentation of [`super`]).
//!
//! Per node, the residuals `r_j = y_j − μ(x_j; p)` of its start (the step
//! model's fit) are split into a soft-tissue segment (`x < m − t/2 − 3σ`), a
//! cortical segment (`m − t/2 + 2σ < x < m + t/2 − 2σ`, clear of both
//! blurred edges) and a trabecular segment (`x > m + t/2 + 3σ`); each
//! segment's mean is removed (the start's densities are only approximate),
//! and the products of its used samples are summed at lags `0..K`.
//!
//! **The window of lags.** Lags 0–2 (whenever there are lag-2 products: at
//! clinical resolution a segment is a few samples), and beyond them the lags
//! with at least half as many products as lag 0 (about half the segments'
//! length; at most [`MAX_LAG`], a bound on the work): a kernel-shaped noise
//! or a broadband texture is told from an AR(1) by its shape over many lags,
//! not by the first two.
//!
//! **The mean.** Removing a segment's mean lowers its autocovariance by the
//! variance of that mean, about `S / L` for a segment of `L` samples, `S` the
//! process's long-run variance ([`super::Ar2::long_run`]); it is added back,
//! from the current estimate, over a few rounds.
//!
//! **The AR(2)s** ([`super::Ar2`]) are fitted to the autocovariances by
//! least-squares Yule–Walker over the window, `γ_k = a₁ γ_{k−1} + a₂ γ_{|k−2|}`
//! (`k = 1..K`, weighted by the products at each lag), with the innovation
//! variance that gives the measured variance `γ₀`; real and complex poles
//! alike, so long as they are stationary. The noise is the soft tissue's.
//! The texture's autocovariance is the trabecular one less the noise's.
//!
//! The cortex's texture amplitude relative to the trabeculae's, `κ`, is
//! fitted to the cortex's variogram `V_k = ½ E[(r_j − r_{j−k})²]` over the
//! first [`CORTEX_LAGS`] lags, `V_k = κ² V_k,texture + V_k,noise` (least
//! squares, clamped to `[0, 1]`; 0 without cortical samples). A variogram
//! does not depend on the segment's mean, and the cortex's segments are too
//! short (a few samples) for the mean's correction.
//!
//! Per scan, the sums are pooled over all nodes; per node, over its
//! neighbours within `3σ_pool` with Gaussian weights. A texture is off when
//! its autocovariance is not that of a stationary AR(2) with positive
//! innovation variance (no texture above the noise, too few samples), and
//! when it is not identifiable or not trabecular bone:
//!
//! * **Identifiable:** at most a quarter of its variance may be lost to the
//!   segment's mean (`S / L ≤ γ₀ / 4`, `1/L` averaged over the segments).
//!   Beyond that the texture can't be told from the trabecular density `ρb`
//!   itself: a near-unit-root drift (the clinical CT's slowly varying misfit
//!   of the plateau, where trabeculae aren't resolved), gated into the
//!   cortex, would explain the cortex away. A resonance (whose lobes cancel)
//!   or a density that wanders over a millimetre or two of a longer segment
//!   (dense subchondral bone) passes.
//! * **Trabecular:** a variance at most `(ρc − ρs)²/4` (the Bhatia–Davis bound
//!   for a mixture of marrow, about `ρs`, and bone, at most `ρc`; `ρs` the
//!   starts' median). Pooled over a few neighbours, the misfit of a dense
//!   plateau otherwise passes for a texture of thousands of HU.
//!
//! **Cortical pores** (when asked for; [`super::Pores`]), per scan, from the
//! cortical segments' residuals (not mean-removed: `ρc` is the cortex's
//! median, near its bone): a two-component mixture, bone `N(0, v)` and pore
//! `N(−δ, v + τ²)` (`δ`, `τ` from the starts' median contrast `ρc − ρs`),
//! fitted by EM for the pore fraction `π` and the bone's variance `v`. A
//! pore's mean length is the mean length of the runs of samples more likely
//! pore than bone (the maximum-likelihood mean of a geometric length;
//! averaging the posteriors instead counts every slight dip as a pore one
//! sample long, and real pores several samples long become improbable).
//! Pores are off below a fraction of [`MIN_PORES`]; the fraction is at most
//! a half (beyond that the "pores" are the cortex). The cortex's texture
//! `κ` is fitted to all its samples, as without pores: fitted to the bone
//! alone it fell, and the porous inner cortex then cost more as cortex.

use rayon::prelude::*;

use super::{Ar2, Noise, SpectralModel, Texture};
use crate::fit::profiles::Profiles;
use crate::model::{eval, Params, M, RHO_S, SIGMA, T};
use crate::operators::Neighbours;

/// Fewest lag-0 products for an estimate.
const MIN_SAMPLES: f64 = 20.0;
/// Largest lag of the window (in samples; a bound on the work).
pub(crate) const MAX_LAG: usize = 32;
const LAGS: usize = MAX_LAG + 1;
/// Fewest lags in a window (lags 0, 1, 2: an AR(2)).
const MIN_LAGS: usize = 3;
/// Largest share of a texture's variance lost to the segment's mean.
const MAX_MEAN_SHARE: f64 = 0.25;
/// Largest lag-one correlation of the AR(1) noise used when the AR(2) can't
/// be fitted.
const MAX_PHI: f64 = 0.95;
/// Lags of the cortex's variogram.
const CORTEX_LAGS: usize = 4;
/// Rounds of the mean-removal correction.
const ROUNDS: usize = 6;
/// Smallest pore fraction modelled.
pub(crate) const MIN_PORES: f64 = 0.005;
/// Largest pore fraction.
const MAX_PORES: f64 = 0.5;
/// EM iterations for the pores (at most) and the change in the fraction
/// that stops them.
const EM_ITERATIONS: usize = 200;
const EM_TOLERANCE: f64 = 1e-6;

/// Sums of lag-`k` products of segments' samples, their counts, and
/// `Σ count_k / L` over the segments (for the mean-removal correction).
#[derive(Clone, Copy, Debug)]
struct Moments {
    sum: [f64; LAGS],
    count: [f64; LAGS],
    inv_len: [f64; LAGS],
}

impl Default for Moments {
    fn default() -> Self {
        Moments {
            sum: [0.0; LAGS],
            count: [0.0; LAGS],
            inv_len: [0.0; LAGS],
        }
    }
}

/// [`Moments`] kept per node for pooling (single precision: the per-node
/// store is the estimate's memory).
#[derive(Clone, Copy, Debug)]
struct Stored {
    sum: [f32; LAGS],
    count: [f32; LAGS],
    inv_len: [f32; LAGS],
}

impl From<&Moments> for Stored {
    fn from(m: &Moments) -> Self {
        Stored {
            sum: m.sum.map(|v| v as f32),
            count: m.count.map(|v| v as f32),
            inv_len: m.inv_len.map(|v| v as f32),
        }
    }
}

impl Moments {
    fn add(&mut self, o: &Moments, w: f64) {
        for k in 0..LAGS {
            self.sum[k] += w * o.sum[k];
            self.count[k] += w * o.count[k];
            self.inv_len[k] += w * o.inv_len[k];
        }
    }

    fn add_stored(&mut self, o: &Stored, w: f64) {
        for k in 0..LAGS {
            self.sum[k] += w * o.sum[k] as f64;
            self.count[k] += w * o.count[k] as f64;
            self.inv_len[k] += w * o.inv_len[k] as f64;
        }
    }

    /// The window: lags 0–2, and further lags with at least half lag 0's
    /// products (module documentation; `None` with too few samples or lags).
    fn window(&self) -> Option<usize> {
        if self.count[0] < MIN_SAMPLES {
            return None;
        }
        // lags 0–2 whenever there are any lag-2 products (short segments, at
        // clinical resolution a few samples each), further lags while half
        // lag 0's products remain
        let k = (0..LAGS).take_while(|&k| self.count[k] >= 0.5 * self.count[0]).count();
        let k = if self.count[MIN_LAGS - 1] > 0.0 {
            k.max(MIN_LAGS)
        } else {
            k
        };
        (k >= MIN_LAGS).then_some(k)
    }

    /// The autocovariance over the window, its mean-removal bias corrected
    /// for a process of long-run variance `long_run`.
    fn acov(&self, long_run: f64) -> Option<Vec<f64>> {
        let k = self.window()?;
        Some(
            (0..k)
                .map(|k| (self.sum[k] + long_run * self.inv_len[k]) / self.count[k])
                .collect(),
        )
    }

    /// The variance (lag 0 only, as [`Moments::acov`]; `None` with too few
    /// samples).
    fn var(&self, long_run: f64) -> Option<f64> {
        (self.count[0] >= MIN_SAMPLES).then(|| (self.sum[0] + long_run * self.inv_len[0]) / self.count[0])
    }

    /// The share of a process's variance `var` lost to the segments' means,
    /// `S / L` over `var` (`1/L` averaged over the samples).
    fn mean_share(&self, long_run: f64, var: f64) -> f64 {
        long_run * self.inv_len[0] / self.count[0] / var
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
        // the segment's samples by position, the gaps unused
        let (first, last) = (idx[0], idx[idx.len() - 1]);
        let mut d = vec![None; last - first + 1];
        for &j in &idx {
            d[j - first] = Some(r[j] - mean);
        }
        for (a, da) in d.iter().enumerate() {
            let Some(va) = da else { continue };
            for lag in 0..LAGS.min(a + 1) {
                if let Some(vb) = d[a - lag] {
                    out.sum[lag] += va * vb;
                    out.count[lag] += 1.0;
                }
            }
        }
        for k in 0..LAGS {
            out.inv_len[k] = out.count[k] / len;
        }
        out
    }
}

/// Sums of squared differences of segments' samples at lags
/// `1..=CORTEX_LAGS`, and their counts.
#[derive(Clone, Copy, Debug, Default)]
struct Variogram {
    sum: [f64; CORTEX_LAGS],
    count: [f64; CORTEX_LAGS],
}

impl Variogram {
    fn add(&mut self, o: &Variogram, w: f64) {
        for k in 0..CORTEX_LAGS {
            self.sum[k] += w * o.sum[k];
            self.count[k] += w * o.count[k];
        }
    }

    /// The used samples `keep` of `r` as one segment.
    fn segment(r: &[f64], used: &[bool], keep: impl Fn(usize) -> bool) -> Variogram {
        let mut out = Variogram::default();
        for j in 0..r.len() {
            if !(used[j] && keep(j)) {
                continue;
            }
            for lag in 1..=CORTEX_LAGS.min(j) {
                let i = j - lag;
                if used[i] && keep(i) {
                    out.sum[lag - 1] += (r[j] - r[i]).powi(2);
                    out.count[lag - 1] += 1.0;
                }
            }
        }
        out
    }

    /// `κ` of a texture of autocovariance `gt` over a noise of
    /// autocovariance `gn` (lags `0..=CORTEX_LAGS`; module documentation).
    fn amplitude(&self, gt: &[f64], gn: &[f64]) -> f64 {
        let (mut num, mut den) = (0.0, 0.0);
        for k in 0..CORTEX_LAGS {
            if self.count[k] < MIN_SAMPLES {
                continue;
            }
            let vc = 0.5 * self.sum[k] / self.count[k];
            let (vt, vn) = (gt[0] - gt[k + 1], gn[0] - gn[k + 1]);
            num += self.count[k] * (vc - vn) * vt;
            den += self.count[k] * vt * vt;
        }
        if den > 0.0 {
            (num / den).max(0.0).sqrt().min(1.0)
        } else {
            0.0
        }
    }
}

/// One node's residuals at its start, which samples have data, and its
/// segments' bounds: soft tissue below the first, cortex between the second
/// and third, trabecular bone above the fourth.
fn node_residuals(
    profiles: &Profiles,
    x: &[f64],
    w: &[f64],
    p: &Params,
    rho_c: f64,
    i: usize,
) -> (Vec<f64>, Vec<bool>, [f64; 4]) {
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
    (
        r,
        used,
        [peri - 3.0 * s, peri + 2.0 * s, endo - 2.0 * s, endo + 3.0 * s],
    )
}

/// One node's soft-tissue, cortical and trabecular moments at its start.
fn node_moments(
    profiles: &Profiles,
    x: &[f64],
    w: &[f64],
    p: &Params,
    rho_c: f64,
    i: usize,
) -> (Moments, Variogram, Moments) {
    let (r, used, b) = node_residuals(profiles, x, w, p, rho_c, i);
    (
        Moments::segment(&r, &used, |j| x[j] < b[0]),
        Variogram::segment(&r, &used, |j| x[j] > b[1] && x[j] < b[2]),
        Moments::segment(&r, &used, |j| x[j] > b[3]),
    )
}

/// One node's cortical segment's residuals, as runs of consecutive samples
/// with data.
fn cortex_runs(profiles: &Profiles, x: &[f64], w: &[f64], p: &Params, rho_c: f64, i: usize) -> Vec<Vec<f64>> {
    let (r, used, b) = node_residuals(profiles, x, w, p, rho_c, i);
    let mut runs = vec![Vec::new()];
    for j in 0..x.len() {
        if used[j] && x[j] > b[1] && x[j] < b[2] {
            runs.last_mut().unwrap().push(r[j]);
        } else if !runs.last().unwrap().is_empty() {
            runs.push(Vec::new());
        }
    }
    runs.retain(|r| !r.is_empty());
    runs
}

/// The pore mixture's components (module documentation): the posterior
/// probability of a pore at residual `r`.
#[derive(Clone, Copy, Debug)]
struct PoreMixture {
    fraction: f64,
    bone_var: f64,
    depth: f64,
    spread2: f64,
}

impl PoreMixture {
    fn posterior(&self, r: f64) -> f64 {
        let dens = |mean: f64, var: f64| (-0.5 * (r - mean).powi(2) / var).exp() / var.sqrt();
        let pore = self.fraction * dens(-self.depth, self.bone_var + self.spread2);
        let bone = (1.0 - self.fraction) * dens(0.0, self.bone_var);
        if pore + bone > 0.0 {
            pore / (pore + bone)
        } else {
            // far below both: a pore
            if r < -0.5 * self.depth {
                1.0
            } else {
                0.0
            }
        }
    }
}

/// The scan's cortical pores from its cortical runs, at the contrast
/// `contrast` (module documentation); `None` if too few samples or pores.
fn pores(runs: &[Vec<f64>], contrast: f64) -> Option<(super::Pores, PoreMixture)> {
    let all: Vec<f64> = runs.iter().flatten().copied().collect();
    if (all.len() as f64) < MIN_SAMPLES || !(contrast > 0.0) {
        return None;
    }
    // start: the bone's variance from the median absolute deviation
    let mut dev: Vec<f64> = all.iter().map(|r| r.abs()).collect();
    let mad = crate::util::median(&dev);
    dev.clear();
    let probe = super::Pores::new(0.05, 1.0, contrast);
    let mut mix = PoreMixture {
        fraction: 0.05,
        bone_var: (1.4826 * mad).powi(2).max(f64::MIN_POSITIVE),
        depth: probe.depth,
        spread2: probe.spread * probe.spread,
    };
    for _ in 0..EM_ITERATIONS {
        let (mut sg, mut sb, mut sb2) = (0.0, 0.0, 0.0);
        for &r in &all {
            let g = mix.posterior(r);
            sg += g;
            sb += 1.0 - g;
            sb2 += (1.0 - g) * r * r;
        }
        let fraction = (sg / all.len() as f64).min(MAX_PORES);
        let done = (fraction - mix.fraction).abs() < EM_TOLERANCE;
        mix.fraction = fraction;
        if sb > 0.0 {
            mix.bone_var = (sb2 / sb).max(f64::MIN_POSITIVE);
        }
        if done {
            break;
        }
    }
    if mix.fraction < MIN_PORES {
        log::debug!(
            "spectral model: pores {:.4} of the cortex, below {MIN_PORES}: off",
            mix.fraction
        );
        return None;
    }
    // the mean length: the samples more likely pore than bone, over their
    // runs (the maximum-likelihood mean of a geometric run length)
    let (mut inside, mut count) = (0usize, 0usize);
    for run in runs {
        let mut was = false;
        for &r in run {
            let pore = mix.posterior(r) > 0.5;
            inside += pore as usize;
            count += (pore && !was) as usize;
            was = pore;
        }
    }
    let length = if count > 0 { inside as f64 / count as f64 } else { 1.0 };
    Some((super::Pores::new(mix.fraction, length, contrast), mix))
}

/// The stationary AR(2) fitted to autocovariances `g` (lags `0..K`) by
/// least-squares Yule–Walker, weighted by the products at each lag
/// `count` (module documentation); `None` unless stationary with a positive
/// innovation variance.
fn fit_ar2(g: &[f64], count: &[f64]) -> Option<Ar2> {
    if !(g[0] > 0.0) {
        return None;
    }
    // normal equations of Σ_k w_k (γ_k − a₁ γ_{k−1} − a₂ γ_{|k−2|})²
    let (mut a, mut b, mut c, mut r1, mut r2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for k in 1..g.len() {
        let (u, v, w) = (g[k - 1], g[(k as isize - 2).unsigned_abs()], count[k]);
        a += w * u * u;
        b += w * u * v;
        c += w * v * v;
        r1 += w * u * g[k];
        r2 += w * v * g[k];
    }
    let det = a * c - b * b;
    if !(det > 1e-12 * a * c) {
        return None;
    }
    let a1 = (c * r1 - b * r2) / det;
    let a2 = (a * r2 - b * r1) / det;
    let ar = Ar2::with_variance(a1, a2, g[0]);
    (ar.is_stationary() && ar.s2 > 0.0).then_some(ar)
}

/// The noise of soft-tissue moments `m`.
fn noise(m: &Moments) -> Option<Noise> {
    let mut est: Option<Noise> = None;
    for _ in 0..ROUNDS {
        let g = m.acov(est.map_or(0.0, |n| n.long_run()))?;
        if !(g[0] > 0.0) {
            return None;
        }
        let ar = fit_ar2(&g, &m.count).unwrap_or_else(|| {
            let phi = (g[1] / g[0]).clamp(0.0, MAX_PHI);
            log::debug!("spectral model: no stationary AR(2) noise; AR(1) of correlation {phi:.3}");
            Noise::ar1(g[0], phi).ar
        });
        est = Some(Noise { ar });
    }
    est
}

/// The texture of trabecular moments `trab` over the noise `noise`, with
/// its amplitude in the cortex from the cortical variogram `cortex`; off if
/// not identifiable or its variance exceeds `max_var` (module
/// documentation).
fn texture(trab: &Moments, cortex: &Variogram, noise: &Noise, max_var: f64) -> Texture {
    let mut est = Texture::OFF;
    for _ in 0..ROUNDS {
        let Some(g) = trab.acov(noise.long_run() + est.ar.long_run()) else {
            return Texture::OFF;
        };
        let gn = noise.ar.acov(g.len());
        let g: Vec<f64> = g.iter().zip(&gn).map(|(a, b)| a - b).collect();
        match fit_ar2(&g, &trab.count) {
            Some(ar) => est = Texture { ar, cortex: 0.0 },
            None => return Texture::OFF,
        }
    }
    let (g0, _) = est.ar.stationary();
    if g0 > max_var || trab.mean_share(est.ar.long_run(), g0) > MAX_MEAN_SHARE {
        return Texture::OFF;
    }
    let kappa = cortex.amplitude(&est.ar.acov(CORTEX_LAGS + 1), &noise.ar.acov(CORTEX_LAGS + 1));
    Texture { cortex: kappa, ..est }
}

/// What the estimate reads: the profiles, their sample positions `x` and
/// weights `w`, the method's start per node and the cortical density.
pub(crate) struct Fits<'a> {
    pub profiles: &'a Profiles,
    pub x: &'a [f64],
    pub w: &'a [f64],
    pub starts: &'a [Params],
    pub rho_c: f64,
}

/// The starts' median contrast `ρc − ρs` (NaN without nodes).
fn median_contrast(starts: &[Params], rho_c: f64) -> f64 {
    let mut contrast: Vec<f64> = starts.iter().map(|p| rho_c - p[RHO_S]).collect();
    let mid = contrast.len() / 2;
    if contrast.is_empty() {
        f64::NAN
    } else {
        *contrast.select_nth_unstable_by(mid, f64::total_cmp).1
    }
}

/// The scan's cortical pores at the contrast `contrast` (module
/// documentation).
fn scan_pores(fits: &Fits, contrast: f64) -> Option<(super::Pores, PoreMixture)> {
    let runs: Vec<Vec<f64>> = (0..fits.starts.len())
        .into_par_iter()
        .flat_map_iter(|i| cortex_runs(fits.profiles, fits.x, fits.w, &fits.starts[i], fits.rho_c, i))
        .collect();
    pores(&runs, contrast)
}

/// The scan's cortical pores alone, from the residuals of `fits` (a fit
/// with pores, to re-estimate them as its cortex changes).
pub(crate) fn estimate_pores(fits: &Fits) -> Option<super::Pores> {
    scan_pores(fits, median_contrast(fits.starts, fits.rho_c)).map(|(p, _)| p)
}

/// The spectral model of a scan from its profiles and the method's start
/// (module documentation): per scan, or per node pooled over `pool` (the
/// nodes' neighbours and the Gaussian's σ). `gate` is the texture gate's
/// width; `noise`, if given, is held instead of estimated; `with_pores`
/// estimates cortical pores.
pub(crate) fn estimate(
    fits: &Fits,
    pool: Option<(&Neighbours, f64)>,
    gate: f64,
    noise: Option<Noise>,
    with_pores: bool,
) -> SpectralModel {
    let Fits {
        profiles,
        x,
        w,
        starts,
        rho_c,
    } = *fits;
    let n = starts.len();
    // the median contrast ρc − ρs: the pores' depth, the texture's bound
    let contrast = median_contrast(starts, rho_c);
    let pores = if with_pores { scan_pores(fits, contrast) } else { None };
    // per scan, the sums; per node also its cortical and trabecular moments,
    // in chunks so that no node's full moments are kept
    const CHUNK: usize = 1024;
    let per_node = pool.is_some();
    type Sums = (Moments, Variogram, Moments);
    type Kept = (Variogram, Stored);
    let add = |a: &mut Sums, b: &Sums| {
        a.0.add(&b.0, 1.0);
        a.1.add(&b.1, 1.0);
        a.2.add(&b.2, 1.0);
    };
    let chunks: Vec<(Sums, Vec<Kept>)> = starts
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(c, chunk)| {
            let mut sums = Sums::default();
            let mut kept = Vec::new();
            for (k, p) in chunk.iter().enumerate() {
                let m = node_moments(profiles, x, w, p, rho_c, c * CHUNK + k);
                add(&mut sums, &m);
                if per_node {
                    kept.push((m.1, Stored::from(&m.2)));
                }
            }
            (sums, kept)
        })
        .collect();
    let mut total = Sums::default();
    let mut kept: Vec<Kept> = Vec::with_capacity(if per_node { n } else { 0 });
    for (sums, k) in chunks {
        add(&mut total, &sums);
        kept.extend(k);
    }
    let (soft, cort, trab) = total;
    let noise = noise.or_else(|| self::noise(&soft)).unwrap_or_else(|| {
        // no soft tissue sampled: the trabecular residuals as white noise
        let var = trab.var(0.0).map_or(1.0, |g| g.max(f64::MIN_POSITIVE));
        log::warn!("spectral model: too little soft tissue to measure the noise; white noise of variance {var:.3e}");
        Noise::white(var)
    });
    // Bhatia–Davis: a mixture of marrow (about ρs) and bone (at most ρc)
    // varies by at most a quarter of the squared range
    let max_var = if contrast.is_nan() {
        f64::INFINITY
    } else {
        0.25 * contrast.powi(2)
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
                        let (mut c, mut t) = (Variogram::default(), Moments::default());
                        for &(k, d2) in cand.iter() {
                            let wk = (-d2 * inv).exp();
                            let (ck, tk) = &kept[k as usize];
                            c.add(ck, wk);
                            t.add_stored(tk, wk);
                        }
                        texture(&t, &c, &noise, max_var)
                    },
                )
                .collect()
        }
    };
    let model = SpectralModel {
        noise,
        textures,
        gate,
        pores: pores.map(|(p, _)| p),
    };
    log::debug!("spectral model: {}", model.describe(x.get(1).map_or(1.0, |b| b - x[0])));
    model
}
