//! The spectral texture profile model (an extension; selected by
//! [`ProfileModel::Spectral`](crate::options::ProfileModel::Spectral)).
//!
//! The step model of Treece et al. (2010) takes the trabecular zone as one
//! density with white noise. At HR-pQCT resolution trabeculae are resolved
//! and the zone oscillates between bone and marrow, which the step model
//! can only explain by moving its edges (dense trabeculae under a thin
//! subchondral plate are taken as cortex). The spectral model keeps the step
//! as the mean and adds the trabecular oscillation as a random process with
//! its own spectrum:
//!
//! ```text
//! ρ(x) = μ(x; m, t, σ, ρs, ρb) + g(x) ε(x),     y = ρ + ν,
//! ```
//!
//! `ε` a second-order autoregression along the profile (the AR(2) spectrum
//! is one resonance: its period about Tb.Th + Tb.Sp projected on the profile,
//! its regularity, its contrast), `g(x) = Φ((x − e)/w)` its gate, switching on
//! at the endosteal edge `e = m + t/2` over the blur's width `w`, and `ν` the
//! scanner noise, a first-order autoregression (the reconstruction
//! correlates neighbouring samples). The profile is Gaussian, and its
//! negative log-likelihood, by a Kalman filter in `O(n)` ([`kalman`]),
//! replaces the least-squares data term of the global methods: `m` and `t`
//! enter through the mean (where the density steps) and through the
//! covariance (where the texture switches on), so dense trabeculae cost
//! little as texture but much as cortex.
//!
//! The cost is scaled by the noise's long-run variance over the samples,
//! `σn² (1 + φ)/(1 − φ) / (N M)`: without texture and with white noise it
//! is the unweighted least-squares data term `1/(2NM) Σ r²`, and with
//! correlated noise its weight on the slowest variations (a constant offset)
//! is still that of least squares, so the penalties' weights (relative to
//! the data) and the solver's stopping tests keep their meaning. The
//! near-surface residual weights (`residual_boost`) do not apply: the
//! covariance weights the samples.
//!
//! The noise and texture are estimated per scan, or per node (pooled over
//! its neighbours), from the residuals of the method's start, and held
//! during the solve ([`estimate`]); nothing is assumed about a person's
//! densities, trabecular thickness or spacing.
//!
//! # References
//!
//! * G. M. Treece, A. H. Gee, P. M. Mayhew, K. E. S. Poole, *High resolution
//!   cortical bone thickness measurement from clinical CT data*, Medical Image
//!   Analysis 14(3):276–290, 2010.
//! * R. E. Kalman, *A new approach to linear filtering and prediction
//!   problems*, Journal of Basic Engineering 82(1):35–45, 1960.
//! * G. U. Yule, *On a method of investigating periodicities in disturbed
//!   series*, Philosophical Transactions of the Royal Society A 226:267–298,
//!   1927; G. Walker, *On periodicity in series of related terms*,
//!   Proceedings of the Royal Society A 131:518–532, 1931.
//! * R. Dahlhaus, *Fitting time series models to nonstationary processes*,
//!   Annals of Statistics 25(1):1–37, 1997.

pub(crate) mod dual;
mod estimate;
pub(crate) mod kalman;
#[cfg(test)]
mod tests;

pub(crate) use estimate::estimate;

/// The scanner noise along a profile: a first-order autoregression of
/// stationary variance `var` and lag-one correlation `phi`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noise {
    pub var: f64,
    pub phi: f64,
}

/// The trabecular texture: `ε_j = a1 ε_{j−1} + a2 ε_{j−2} + η_j`,
/// `η ~ N(0, s2)`; `s2 = 0` is no texture. In the cortex it has the
/// relative amplitude `cortex` (`κ`, in `[0, 1]`: cortical pores).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Texture {
    pub a1: f64,
    pub a2: f64,
    pub s2: f64,
    pub cortex: f64,
}

impl Texture {
    /// No texture.
    pub const OFF: Texture = Texture {
        a1: 0.0,
        a2: 0.0,
        s2: 0.0,
        cortex: 0.0,
    };

    pub fn is_on(&self) -> bool {
        self.s2 > 0.0
    }

    /// The stationary variance and lag-one covariance `(γ0, γ1)`.
    pub fn stationary(&self) -> (f64, f64) {
        if !self.is_on() {
            return (0.0, 0.0);
        }
        let (a1, a2) = (self.a1, self.a2);
        let g0 = self.s2 * (1.0 - a2) / ((1.0 + a2) * ((1.0 - a2) * (1.0 - a2) - a1 * a1));
        (g0, a1 * g0 / (1.0 - a2))
    }

    /// The resonance's period (physical units, for samples `step` apart):
    /// `2π / ω0` for complex poles `r e^{±iω0}`; infinite for real poles.
    pub fn period(&self, step: f64) -> f64 {
        let disc = self.a1 * self.a1 + 4.0 * self.a2;
        if !self.is_on() || disc >= 0.0 {
            return f64::INFINITY;
        }
        let r = (-self.a2).sqrt();
        let omega = (self.a1 / (2.0 * r)).clamp(-1.0, 1.0).acos();
        2.0 * std::f64::consts::PI / omega * step
    }

    /// The poles' largest modulus (towards 1: a regular oscillation).
    pub fn regularity(&self) -> f64 {
        if !self.is_on() {
            return 0.0;
        }
        let disc = self.a1 * self.a1 + 4.0 * self.a2;
        if disc < 0.0 {
            (-self.a2).sqrt()
        } else {
            let s = disc.sqrt();
            ((self.a1 + s) / 2.0).abs().max(((self.a1 - s) / 2.0).abs())
        }
    }
}

/// A scan's spectral model: its noise, its texture (one per scan, or one
/// per node), and the width of the texture's gate.
#[derive(Clone, Debug)]
pub struct SpectralModel {
    pub noise: Noise,
    pub textures: Vec<Texture>,
    pub gate: f64,
}

impl SpectralModel {
    /// The texture at node `i`.
    #[inline]
    pub fn texture(&self, i: usize) -> &Texture {
        if self.textures.len() == 1 {
            &self.textures[0]
        } else {
            &self.textures[i]
        }
    }

    /// A summary for the result (`step` the sample spacing).
    pub fn info(&self, step: f64) -> crate::result::SpectralInfo {
        let on: Vec<&Texture> = self.textures.iter().filter(|t| t.is_on()).collect();
        let median = |v: Vec<f64>| {
            if v.is_empty() {
                f64::NAN
            } else {
                crate::util::median(&v)
            }
        };
        crate::result::SpectralInfo {
            per_node: self.textures.len() > 1,
            noise_sd: self.noise.var.sqrt(),
            noise_correlation: self.noise.phi,
            texture_fraction: on.len() as f64 / self.textures.len().max(1) as f64,
            texture_period: median(on.iter().map(|t| t.period(step)).filter(|p| p.is_finite()).collect()),
            texture_regularity: median(on.iter().map(|t| t.regularity()).collect()),
            texture_sd: median(on.iter().map(|t| t.stationary().0.sqrt()).collect()),
            texture_cortex: median(on.iter().map(|t| t.cortex).collect()),
        }
    }

    fn describe(&self, step: f64) -> String {
        let i = self.info(step);
        format!(
            "noise sd {:.3}, correlation {:.3}; texture on {:.0}% of {} ({}), period {:.3}, regularity {:.3}, sd {:.3}, \
             cortex {:.3}",
            i.noise_sd,
            i.noise_correlation,
            100.0 * i.texture_fraction,
            self.textures.len(),
            if i.per_node { "per node" } else { "per scan" },
            i.texture_period,
            i.texture_regularity,
            i.texture_sd,
            i.texture_cortex
        )
    }
}
