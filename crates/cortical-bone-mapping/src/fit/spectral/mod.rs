//! The spectral texture profile model (an extension; selected by
//! [`ProfileModel::Spectral`](crate::options::ProfileModel::Spectral)).
//!
//! The step model of Treece et al. (2010) takes the trabecular zone as one
//! density with white noise. At HR-pQCT resolution trabeculae are resolved
//! and the zone oscillates between bone and marrow, which the step model
//! can only explain by moving its edges (dense trabeculae under a thin
//! subchondral plate are taken as cortex). The spectral model keeps the step
//! as the mean and adds the trabecular zone's variation about it as a random
//! process with its own spectrum:
//!
//! ```text
//! ρ(x) = μ(x; m, t, σ, ρs, ρb) + g(x) ε(x),     y = ρ + ν,
//! ```
//!
//! `ε` a second-order autoregression along the profile ([`Ar2`]): with
//! complex poles one resonance (the marrow–trabecular oscillation, its period
//! about Tb.Th + Tb.Sp projected on the profile), with real poles a density
//! that wanders above and below `ρb` over its correlation length (the dense
//! trabecular bone under a subchondral plate, denser than deeper down), or
//! both a fast and a slow component. `g(x)` is its gate, switching on at the
//! endosteal edge `e = m + t/2` over the blur's width `w`, and `ν` the
//! scanner noise, also an AR(2) (the reconstruction's kernel correlates
//! neighbouring samples; AR(1) and white noise are special cases). The
//! profile is Gaussian, and its negative log-likelihood, by a Kalman filter
//! in `O(n)` (`kalman`), replaces the least-squares data term of the global
//! methods: `m` and `t` enter through the mean (where the density steps) and
//! through the covariance (where the texture switches on), so dense
//! trabeculae cost little as texture but much as cortex.
//!
//! The cost is scaled by the noise's long-run variance over the samples,
//! `S∞ / (N M)` (`S∞ = Σ_h γ_h`): without texture and with white noise it is
//! the unweighted least-squares data term `1/(2NM) Σ r²`, and with
//! correlated noise its weight on the slowest variations (a constant offset)
//! is still that of least squares, so the penalties' weights (relative to
//! the data) and the solver's stopping tests keep their meaning. The
//! near-surface residual weights (`residual_boost`) do not apply: the
//! covariance weights the samples.
//!
//! The noise and texture are estimated per scan, or per node (pooled over
//! its neighbours), from the residuals of the method's start, and held
//! during the solve (`estimate`); nothing is assumed about a person's
//! densities, trabecular thickness or spacing.
//!
//! **Cortical pores** (optional, [`Pores`]). A porous cortex is solid bone
//! with sparse dark holes: one-sided, deep and a few samples long, which a
//! Gaussian texture in the cortex (amplitude `κ`) takes for a surprise, so
//! the fit ends the cortex at the first large pore. With pores on, each
//! cortical sample is bone or pore, a hidden Markov chain whose pore state
//! lowers the sample by a depth up to the contrast `ρc − ρs`; the cost is
//! the mixture's likelihood (`kalman`). The pore fraction and length are
//! estimated per scan with the noise and texture.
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

pub(crate) use estimate::{estimate, estimate_pores, Fits};

/// A second-order autoregression along the profile,
/// `z_j = a1 z_{j−1} + a2 z_{j−2} + η_j`, `η ~ N(0, s2)`: two complex poles
/// are a resonance (an oscillation), two real poles a fast and a slow
/// decay, `a2 = 0` an AR(1) and `a1 = a2 = 0` white noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ar2 {
    pub a1: f64,
    pub a2: f64,
    pub s2: f64,
}

impl Ar2 {
    /// The AR(2) of coefficients `a1`, `a2` and stationary variance `var`.
    pub fn with_variance(a1: f64, a2: f64, var: f64) -> Ar2 {
        Ar2 {
            a1,
            a2,
            s2: var * (1.0 + a2) * ((1.0 - a2) * (1.0 - a2) - a1 * a1) / (1.0 - a2),
        }
    }

    /// Its poles inside the unit circle.
    pub fn is_stationary(&self) -> bool {
        self.a2 > -1.0 && self.a2 + self.a1 < 1.0 && self.a2 - self.a1 < 1.0
    }

    /// The stationary variance and lag-one covariance `(γ0, γ1)`.
    pub fn stationary(&self) -> (f64, f64) {
        if self.s2 <= 0.0 {
            return (0.0, 0.0);
        }
        let (a1, a2) = (self.a1, self.a2);
        let g0 = self.s2 * (1.0 - a2) / ((1.0 + a2) * ((1.0 - a2) * (1.0 - a2) - a1 * a1));
        (g0, a1 * g0 / (1.0 - a2))
    }

    /// The autocovariance at lags `0..n`.
    pub fn acov(&self, n: usize) -> Vec<f64> {
        let (g0, g1) = self.stationary();
        let mut g = vec![g0, g1];
        for k in 2..n {
            g.push(self.a1 * g[k - 1] + self.a2 * g[k - 2]);
        }
        g.truncate(n);
        g
    }

    /// The long-run variance `Σ_h γ_h = s2 / (1 − a1 − a2)²`.
    pub fn long_run(&self) -> f64 {
        if self.s2 > 0.0 {
            self.s2 / (1.0 - self.a1 - self.a2).powi(2)
        } else {
            0.0
        }
    }

    /// The correlation length (physical units, for samples `step` apart):
    /// half the long-run variance over the variance, in lengths (`ℓ` for an
    /// exponential correlation `e^{−|x|/ℓ}` sampled finely; near zero for a
    /// regular oscillation, whose lobes cancel).
    pub fn correlation_length(&self, step: f64) -> f64 {
        let (g0, _) = self.stationary();
        if g0 > 0.0 {
            0.5 * self.long_run() / g0 * step
        } else {
            0.0
        }
    }

    /// The resonance's period (physical units, for samples `step` apart):
    /// `2π / ω0` for complex poles `r e^{±iω0}`; infinite for real poles.
    pub fn period(&self, step: f64) -> f64 {
        let disc = self.a1 * self.a1 + 4.0 * self.a2;
        if self.s2 <= 0.0 || disc >= 0.0 {
            return f64::INFINITY;
        }
        let r = (-self.a2).sqrt();
        let omega = (self.a1 / (2.0 * r)).clamp(-1.0, 1.0).acos();
        2.0 * std::f64::consts::PI / omega * step
    }

    /// The poles' largest modulus (towards 1: a regular oscillation, or a
    /// slow decay).
    pub fn regularity(&self) -> f64 {
        if self.s2 <= 0.0 {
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

/// The scanner noise along a profile: an AR(2), which can follow a
/// reconstruction kernel (correlation high at one sample, then falling
/// faster than an exponential); AR(1) and white noise are special cases.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noise {
    pub ar: Ar2,
}

impl Noise {
    /// White noise of variance `var`.
    pub fn white(var: f64) -> Noise {
        Noise {
            ar: Ar2 {
                a1: 0.0,
                a2: 0.0,
                s2: var,
            },
        }
    }

    /// An AR(1) of variance `var` and lag-one correlation `phi`.
    pub fn ar1(var: f64, phi: f64) -> Noise {
        Noise {
            ar: Ar2::with_variance(phi, 0.0, var),
        }
    }

    /// The stationary variance.
    pub fn var(&self) -> f64 {
        self.ar.stationary().0
    }

    /// The lag-one correlation.
    pub fn correlation(&self) -> f64 {
        let (g0, g1) = self.ar.stationary();
        if g0 > 0.0 {
            g1 / g0
        } else {
            0.0
        }
    }

    /// The long-run variance `Σ_h γ_h`.
    pub fn long_run(&self) -> f64 {
        self.ar.long_run()
    }
}

/// The trabecular texture, an AR(2) (`s2 = 0` is no texture): a resonance
/// (the marrow–trabecular oscillation) or real poles (a density that
/// wanders slowly above and below the mean, as dense subchondral bone
/// does), or both a fast and a slow component. In the cortex it has the
/// relative amplitude `cortex` (`κ`, in `[0, 1]`: cortical pores).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Texture {
    pub ar: Ar2,
    pub cortex: f64,
}

impl Texture {
    /// No texture.
    pub const OFF: Texture = Texture {
        ar: Ar2 {
            a1: 0.0,
            a2: 0.0,
            s2: 0.0,
        },
        cortex: 0.0,
    };

    pub fn is_on(&self) -> bool {
        self.ar.s2 > 0.0
    }
}

/// Cortical pores (module documentation of `kalman`): each cortical
/// sample is bone or pore, a two-state Markov chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pores {
    /// The fraction `π` of the cortex's samples in pores.
    pub fraction: f64,
    /// A pore's mean length along the profile `L`, in samples (at least 1).
    pub length: f64,
    /// A pore's mean depth `δ` and its spread `τ`: uniform over the contrast
    /// `C = ρc − ρs` (partial volume), `δ = C/2`, `τ = C/√12`.
    pub depth: f64,
    pub spread: f64,
}

impl Pores {
    /// Pores of fraction `fraction` and mean length `length` (samples), at
    /// the contrast `contrast`.
    pub fn new(fraction: f64, length: f64, contrast: f64) -> Pores {
        Pores {
            fraction,
            length: length.max(1.0),
            depth: 0.5 * contrast,
            spread: contrast / 12f64.sqrt(),
        }
    }

    /// The chain's probability of entering a pore at the next sample,
    /// `π / ((1 − π) L)`, which keeps the fraction `π`.
    pub fn enter(&self) -> f64 {
        (self.fraction / ((1.0 - self.fraction) * self.length)).min(1.0)
    }

    /// The chain's probability of leaving a pore at the next sample, `1/L`.
    pub fn leave(&self) -> f64 {
        1.0 / self.length
    }
}

/// A scan's spectral model: its noise, its texture (one per scan, or one
/// per node), the width of the texture's gate, and its cortical pores
/// (`None`: not modelled, or none found).
#[derive(Clone, Debug)]
pub struct SpectralModel {
    pub noise: Noise,
    pub textures: Vec<Texture>,
    pub gate: f64,
    pub pores: Option<Pores>,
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
            noise_sd: self.noise.var().sqrt(),
            noise_correlation: self.noise.correlation(),
            noise_length: self.noise.ar.correlation_length(step),
            texture_fraction: on.len() as f64 / self.textures.len().max(1) as f64,
            texture_period: median(on.iter().map(|t| t.ar.period(step)).filter(|p| p.is_finite()).collect()),
            texture_regularity: median(on.iter().map(|t| t.ar.regularity()).collect()),
            texture_length: median(on.iter().map(|t| t.ar.correlation_length(step)).collect()),
            texture_sd: median(on.iter().map(|t| t.ar.stationary().0.sqrt()).collect()),
            texture_cortex: median(on.iter().map(|t| t.cortex).collect()),
            pore_fraction: self.pores.map_or(0.0, |p| p.fraction),
            pore_length: self.pores.map_or(0.0, |p| p.length * step),
            pore_depth: self.pores.map_or(0.0, |p| p.depth),
        }
    }

    fn describe(&self, step: f64) -> String {
        let i = self.info(step);
        format!(
            "noise sd {:.3}, correlation {:.3}, length {:.4}; texture on {:.0}% of {} ({}), period {:.3}, \
             regularity {:.3}, length {:.4}, sd {:.3}, cortex {:.3}; pores {:.3} of the cortex, length {:.4}, \
             depth {:.3}",
            i.noise_sd,
            i.noise_correlation,
            i.noise_length,
            100.0 * i.texture_fraction,
            self.textures.len(),
            if i.per_node { "per node" } else { "per scan" },
            i.texture_period,
            i.texture_regularity,
            i.texture_length,
            i.texture_sd,
            i.texture_cortex,
            i.pore_fraction,
            i.pore_length,
            i.pore_depth
        )
    }
}
