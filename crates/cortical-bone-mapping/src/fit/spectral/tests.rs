use super::kalman::Profile;
use super::{estimate, Ar2, Fits, Noise, Pores, Texture};
use crate::fit::profiles::Profiles;
use crate::model::{eval, Params, NPARAM};
use crate::util::{sym5, Rng};

const RHO_C: f64 = 1000.0;
const P: Params = [0.6, 0.8, 0.15, 30.0, 250.0];

fn positions(n: usize, step: f64) -> Vec<f64> {
    (0..n).map(|j| -2.0 + j as f64 * step).collect()
}

/// The texture's amplitude at `x` (cortex `κ`, trabeculae 1).
fn gate(x: f64, p: &Params, kappa: f64, w: f64) -> f64 {
    let cdf = |u: f64| 0.5 * (1.0 + libm::erf(u * std::f64::consts::FRAC_1_SQRT_2));
    kappa * cdf((x - p[0] + 0.5 * p[1]) / w) + (1.0 - kappa) * cdf((x - p[0] - 0.5 * p[1]) / w)
}

/// The dense Gaussian negative log-likelihood of the observed samples, less
/// `½ Σ ln S°_j` (the noise alone's innovation variances), as the filter's.
fn dense_cost(x: &[f64], y: &[f32], w: &[f64], p: &Params, tex: &Texture, noise: &Noise, gate: f64) -> f64 {
    let obs: Vec<usize> = (0..x.len()).filter(|&j| w[j] > 0.0).collect();
    let n = obs.len();
    let g: Vec<f64> = obs.iter().map(|&j| self::gate(x[j], p, tex.cortex, gate)).collect();
    let (ge, gn) = (tex.ar.acov(x.len() + 1), noise.ar.acov(x.len() + 1));
    let mut sig = vec![0.0; n * n];
    let mut sig_noise = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..n {
            let lag = obs[a].abs_diff(obs[b]);
            sig_noise[a * n + b] = gn[lag];
            sig[a * n + b] = g[a] * g[b] * ge[lag] + gn[lag];
        }
    }
    let l = cholesky(&sig, n);
    let r: Vec<f64> = obs.iter().map(|&j| y[j] as f64 - eval(x[j], p, RHO_C)).collect();
    let mut z = vec![0.0; n];
    for i in 0..n {
        let mut s = r[i];
        for k in 0..i {
            s -= l[i * n + k] * z[k];
        }
        z[i] = s / l[i * n + i];
    }
    let quad: f64 = z.iter().map(|v| v * v).sum::<f64>() / 2.0;
    let logdet: f64 = (0..n).map(|i| l[i * n + i].ln()).sum::<f64>();
    // the noise alone's innovation variances: its covariance's determinant
    let ln = cholesky(&sig_noise, n);
    let base: f64 = (0..n).map(|i| ln[i * n + i].ln()).sum::<f64>();
    quad + logdet - base
}

/// The lower Cholesky factor of the `n × n` matrix `a`.
fn cholesky(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = if i == j { s.sqrt() } else { s / l[j * n + j] };
        }
    }
    l
}

fn sample(x: &[f64], tex: &Texture, noise: &Noise, rng: &mut Rng) -> Vec<f32> {
    sample_with(x, &P, tex, noise, None, rng)
}

/// The cortex's indicator `Φ((x − p)/w) − Φ((x − e)/w)`.
fn cortex(x: f64, p: &Params, w: f64) -> f64 {
    gate(x, p, 1.0, w) - gate(x, p, 0.0, w)
}

/// A profile of node parameters `p`, with cortical pores if given: a
/// Markov chain of bone and pore, each pore sample lowered by a depth
/// uniform over the contrast, times the cortex's indicator.
fn sample_with(x: &[f64], p: &Params, tex: &Texture, noise: &Noise, pores: Option<&Pores>, rng: &mut Rng) -> Vec<f32> {
    // both processes from their stationary distributions (after a burn-in)
    const BURN: usize = 300;
    let mut pore = pores.is_some_and(|q| rng.uniform() < q.fraction);
    let (mut e, mut nu) = ([0.0f64; 2], [0.0f64; 2]);
    let mut y = Vec::with_capacity(x.len());
    for j in 0..BURN + x.len() {
        let eps = tex.ar.a1 * e[0] + tex.ar.a2 * e[1] + rng.normal() * tex.ar.s2.sqrt();
        let nj = noise.ar.a1 * nu[0] + noise.ar.a2 * nu[1] + rng.normal() * noise.ar.s2.sqrt();
        e = [eps, e[0]];
        nu = [nj, nu[0]];
        let mut dip = 0.0;
        if let Some(q) = pores {
            pore = if pore {
                rng.uniform() >= q.leave()
            } else {
                rng.uniform() < q.enter()
            };
            if pore {
                dip = 2.0 * q.depth * rng.uniform();
            }
        }
        if j >= BURN {
            let xj = x[j - BURN];
            let g = gate(xj, p, tex.cortex, 0.15);
            y.push((eval(xj, p, RHO_C) + g * eps + nj - cortex(xj, p, 0.15) * dip) as f32);
        }
    }
    y
}

const TEX: Texture = Texture {
    ar: Ar2 {
        a1: 1.3,
        a2: -0.6,
        s2: 900.0,
    },
    cortex: 0.3,
};

/// An AR(1) noise of variance 400 and correlation 0.6.
fn ar1_noise() -> Noise {
    Noise::ar1(400.0, 0.6)
}

/// A kernel-shaped noise: a double real pole at 0.6 (a Matérn-like
/// correlation, flat at the origin, then falling faster than an
/// exponential).
fn kernel_noise() -> Noise {
    Noise {
        ar: Ar2::with_variance(1.2, -0.36, 400.0),
    }
}

#[test]
fn the_filter_is_the_dense_gaussian_likelihood() {
    let x = positions(60, 0.06);
    let mut rng = Rng::new(1);
    let y = sample(&x, &TEX, &ar1_noise(), &mut rng);
    let mut w = vec![1.0; x.len()];
    for j in [3, 4, 17, 40, 41, 42] {
        w[j] = 0.0; // gaps: predicted over, not observed
    }
    let p: Params = [0.55, 0.9, 0.12, 25.0, 240.0];
    for (tex, noise) in [
        (TEX, ar1_noise()),
        (Texture::OFF, ar1_noise()),
        (TEX, Noise::white(400.0)),
        (TEX, kernel_noise()),
        (Texture::OFF, kernel_noise()),
    ] {
        let pr = Profile {
            x: &x,
            y: &y,
            w: &w,
            p: &p,
            rho_c: RHO_C,
            tex: &tex,
            noise: &noise,
            gate: 0.15,
            pores: None,
        };
        let (kalman, dense) = (pr.cost(), dense_cost(&x, &y, &w, &p, &tex, &noise, 0.15));
        assert!(
            (kalman - dense).abs() < 1e-8 * dense.abs().max(1.0),
            "{kalman} vs {dense}"
        );
        assert!((pr.terms().0 - kalman).abs() < 1e-10 * kalman.abs().max(1.0));
    }
}

#[test]
fn without_texture_and_with_white_noise_it_is_least_squares() {
    let x = positions(50, 0.06);
    let mut rng = Rng::new(2);
    let y = sample(&x, &TEX, &ar1_noise(), &mut rng);
    let w = vec![1.0; x.len()];
    let noise = Noise::white(250.0);
    let pr = Profile {
        x: &x,
        y: &y,
        w: &w,
        p: &P,
        rho_c: RHO_C,
        tex: &Texture::OFF,
        noise: &noise,
        gate: 0.15,
        pores: None,
    };
    let ls: f64 = (0..x.len())
        .map(|j| 0.5 * (y[j] as f64 - eval(x[j], &P, RHO_C)).powi(2) / noise.var())
        .sum();
    assert!((pr.cost() - ls).abs() < 1e-10 * ls);
}

#[test]
fn gradient_matches_finite_differences() {
    let x = positions(70, 0.06);
    let mut rng = Rng::new(3);
    let y = sample(&x, &TEX, &ar1_noise(), &mut rng);
    let mut w = vec![1.0; x.len()];
    w[10] = 0.0;
    w[11] = 0.0;
    let p0: Params = [0.5, 0.95, 0.13, 20.0, 230.0];
    let noise = kernel_noise();
    let make = |p: &Params| {
        Profile {
            x: &x,
            y: &y,
            w: &w,
            p,
            rho_c: RHO_C,
            tex: &TEX,
            noise: &noise,
            gate: 0.15,
            pores: None,
        }
        .cost()
    };
    let (_, g, b) = Profile {
        x: &x,
        y: &y,
        w: &w,
        p: &p0,
        rho_c: RHO_C,
        tex: &TEX,
        noise: &noise,
        gate: 0.15,
        pores: None,
    }
    .terms();
    for c in 0..NPARAM {
        let h = 1e-6 * p0[c].abs().max(1.0);
        let (mut pp, mut pm) = (p0, p0);
        pp[c] += h;
        pm[c] -= h;
        let fd = (make(&pp) - make(&pm)) / (2.0 * h);
        assert!(
            (fd - g[c]).abs() <= 1e-5 * (fd.abs().max(g[c].abs()) + 1e-3),
            "param {c}: fd {fd}, analytic {}",
            g[c]
        );
        // the curvature block is positive on its diagonal
        assert!(b[sym5(c, c)] >= 0.0);
    }
}

/// `n` synthetic profiles of texture `tex` and noise `noise`.
fn synthetic(tex: &Texture, noise: &Noise, seed: u64) -> (Vec<f64>, Profiles) {
    let x = positions(170, 0.06);
    let n = 4000;
    let mut rng = Rng::new(seed);
    let mut values = Vec::with_capacity(n * x.len());
    for _ in 0..n {
        values.extend(sample(&x, tex, noise, &mut rng));
    }
    let profiles = Profiles {
        n,
        m: x.len(),
        values,
        used: None,
    };
    (x, profiles)
}

/// The spectral model estimated from synthetic profiles.
fn estimated(tex: &Texture, noise: &Noise, seed: u64) -> super::SpectralModel {
    let (x, profiles) = synthetic(tex, noise, seed);
    let w = vec![1.0; x.len()];
    let starts = vec![P; profiles.n];
    let fits = Fits {
        profiles: &profiles,
        x: &x,
        w: &w,
        starts: &starts,
        rho_c: RHO_C,
    };
    estimate(&fits, None, 0.15, None, false)
}

fn assert_noise(est: &Noise, truth: &Noise) {
    assert!(
        (est.var() / truth.var() - 1.0).abs() < 0.05,
        "noise variance {} vs {}",
        est.var(),
        truth.var()
    );
    assert!(
        (est.correlation() - truth.correlation()).abs() < 0.03,
        "noise correlation {} vs {}",
        est.correlation(),
        truth.correlation()
    );
    let (a, b) = (est.ar.acov(6), truth.ar.acov(6));
    for k in 0..6 {
        assert!((a[k] - b[k]).abs() < 0.05 * b[0], "noise lag {k}: {} vs {}", a[k], b[k]);
    }
}

fn assert_texture(est: &Texture, truth: &Texture, step: f64) {
    assert!(est.is_on(), "texture off, expected {truth:?}");
    let (period, expected) = (est.ar.period(step), truth.ar.period(step));
    assert!((period / expected - 1.0).abs() < 0.1, "period {period} vs {expected}");
    assert!((est.ar.regularity() - truth.ar.regularity()).abs() < 0.05);
    let (g0, t0) = (est.ar.stationary().0, truth.ar.stationary().0);
    assert!((g0 / t0 - 1.0).abs() < 0.15, "texture variance {g0} vs {t0}");
    assert!(
        (est.cortex - truth.cortex).abs() < 0.1,
        "cortical amplitude {}",
        est.cortex
    );
}

#[test]
fn estimation_recovers_the_noise_and_the_texture() {
    let model = estimated(&TEX, &ar1_noise(), 4);
    assert_noise(&model.noise, &ar1_noise());
    assert_texture(&model.textures[0], &TEX, 0.06);
    // no texture above the noise: off
    let t = estimated(&Texture::OFF, &ar1_noise(), 6).textures[0];
    assert!(
        !t.is_on() || t.ar.stationary().0 < 0.05 * ar1_noise().var(),
        "texture {t:?} from noise alone"
    );
}

#[test]
fn a_kernel_shaped_noise_is_followed() {
    // an AR(1) would take part of this noise's slow power as texture
    let model = estimated(&TEX, &kernel_noise(), 8);
    assert_noise(&model.noise, &kernel_noise());
    assert_texture(&model.textures[0], &TEX, 0.06);
    let t = estimated(&Texture::OFF, &kernel_noise(), 9).textures[0];
    assert!(
        !t.is_on() || t.ar.stationary().0 < 0.05 * kernel_noise().var(),
        "texture {t:?} from noise alone"
    );
}

#[test]
fn a_slowly_wandering_density_is_a_texture() {
    // real poles 0.85 and 0.3: a density wandering about ρb over a few
    // tenths of a millimetre (dense subchondral bone), told from the mean
    let slow = Texture {
        ar: Ar2 {
            a1: 1.15,
            a2: -0.255,
            s2: 900.0,
        },
        cortex: 0.3,
    };
    let t = estimated(&slow, &ar1_noise(), 10).textures[0];
    assert!(t.is_on(), "texture off");
    let (g0, s0) = (t.ar.stationary().0, slow.ar.stationary().0);
    assert!((g0 / s0 - 1.0).abs() < 0.15, "texture variance {g0} vs {s0}");
    let (l, ls) = (t.ar.correlation_length(0.06), slow.ar.correlation_length(0.06));
    assert!((l / ls - 1.0).abs() < 0.15, "correlation length {l} vs {ls}");
}

#[test]
fn a_drift_that_cannot_be_told_from_the_mean_is_off() {
    // real poles 0.96 and 0.54: about half its variance lost to the
    // trabecular segment's mean (about 110 samples)
    let drift = Texture {
        ar: Ar2 {
            a1: 1.5,
            a2: -0.52,
            s2: 400.0,
        },
        cortex: 1.0,
    };
    let t = estimated(&drift, &ar1_noise(), 11).textures[0];
    assert!(!t.is_on(), "texture {t:?} from a drift");
}

#[test]
fn a_texture_louder_than_any_trabecular_bone_is_off() {
    // louder than any mixture of marrow and bone: (ρc − ρs)²/4 = 235 225
    let loud = Texture {
        ar: Ar2 { s2: 60_000.0, ..TEX.ar },
        ..TEX
    };
    assert!(loud.ar.stationary().0 > 0.25 * (RHO_C - P[3]).powi(2));
    let t = estimated(&loud, &ar1_noise(), 5).textures[0];
    assert!(!t.is_on(), "texture {t:?} louder than bone");
    // the bound leaves a trabecular texture on
    assert!(estimated(&TEX, &ar1_noise(), 7).textures[0].is_on());
}

/// The profile of texture [`TEX`] (gate width 0.15).
fn profile<'a>(
    x: &'a [f64],
    y: &'a [f32],
    w: &'a [f64],
    p: &'a Params,
    noise: &'a Noise,
    pores: Option<&'a Pores>,
) -> Profile<'a> {
    Profile {
        x,
        y,
        w,
        p,
        rho_c: RHO_C,
        tex: &TEX,
        noise,
        gate: 0.15,
        pores,
    }
}

/// A thick cortex (1.6 mm), so the cortical segments hold whole pores.
const THICK: Params = [0.9, 1.6, 0.1, 30.0, 250.0];

fn pores() -> Pores {
    Pores::new(0.15, 4.0, RHO_C - THICK[3])
}

#[test]
fn pores_of_no_fraction_are_the_gaussian_model() {
    let x = positions(70, 0.06);
    let mut rng = Rng::new(21);
    let y = sample_with(&x, &THICK, &TEX, &kernel_noise(), Some(&pores()), &mut rng);
    let w = vec![1.0; x.len()];
    let none = Pores::new(0.0, 4.0, RHO_C - THICK[3]);
    let noise = kernel_noise();
    let (a, b) = (
        profile(&x, &y, &w, &THICK, &noise, None),
        profile(&x, &y, &w, &THICK, &noise, Some(&none)),
    );
    assert!((a.cost() - b.cost()).abs() < 1e-9 * a.cost().abs());
    let ((ca, ga, ba), (cb, gb, bb)) = (a.terms(), b.terms());
    assert!((ca - cb).abs() < 1e-9 * ca.abs());
    for c in 0..NPARAM {
        assert!(
            (ga[c] - gb[c]).abs() < 1e-7 * (ga[c].abs() + 1e-3),
            "gradient {c}: {} vs {}",
            ga[c],
            gb[c]
        );
    }
    for k in 0..15 {
        assert!(
            (ba[k] - bb[k]).abs() < 1e-7 * (ba[k].abs() + 1e-3),
            "block {k}: {} vs {}",
            ba[k],
            bb[k]
        );
    }
}

#[test]
fn gradient_with_pores_matches_finite_differences() {
    let x = positions(70, 0.06);
    let mut rng = Rng::new(22);
    let y = sample_with(&x, &THICK, &TEX, &ar1_noise(), Some(&pores()), &mut rng);
    let mut w = vec![1.0; x.len()];
    w[30] = 0.0;
    let q = pores();
    let noise = ar1_noise();
    let p0: Params = [0.85, 1.5, 0.12, 25.0, 240.0];
    let make = |p: &Params| profile(&x, &y, &w, p, &noise, Some(&q)).terms();
    let (c, g, b) = make(&p0);
    assert!((c - profile(&x, &y, &w, &p0, &noise, Some(&q)).cost()).abs() < 1e-9 * c.abs());
    for k in 0..NPARAM {
        let h = 1e-6 * p0[k].abs().max(1.0);
        let (mut pp, mut pm) = (p0, p0);
        pp[k] += h;
        pm[k] -= h;
        let fd = (make(&pp).0 - make(&pm).0) / (2.0 * h);
        assert!(
            (fd - g[k]).abs() <= 1e-5 * (fd.abs().max(g[k].abs()) + 1e-3),
            "param {k}: fd {fd}, analytic {}",
            g[k]
        );
        assert!(b[sym5(k, k)] >= 0.0);
    }
}

#[test]
fn a_pore_costs_less_with_pores() {
    // one deep pore in the middle of the cortex: with pores modelled it
    // costs less, relative to the cortex ending at the pore
    let x = positions(70, 0.06);
    let noise = Noise::white(400.0);
    let mut y: Vec<f32> = x.iter().map(|&xj| eval(xj, &THICK, RHO_C) as f32).collect();
    let mut rng = Rng::new(23);
    for (j, v) in y.iter_mut().enumerate() {
        *v += (20.0 * rng.normal()) as f32;
        if (0.75..0.95).contains(&x[j]) {
            *v -= 700.0;
        }
    }
    let w = vec![1.0; x.len()];
    let q = pores();
    let ended = [0.4, 0.6, 0.1, 30.0, 250.0]; // the cortex ending at the pore
    let cost = |p: &Params, pores: Option<&Pores>| {
        Profile {
            x: &x,
            y: &y,
            w: &w,
            p,
            rho_c: RHO_C,
            tex: &TEX,
            noise: &noise,
            gate: 0.15,
            pores,
        }
        .cost()
    };
    // without pores the cortex ending at the pore is cheaper; with pores
    // the whole cortex is
    assert!(cost(&ended, None) < cost(&THICK, None));
    assert!(cost(&THICK, Some(&q)) < cost(&ended, Some(&q)));
}

#[test]
fn estimation_recovers_the_pores() {
    let x = positions(170, 0.06);
    let (tex, noise, truth) = (TEX, ar1_noise(), pores());
    let n = 3000;
    let mut rng = Rng::new(24);
    let mut values = Vec::with_capacity(n * x.len());
    for _ in 0..n {
        values.extend(sample_with(&x, &THICK, &tex, &noise, Some(&truth), &mut rng));
    }
    let profiles = Profiles {
        n,
        m: x.len(),
        values,
        used: None,
    };
    let w = vec![1.0; x.len()];
    let starts = vec![THICK; n];
    let fits = Fits {
        profiles: &profiles,
        x: &x,
        w: &w,
        starts: &starts,
        rho_c: RHO_C,
    };
    let est = estimate(&fits, None, 0.15, None, true).pores.expect("pores found");
    // shallow pores (partial volume) pass for bone: the fraction a little low
    assert!(
        (est.fraction - truth.fraction).abs() < 0.05,
        "fraction {}",
        est.fraction
    );
    assert!((est.length / truth.length - 1.0).abs() < 0.35, "length {}", est.length);
    // without pores: none found
    let mut rng = Rng::new(25);
    let mut values = Vec::with_capacity(n * x.len());
    for _ in 0..n {
        values.extend(sample_with(&x, &THICK, &tex, &noise, None, &mut rng));
    }
    let profiles = Profiles {
        n,
        m: x.len(),
        values,
        used: None,
    };
    let fits = Fits {
        profiles: &profiles,
        ..fits
    };
    let none = estimate(&fits, None, 0.15, None, true).pores;
    assert!(none.is_none_or(|p| p.fraction < 0.02), "pores {none:?} from bone alone");
}

#[test]
fn with_pores_the_thickness_is_unbiased() {
    // the mean score at the truth, over profiles with pores: about zero
    // with pores modelled (a step of under a micrometre), while the
    // Gaussian model takes the pores for a thinner cortex
    let x = positions(170, 0.06);
    let (noise, truth) = (ar1_noise(), pores());
    let w = vec![1.0; x.len()];
    let mut rng = Rng::new(31);
    let n = 1000;
    let (mut with, mut without, mut curv) = (0.0, 0.0, 0.0);
    for _ in 0..n {
        let y = sample_with(&x, &THICK, &TEX, &noise, Some(&truth), &mut rng);
        let (_, g, b) = profile(&x, &y, &w, &THICK, &noise, Some(&truth)).terms();
        with += g[1];
        curv += b[sym5(1, 1)];
        without += profile(&x, &y, &w, &THICK, &noise, None).terms().1[1];
    }
    let step = -with / curv;
    assert!(step.abs() < 0.002, "thickness bias {step}");
    assert!(without > 20.0 * with.abs(), "Gaussian score {without} vs {with}");
}
