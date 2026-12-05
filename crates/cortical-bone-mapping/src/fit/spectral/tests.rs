use super::kalman::Profile;
use super::{estimate, Noise, Texture};
use crate::fit::profiles::Profiles;
use crate::model::{eval, Params, NPARAM};
use crate::util::{sym5, Rng};

const RHO_C: f64 = 1000.0;
const P: Params = [0.6, 0.8, 0.15, 30.0, 250.0];

fn positions(n: usize, step: f64) -> Vec<f64> {
    (0..n).map(|j| -2.0 + j as f64 * step).collect()
}

/// AR(2) autocovariances `γ_0..γ_{n−1}`.
fn ar2_acov(t: &Texture, n: usize) -> Vec<f64> {
    let (g0, g1) = t.stationary();
    let mut g = vec![g0, g1];
    for k in 2..n {
        g.push(t.a1 * g[k - 1] + t.a2 * g[k - 2]);
    }
    g.truncate(n);
    g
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
    let ge = ar2_acov(tex, x.len() + 1);
    let mut sig = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..n {
            let lag = obs[a].abs_diff(obs[b]);
            sig[a * n + b] = g[a] * g[b] * ge[lag] + noise.var * noise.phi.powi(lag as i32);
        }
    }
    // Cholesky
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = sig[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = if i == j { s.sqrt() } else { s / l[j * n + j] };
        }
    }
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
    // the noise alone's innovation variances: σ² (1 − φ^(2k)), k the gap
    let mut base = 0.0;
    for (a, &j) in obs.iter().enumerate() {
        let s0 = if a == 0 {
            noise.var
        } else {
            noise.var * (1.0 - noise.phi.powi(2 * (j - obs[a - 1]) as i32))
        };
        base += 0.5 * s0.ln();
    }
    quad + logdet - base
}

fn sample(x: &[f64], tex: &Texture, noise: &Noise, rng: &mut Rng) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    let (mut e1, mut e2, mut nu) = (0.0, 0.0, rng.normal() * noise.var.sqrt());
    for (j, &xj) in x.iter().enumerate() {
        let eps = tex.a1 * e1 + tex.a2 * e2 + rng.normal() * tex.s2.sqrt();
        (e2, e1) = (e1, eps);
        if j > 0 {
            nu = noise.phi * nu + rng.normal() * (noise.var * (1.0 - noise.phi * noise.phi)).sqrt();
        }
        let g = gate(xj, &P, tex.cortex, 0.15);
        y.push((eval(xj, &P, RHO_C) + g * eps + nu) as f32);
    }
    y
}

const TEX: Texture = Texture {
    a1: 1.3,
    a2: -0.6,
    s2: 900.0,
    cortex: 0.3,
};
const NOISE: Noise = Noise { var: 400.0, phi: 0.6 };

#[test]
fn the_filter_is_the_dense_gaussian_likelihood() {
    let x = positions(60, 0.06);
    let mut rng = Rng::new(1);
    let y = sample(&x, &TEX, &NOISE, &mut rng);
    let mut w = vec![1.0; x.len()];
    for j in [3, 4, 17, 40, 41, 42] {
        w[j] = 0.0; // gaps: predicted over, not observed
    }
    let p: Params = [0.55, 0.9, 0.12, 25.0, 240.0];
    for (tex, noise) in [
        (TEX, NOISE),
        (Texture::OFF, NOISE),
        (TEX, Noise { var: 400.0, phi: 0.0 }),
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
    let y = sample(&x, &TEX, &NOISE, &mut rng);
    let w = vec![1.0; x.len()];
    let noise = Noise { var: 250.0, phi: 0.0 };
    let pr = Profile {
        x: &x,
        y: &y,
        w: &w,
        p: &P,
        rho_c: RHO_C,
        tex: &Texture::OFF,
        noise: &noise,
        gate: 0.15,
    };
    let ls: f64 = (0..x.len())
        .map(|j| 0.5 * (y[j] as f64 - eval(x[j], &P, RHO_C)).powi(2) / noise.var)
        .sum();
    assert!((pr.cost() - ls).abs() < 1e-10 * ls);
}

#[test]
fn gradient_matches_finite_differences() {
    let x = positions(70, 0.06);
    let mut rng = Rng::new(3);
    let y = sample(&x, &TEX, &NOISE, &mut rng);
    let mut w = vec![1.0; x.len()];
    w[10] = 0.0;
    w[11] = 0.0;
    let p0: Params = [0.5, 0.95, 0.13, 20.0, 230.0];
    let make = |p: &Params| {
        Profile {
            x: &x,
            y: &y,
            w: &w,
            p,
            rho_c: RHO_C,
            tex: &TEX,
            noise: &NOISE,
            gate: 0.15,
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
        noise: &NOISE,
        gate: 0.15,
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

#[test]
fn estimation_recovers_the_noise_and_the_texture() {
    let step = 0.06;
    let x = positions(170, step);
    let n = 4000;
    let mut rng = Rng::new(4);
    let mut values = Vec::with_capacity(n * x.len());
    for _ in 0..n {
        values.extend(sample(&x, &TEX, &NOISE, &mut rng));
    }
    let profiles = Profiles {
        n,
        m: x.len(),
        values,
        used: None,
    };
    let w = vec![1.0; x.len()];
    let starts = vec![P; n];
    let model = estimate(&profiles, &x, &w, &starts, RHO_C, None, 0.15);
    let (est, noise) = (model.textures[0], model.noise);
    assert!(
        (noise.var / NOISE.var - 1.0).abs() < 0.05,
        "noise variance {}",
        noise.var
    );
    assert!((noise.phi - NOISE.phi).abs() < 0.03, "noise correlation {}", noise.phi);
    assert!(est.is_on());
    let (period, truth) = (est.period(step), TEX.period(step));
    assert!((period / truth - 1.0).abs() < 0.1, "period {period} vs {truth}");
    assert!((est.regularity() - TEX.regularity()).abs() < 0.05);
    let (g0, t0) = (est.stationary().0, TEX.stationary().0);
    assert!((g0 / t0 - 1.0).abs() < 0.15, "texture variance {g0} vs {t0}");
    assert!(
        (est.cortex - TEX.cortex).abs() < 0.1,
        "cortical amplitude {}",
        est.cortex
    );
    // no texture above the noise: off
    let mut values = Vec::with_capacity(n * x.len());
    for _ in 0..n {
        values.extend(sample(&x, &Texture::OFF, &NOISE, &mut rng));
    }
    let flat = Profiles {
        n,
        m: x.len(),
        values,
        used: None,
    };
    let none = estimate(&flat, &x, &w, &starts, RHO_C, None, 0.15);
    let t = none.textures[0];
    assert!(
        !t.is_on() || t.stationary().0 < 0.05 * NOISE.var,
        "texture {t:?} from noise alone"
    );
    // a smooth drift (real poles 0.96 and 0.54) is not a texture: off
    let drift = Texture {
        a1: 1.5,
        a2: -0.52,
        s2: 400.0,
        cortex: 1.0,
    };
    let mut values = Vec::with_capacity(n * x.len());
    for _ in 0..n {
        values.extend(sample(&x, &drift, &NOISE, &mut rng));
    }
    let drifting = Profiles {
        n,
        m: x.len(),
        values,
        used: None,
    };
    let t = estimate(&drifting, &x, &w, &starts, RHO_C, None, 0.15).textures[0];
    assert!(!t.is_on(), "texture {t:?} from a drift");
}

/// The texture estimated from `n` synthetic profiles with texture `tex`.
fn estimated(tex: &Texture, seed: u64) -> Texture {
    let x = positions(170, 0.06);
    let n = 4000;
    let mut rng = Rng::new(seed);
    let mut values = Vec::with_capacity(n * x.len());
    for _ in 0..n {
        values.extend(sample(&x, tex, &NOISE, &mut rng));
    }
    let profiles = Profiles {
        n,
        m: x.len(),
        values,
        used: None,
    };
    let w = vec![1.0; x.len()];
    estimate(&profiles, &x, &w, &vec![P; n], RHO_C, None, 0.15).textures[0]
}

#[test]
fn no_trabecular_bone_could_make_the_textures_that_are_off() {
    // louder than any mixture of marrow and bone: (ρc − ρs)²/4 = 235 225
    let loud = Texture { s2: 60_000.0, ..TEX };
    assert!(loud.stationary().0 > 0.25 * (RHO_C - P[3]).powi(2));
    let t = estimated(&loud, 5);
    assert!(!t.is_on(), "texture {t:?} louder than bone");
    // a period of 100 samples in trabecular segments of about 110
    let omega = 2.0 * std::f64::consts::PI / 100.0;
    let slow = Texture {
        a1: 2.0 * 0.97 * omega.cos(),
        a2: -0.97 * 0.97,
        s2: 5.0,
        cortex: 0.0,
    };
    assert!(slow.stationary().0 < 0.25 * (RHO_C - P[3]).powi(2));
    let t = estimated(&slow, 6);
    assert!(!t.is_on(), "texture {t:?} with under two periods per segment");
    // the bounds leave a trabecular texture on
    assert!(estimated(&TEX, 7).is_on());
}
