//! The spectral texture profile model in the global methods, on phantoms
//! (CI checks of the plumbing, not tuning): with white noise and a uniform
//! trabecular density it must fit as accurately as the step model, with
//! either texture scope, with the smoothing and the curvature penalties, and
//! in the multigrid method.

mod common;
use common::*;
use cortical_bone_mapping::*;

fn spectral(o: Options, texture: TextureScope) -> Options {
    Options {
        model: ModelOptions {
            profile: ProfileModel::Spectral { texture, pores: false },
            ..o.model
        },
        ..o
    }
}

#[test]
fn spectral_global_methods_are_accurate_on_a_noisy_cylinder() {
    let ph = cylinder(40.0, 1);
    let (img, mask) = ph.generate();
    let multigrid = Method::Multigrid {
        spacings: vec![4.0, 2.0, 1.0],
        neighbours: 5,
        seed: 0,
    };
    let curvature = regularized(
        100,
        Some(CurvatureOptions {
            mode: CurvatureMode::Change,
            ..Default::default()
        }),
    );
    let cases = [
        (
            "regularized, per scan",
            regularized(100, None),
            TextureScope::Scan,
            0.02,
        ),
        (
            "regularized, per node",
            regularized(100, None),
            TextureScope::Node,
            0.02,
        ),
        ("regularized + curvature", curvature, TextureScope::Scan, 0.02),
        ("multigrid", multigrid, TextureScope::Scan, 0.03),
    ];
    for (name, method, scope, tol) in cases {
        let o = spectral(options(&ph, method), scope);
        let r = run(img.view(), mask.view(), NO_SUB, &o).unwrap();
        let (bias, rmse) = thickness_error(&ph, &r);
        assert!(bias.abs() < 0.01, "{name}: bias {bias}");
        assert!(rmse < tol, "{name}: rmse {rmse}");
        assert!(periosteal_error(&ph, &r) < 0.02, "{name}: periosteal error");
        let info = r.info.spectral.expect("spectral estimates");
        assert_eq!(info.per_node, scope == TextureScope::Node, "{name}");
        assert!(
            info.noise_sd > 0.0 && info.noise_sd.is_finite(),
            "{name}: noise {info:?}"
        );
        assert!(
            info.noise_correlation.abs() < 1.0 && info.noise_length >= 0.0,
            "{name}: noise {info:?}"
        );
    }
}

/// Refinement with the spectral model converges: its fits after the first
/// are warm-started, and estimate the noise and texture from that warm
/// start (a step-model pre-fit warm-started from the spectral solution once
/// exhausted its budget and flagged every fit as unconverged).
#[test]
fn refinement_with_the_spectral_model_converges() {
    let ph = cortical_bone_mapping::phantoms::shell::ShellPhantom {
        mask_offset: 0.35,
        mask_bump: 0.25,
        noise: 30.0,
        ..Default::default()
    };
    let (img, bad) = ph.generate();
    let truth = cortical_bone_mapping::phantoms::shell::ShellPhantom {
        mask_offset: 0.0,
        mask_bump: 0.0,
        ..ph.clone()
    }
    .generate()
    .1;
    let o = spectral(options(&ph, regularized(100, None)), TextureScope::Scan);
    let r = refine_segmentation(img.view(), bad.view(), NO_SUB, &o, &RefineOptions::default()).unwrap();
    assert!(r.converged, "{:?}", r.history);
    assert!(!r.result.info.budget_exhausted);
    let after = dice(r.periosteal_mask.as_ref().unwrap(), &truth);
    assert!(after > 0.99, "dice {after}");
}

#[test]
fn the_step_model_reports_no_spectral_estimates() {
    let ph = cylinder(40.0, 1);
    let (img, mask) = ph.generate();
    let r = run(img.view(), mask.view(), NO_SUB, &options(&ph, regularized(100, None))).unwrap();
    assert!(r.info.spectral.is_none());
}

#[test]
fn the_spectral_model_needs_a_global_method() {
    let ph = cylinder(0.0, 0);
    for method in [Method::Local, volumetric_tied()] {
        let o = spectral(options(&ph, method), TextureScope::Scan);
        assert!(o.validate().is_err());
    }
}
