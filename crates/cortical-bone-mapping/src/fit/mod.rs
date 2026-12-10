//! Fitting the profile model to the profiles of a surface.
//!
//! [`fit_surface`] runs the stages in order:
//!
//! 1. sample a profile along each node's inward normal ([`profiles`]),
//!    following Treece et al. (2010);
//! 2. set the cortical density ([`density`]);
//! 3. set the blur: free, fixed, from a PSF or a PSF estimated from the
//!    profiles ([`psf`]);
//! 4. fit one model to all profiles (the global initialisation of our paper,
//!    Neeteson & Boyd 2025): every parameter takes one value shared by all
//!    nodes, which gives each method a robust start where individual profiles
//!    are noisy;
//! 5. fit with the chosen method: [`local`] (one fit per node, Treece et
//!    al. 2010), [`multigrid`] or [`regularized`] (Neeteson & Boyd 2025), the
//!    latter two on the [`global`] solver;
//! 6. compute the residuals, `r_i = √(Σ_j w_ij (f(x_j) − f_ij)² / Σ_j w_ij)`
//!    (the weighted RMS over the samples used), and scale per-node densities
//!    back ([`density`]).
//!
//! All methods minimise the same weighted least-squares data term (with the
//! residual weights of [`crate::model::residual_weights`]), so results differ
//! only by what links the nodes.
//!
//! # References
//!
//! * G. M. Treece, A. H. Gee, P. M. Mayhew, K. E. S. Poole, *High resolution
//!   cortical bone thickness measurement from clinical CT data*, Medical Image
//!   Analysis 14(3):276–290, 2010, doi:10.1016/j.media.2010.01.003.
//! * N. J. Neeteson, S. K. Boyd, *Advancing Cortical Bone Mapping with global
//!   optimization*, Computers in Biology and Medicine, 2025,
//!   doi:10.1016/j.compbiomed.2025.110636.

pub mod density;
pub mod global;
pub mod local;
pub mod multigrid;
pub mod profiles;
pub mod psf;
pub mod regularized;
pub mod spectral;
pub mod volumetric;

use ndarray::ArrayView3;

use crate::error::Error;
use crate::model::{eval, residual_weights, Params, NPARAM, RHO_B, RHO_S, SIGMA};
use crate::options::{Method, Options, ProfileModel, RhoCMode, SigmaMode, TextureScope};
use crate::result::{CbmResult, FitInfo};
use crate::surface::mesh::Mesh;
use crate::units::{Intensity, IntensityContrast};
use crate::util::V3;
use crate::volume::{Geometry, Voxel};
use local::FitSettings;
use profiles::{sampling_normals, Profiles, SampleLine};

/// Constraints for a partial refit of a surface (used by refinement).
#[derive(Clone, Copy, Debug, Default)]
pub struct FitConstraints<'a> {
    /// Voxels whose profile samples are ignored (weight zero), e.g. the
    /// regions of other bones.
    pub exclude: Option<ArrayView3<'a, bool>>,
    /// Per surface vertex: hold the node at its warm start (which must be
    /// given). With the regularised method such nodes are boundary
    /// conditions for their free neighbours; other methods simply keep the
    /// warm-start values.
    pub fixed: Option<&'a [bool]>,
    /// Cortical density to use instead of estimating it (modes `Fixed` and
    /// `Estimate`).
    pub rho_c: Option<f64>,
    /// Hold `(ρs, ρb)` at these values (regularised method).
    pub densities: Option<[f64; 2]>,
    /// Start `(ρs, ρb)` from these values instead of the global fit
    /// (regularised method; a warm start).
    pub density_start: Option<[f64; 2]>,
    /// Stop the global solve once its steps change the fitted periosteal
    /// edges by less than this (RMS, physical units; 0 = solve fully).
    pub edge_tol: f64,
    /// Hold a global `σ` at this value.
    pub sigma: Option<f64>,
    /// Start a global `σ` from this value (a warm start).
    pub sigma_start: Option<f64>,
    /// Hold the volumetric model's PSF `(σ_xy, σ_z)` at these values.
    pub psf: Option<[f64; 2]>,
    /// Start the volumetric model's PSF from these values (a warm start).
    pub psf_start: Option<[f64; 2]>,
    /// Skip the volumetric model's reliability outputs (noise, standard
    /// errors, data shares; the residuals are still computed): refinement's
    /// intermediate fits, whose outputs only move the surface.
    pub skip_reliability: bool,
    /// The spectral profile model's noise and texture to hold instead of
    /// estimating them (refinement, within a pass): one texture for the
    /// scan is held as it is; with one per node (whose nodes change with
    /// the surface) the noise and the gate are held and the textures are
    /// re-estimated with them.
    pub spectral: Option<&'a spectral::SpectralModel>,
}

/// The sampled data every method fits.
#[derive(Clone, Copy)]
pub(crate) struct Data<'a> {
    pub profiles: &'a Profiles,
    /// Sample positions along the profiles.
    pub x: &'a [f64],
    /// Residual weights per sample position.
    pub weights: &'a [f64],
    pub rho_c: f64,
    pub options: &'a Options,
    /// Settings of the method's global solves.
    pub solver: global::Settings,
    /// The spectral profile model of the global methods' data term
    /// ([`ProfileModel::Spectral`](crate::options::ProfileModel::Spectral)).
    pub spectral: Option<&'a spectral::SpectralModel>,
}

/// The fitted nodes: the sub-mesh of the surface, and inward sampling
/// directions.
pub(crate) struct Nodes<'a> {
    pub mesh: &'a Mesh,
    pub normals: &'a [V3],
}

/// Where a method starts.
pub(crate) struct Start<'a> {
    /// The single model fitted to all profiles.
    pub global: Params,
    /// Per node: its warm start, else `global`, with a fixed σ inserted.
    pub nodes: Vec<Params>,
    /// Per-node σ when the blur is fixed.
    pub sigma_fixed: Option<&'a [f64]>,
    /// Nodes held at their start (boundary conditions).
    pub held: Option<&'a [bool]>,
    /// The node starts are a warm start (a previous fit, e.g. refinement's),
    /// not only the global model.
    pub warm: bool,
}

/// The contrast of the cortex against soft tissue, `ρc − ρs` (`ρs` from the
/// global model), which weights the penalties: unlike `ρc` alone it does not
/// depend on where the image's units put their zero. Its magnitude, should
/// the global soft tissue be denser than `ρc`.
pub(crate) fn cortical_contrast(rho_c: f64, rho_s: f64) -> IntensityContrast {
    let contrast = (Intensity::new(rho_c) - Intensity::new(rho_s)).abs();
    if !(contrast.value() > 0.0) {
        log::warn!("the cortex has no contrast against soft tissue (rho_c {rho_c}, rho_s {rho_s}): no regularisation");
    }
    contrast
}

/// Roles of `[m, t, σ, ρs, ρb]` in the global methods: a single global value
/// or a field ([`ModelOptions::global`](crate::options::ModelOptions::global)).
pub(crate) fn base_roles(o: &Options) -> [global::Role; NPARAM] {
    o.model
        .global
        .map(|g| if g { global::Role::Global } else { global::Role::Field })
}

/// Settings of the per-node Levenberg–Marquardt fits.
pub(crate) fn local_settings(o: &Options, free_sigma: bool) -> FitSettings {
    let mut free = [true; NPARAM];
    free[SIGMA] = free_sigma;
    FitSettings {
        lower: o.model.lower,
        upper: o.model.upper,
        free,
        max_iterations: o.solver.max_iterations,
        ftol: o.solver.ftol,
        gtol: o.solver.gtol,
        xtol: o.solver.xtol,
    }
}

/// Settings of the global solves.
pub(crate) fn global_settings(o: &Options) -> global::Settings {
    global::Settings {
        max_iterations: o.solver.max_iterations,
        gtol: o.solver.gtol,
        xtol: o.solver.xtol,
        cg_max_iterations: o.solver.cg_max_iterations,
        cg_tolerance: o.solver.cg_tolerance,
        cg_forcing: o.solver.cg_forcing,
        cg_max_total: o.solver.cg_max_total,
        progress_every: o.solver.progress_every,
        edge_tol: 0.0,
    }
}

/// Fit the model on the nodes `keep` of an (already smoothed) `surface`.
/// `warm_start`, if given, holds initial parameters per surface vertex
/// (`None` entries fall back to the global fit).
pub fn fit_surface<T: Voxel>(
    image: &ArrayView3<T>,
    surface: Mesh,
    keep: &[bool],
    options: &Options,
    warm_start: Option<&[Option<Params>]>,
) -> Result<CbmResult, Error> {
    fit_surface_constrained(image, surface, keep, options, warm_start, &FitConstraints::default())
}

/// [`fit_surface`] with [`FitConstraints`].
pub fn fit_surface_constrained<T: Voxel>(
    image: &ArrayView3<T>,
    surface: Mesh,
    keep: &[bool],
    options: &Options,
    warm_start: Option<&[Option<Params>]>,
    constraints: &FitConstraints,
) -> Result<CbmResult, Error> {
    if let Method::Volumetric(v) = &options.method {
        // from the nodes' 1D profiles: the estimated cortical density (the 1D
        // estimate looks for cortex thick enough to show its density along
        // every profile, where the volumetric fit's own voxels were dominated
        // by thin cortex on clinical CT and its estimates were low) and,
        // optionally, the start (`volumetric::start`)
        let given = constraints.rho_c;
        let ps =
            volumetric::start::profile_start(image, &surface, keep, options, v, constraints, warm_start.is_some())?;
        let mut c = *constraints;
        c.rho_c = given.or(ps.rho_c);
        if c.psf.is_none() && c.psf_start.is_none() {
            c.psf_start = ps.psf;
        }
        if c.densities.is_none() && c.density_start.is_none() {
            c.density_start = ps.densities;
        }
        let warm = ps.warm.as_deref().or(warm_start);
        return volumetric::fit_surface(image, surface, keep, options, v, warm, &c);
    }
    let o = options;
    let mut timings = Vec::new();
    let st = crate::stage!("sampling");

    // ---- the nodes, their profiles and the cortical density
    let (sub, vertex_ids, normals) = select_nodes(&surface, keep, o)?;
    let points = sub.vertices.clone();
    let (mut profiles, x) = sample_profiles(image, &surface, &points, &normals, constraints.exclude, o);
    let weights = residual_weights(&x, o.model.residual_boost);
    // the density is measured as the options sample the profiles, whatever
    // the profile model (the spectral model fits them unsmoothed)
    let needs_density = constraints.rho_c.is_none() && !matches!(o.model.rho_c_mode, RhoCMode::Fixed);
    let measure =
        (needs_density && matches!(o.model.profile, ProfileModel::Spectral { .. }) && o.sampling.smoothing > 0.0)
            .then(|| profiles.smoothed(o.sampling.smoothing));
    let (rho_c, rho_c_node) =
        density::cortical_density(&mut profiles, measure.as_ref(), &x, &weights, constraints.rho_c, o)?;
    drop(measure);
    timings.push((
        "sampling".to_string(),
        crate::done!(
            st,
            "{} nodes, {} samples per profile, rho_c {rho_c:.1}{}",
            points.len(),
            x.len(),
            if rho_c_node.is_some() { " (per node)" } else { "" }
        ),
    ));
    let data = Data {
        profiles: &profiles,
        x: &x,
        weights: &weights,
        rho_c,
        options: o,
        solver: global::Settings {
            edge_tol: constraints.edge_tol,
            ..global_settings(o)
        },
        spectral: None,
    };
    let mut info = FitInfo {
        method: o.method.name().to_string(),
        ..Default::default()
    };

    // ---- the blur, and one model for all profiles
    let (mut psf, mut sigma_fixed) = given_blur(o, &normals);
    let st = crate::stage!("global fit");
    let mut global_params = initial_model(&data, sigma_fixed.as_deref(), constraints.densities);
    let held = held_subset(constraints.fixed, warm_start, &vertex_ids)?;
    timings.push((
        "global fit".to_string(),
        crate::done!(st, "[m, t, sigma, rho_s, rho_b] = {global_params:.3?}"),
    ));
    if let Some(h) = &held {
        log::debug!(
            "{} of {} nodes held at their warm start",
            h.iter().filter(|&&b| b).count(),
            h.len()
        );
    }
    let starts =
        |global: &Params, sigma_fixed: Option<&[f64]>| node_starts(global, warm_start, &vertex_ids, sigma_fixed);
    if let SigmaMode::EstimatePsf { model, min_ratio } = &o.model.sigma {
        let st = crate::stage!("psf estimation");
        let est = psf::estimate_from_fits(&data, &normals, &starts(&global_params, None), *model, *min_ratio)?;
        psf = Some(est);
        sigma_fixed = Some(normals.iter().map(|&nr| psf::sigma_along(est, nr)).collect());
        if o.init_from_global {
            global_params = density::fit_one_model(&data, global_params, sigma_fixed.as_deref());
        }
        timings.push(("psf estimation".to_string(), crate::done!(st, "psf {est:.3?}")));
    }

    // ---- the chosen method
    let st = crate::stage!("method fit");
    let start = Start {
        global: global_params,
        nodes: starts(&global_params, sigma_fixed.as_deref()),
        sigma_fixed: sigma_fixed.as_deref(),
        held: held.as_deref(),
        warm: warm_start.is_some(),
    };
    let nodes = Nodes {
        mesh: &sub,
        normals: &normals,
    };
    let mut params = fit_method(&data, &nodes, &start, constraints, &mut info, &mut timings);
    timings.push((
        format!("{} fit", o.method.name()),
        crate::done!(st, "method {}", o.method.name()),
    ));

    // ---- residuals, and per-node densities scaled back
    let mut residual = residuals(&data, &params);
    log::debug!(
        "median weighted RMS residual {:.2}, median thickness {:.3}",
        crate::util::median(&residual),
        crate::util::median(&params.iter().map(|p| p[crate::model::T]).collect::<Vec<_>>())
    );
    if let Some(node) = &rho_c_node {
        let kept = o.keep_profiles.then_some(&mut profiles);
        scale_to_node_density(node, rho_c, &mut params, &mut residual, kept);
    }
    timings.append(&mut info.timings);
    info.timings = timings;
    let reach = profiles.reach(&x);
    Ok(CbmResult {
        surface,
        vertex_ids,
        points,
        faces: sub.faces,
        normals,
        params,
        residual,
        rho_c,
        rho_c_node,
        reach,
        global_params,
        psf,
        info,
        profiles: o.keep_profiles.then_some((x, profiles)),
        volumetric: None,
    })
}

/// The nodes to fit: those of `keep` with a valid sampling direction. Their
/// sub-mesh, surface vertex ids, and inward sampling directions.
fn select_nodes(surface: &Mesh, keep: &[bool], o: &Options) -> Result<(Mesh, Vec<u32>, Vec<V3>), Error> {
    let outward = surface.vertex_normals();
    let dirs = sampling_normals(&outward, o.sampling.normal_constraint);
    let keep: Vec<bool> = keep.iter().zip(&dirs).map(|(&k, d)| k && d.is_some()).collect();
    let (sub, vertex_ids) = surface.submesh(&keep);
    if vertex_ids.is_empty() {
        log::warn!("no nodes to fit: none selected, or no valid sampling direction");
        return Err(Error::NoNodes);
    }
    log::debug!("{} of {} surface vertices are fitted", vertex_ids.len(), keep.len());
    let normals = vertex_ids.iter().map(|&v| dirs[v as usize].unwrap()).collect();
    Ok((sub, vertex_ids, normals))
}

/// The profiles of the nodes, with samples in `exclude` (and, with
/// `half_width_inside`, beyond half the object's width) unweighted; and
/// their sample positions.
fn sample_profiles<T: Voxel>(
    image: &ArrayView3<T>,
    surface: &Mesh,
    points: &[V3],
    normals: &[V3],
    exclude: Option<ArrayView3<bool>>,
    o: &Options,
) -> (Profiles, Vec<f64>) {
    let geom = &o.geometry;
    let resolution = o.sampling.resolution.unwrap_or_else(|| geom.min_spacing());
    let line = SampleLine::new(o.sampling.outside, o.sampling.inside, resolution);
    // the spectral model's covariance models the noise's correlation:
    // smoothing would only distort the spectrum it estimates
    let smoothing = match o.model.profile {
        ProfileModel::Spectral { .. } => 0.0,
        ProfileModel::Step => o.sampling.smoothing,
    };
    if smoothing != o.sampling.smoothing {
        log::debug!(
            "profile smoothing {} not applied: the spectral model's covariance models the noise",
            o.sampling.smoothing
        );
    }
    let mut profiles = Profiles::sample(image, geom, points, normals, &line, smoothing);
    let (d0, d1, d2) = image.dim();
    profiles.outside_image([d0, d1, d2], geom, points, normals, &line);
    if let Some(ex) = exclude {
        profiles.exclude(&ex, geom, points, normals, &line);
    }
    if o.sampling.half_width_inside {
        // the object's interior, rasterised on its bounding box only
        let (d0, d1, d2) = image.dim();
        let (lo, hi) = crate::surface::voxelize::index_box(surface, [d0, d1, d2], geom, 0.0);
        let shape = (hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1);
        let box_geom = Geometry {
            spacing: geom.spacing,
            origin: geom.to_physical(lo.map(|v| v as f64)),
        };
        let region = surface.voxelize(shape, &box_geom);
        profiles.limit_inside(&region.view(), lo, geom, points, normals, &line, geom.min_spacing());
    }
    (profiles, line.x)
}

/// A blur given by the options: the PSF, and σ per node (fixed or from the PSF).
fn given_blur(o: &Options, normals: &[V3]) -> (Option<[f64; 3]>, Option<Vec<f64>>) {
    match &o.model.sigma {
        SigmaMode::Free | SigmaMode::EstimatePsf { .. } => (None, None),
        SigmaMode::Fixed(s) => (None, Some(vec![*s; normals.len()])),
        SigmaMode::Psf(p) => (
            Some(*p),
            Some(normals.iter().map(|&nr| psf::sigma_along(*p, nr)).collect()),
        ),
    }
}

/// One model for all profiles (the global initialisation), or the initial
/// values; densities held at `densities` if given.
fn initial_model(data: &Data, sigma_fixed: Option<&[f64]>, densities: Option<[f64; 2]>) -> Params {
    let o = data.options;
    let mut init = o.model.init;
    if let Some(sf) = sigma_fixed {
        init[SIGMA] = sf.iter().sum::<f64>() / sf.len() as f64;
    }
    let mut global = if o.init_from_global {
        density::fit_one_model(data, init, sigma_fixed)
    } else {
        init
    };
    if let Some([rs, rb]) = densities {
        global[RHO_S] = rs;
        global[RHO_B] = rb;
    }
    global
}

/// The fixed surface vertices as fitted-node flags; each needs a warm start
/// to be held at.
pub(crate) fn held_subset(
    fixed: Option<&[bool]>,
    warm_start: Option<&[Option<Params>]>,
    vertex_ids: &[u32],
) -> Result<Option<Vec<bool>>, Error> {
    let Some(f) = fixed else {
        return Ok(None);
    };
    let held: Vec<bool> = vertex_ids.iter().map(|&v| f[v as usize]).collect();
    let has_warm = |k: usize| warm_start.is_some_and(|w| w[vertex_ids[k] as usize].is_some());
    if held.iter().enumerate().any(|(k, &h)| h && !has_warm(k)) {
        return Err(Error::InvalidOption("fixed nodes need a warm start".into()));
    }
    Ok(Some(held))
}

/// Fit with the chosen method; held nodes keep their starts.
fn fit_method(
    data: &Data,
    nodes: &Nodes,
    start: &Start,
    constraints: &FitConstraints,
    info: &mut FitInfo,
    timings: &mut Vec<(String, f64)>,
) -> Vec<Params> {
    let mut params = match data.options.model.profile {
        ProfileModel::Spectral { .. } => fit_spectral(data, nodes, start, constraints, info, timings),
        ProfileModel::Step => fit_with(data, nodes, start, constraints, info, timings),
    };
    if let Some(held) = start.held {
        for (k, &h) in held.iter().enumerate() {
            if h {
                params[k] = start.nodes[k];
            }
        }
    }
    params
}

/// Fit with the chosen method and `data`'s data term.
fn fit_with(
    data: &Data,
    nodes: &Nodes,
    start: &Start,
    constraints: &FitConstraints,
    info: &mut FitInfo,
    timings: &mut Vec<(String, f64)>,
) -> Vec<Params> {
    match &data.options.method {
        Method::Local => local::fit_nodes(data, start, info),
        Method::Multigrid { .. } => multigrid::fit(data, nodes, start, info),
        Method::Regularized { .. } => regularized::fit(data, nodes, start, constraints, info, timings),
        Method::Volumetric(_) => unreachable!("the volumetric model does not fit profiles"),
    }
}

/// The spectral profile model ([`ProfileModel::Spectral`]): the noise and
/// the texture are estimated from the residuals of a fit per node, then the
/// spectral fit starts from that fit. Without a warm start, the step model
/// is fitted first for this (a global start's residuals would hold whole
/// cortices where its single thickness is wrong, and the texture estimated
/// from them is that misfit, large and slow enough to explain a cortex); a
/// warm start (refinement's previous fit) already is one. The step fit is a
/// means to the estimate: its solves do not count in `info` (its time does).
fn fit_spectral(
    data: &Data,
    nodes: &Nodes,
    start: &Start,
    constraints: &FitConstraints,
    info: &mut FitInfo,
    timings: &mut Vec<(String, f64)>,
) -> Vec<Params> {
    let per_node = if start.warm {
        start.nodes.clone()
    } else {
        let st = crate::stage!("step fit (for the spectral model)");
        let mut pre = FitInfo::default();
        let mut pre_timings = Vec::new();
        let step = fit_with(data, nodes, start, constraints, &mut pre, &mut pre_timings);
        timings.extend(pre_timings.into_iter().map(|(k, t)| (format!("step fit: {k}"), t)));
        timings.extend(pre.timings.into_iter().map(|(k, t)| (format!("step fit: {k}"), t)));
        timings.push(("step fit".to_string(), st.end()));
        step
    };
    // the per-node fit as the start, with its global values (one per node)
    // as the median over the free nodes
    let roles = base_roles(data.options);
    let mut global = start.global;
    for c in 0..NPARAM {
        if roles[c] == global::Role::Global {
            let free: Vec<f64> = (0..per_node.len())
                .filter(|&k| !start.held.is_some_and(|h| h[k]))
                .map(|k| per_node[k][c])
                .collect();
            if !free.is_empty() {
                global[c] = crate::util::median(&free);
            }
        }
    }
    let from_step = Start {
        global,
        nodes: per_node,
        sigma_fixed: start.sigma_fixed,
        held: start.held,
        warm: true,
    };
    let fresh = !constraints.spectral.is_some_and(|h| h.textures.len() == 1);
    let mut model = spectral_model(data, nodes, &from_step, constraints.spectral, timings);
    let step = data.x.get(1).map_or(1.0, |b| b - data.x[0]);
    let fit = |model: &spectral::SpectralModel, start: &Start, info: &mut FitInfo, timings: &mut Vec<(String, f64)>| {
        let sm_data = Data {
            spectral: Some(model),
            ..*data
        };
        fit_with(&sm_data, nodes, start, constraints, info, timings)
    };
    let mut params = fit(&model, &from_step, info, timings);
    // cortical pores: estimated from the step fit's cortex, which ends at
    // the first large pore, so too few; re-estimated from each fit with
    // pores until they settle (a freshly estimated model only)
    if fresh && model.pores.is_some() {
        for round in 1..=PORE_ROUNDS {
            let fits = spectral::Fits {
                profiles: data.profiles,
                x: data.x,
                w: data.weights,
                starts: &params,
                rho_c: data.rho_c,
            };
            let new = spectral::estimate_pores(&fits);
            let rel = |a: f64, b: f64| (a - b).abs() / a.abs().max(b.abs()).max(f64::MIN_POSITIVE);
            let changed = match (model.pores, new) {
                (Some(a), Some(b)) => {
                    rel(a.fraction, b.fraction) > PORE_TOLERANCE || rel(a.length, b.length) > PORE_TOLERANCE
                }
                (None, None) => false,
                _ => true,
            };
            log::debug!(
                "spectral model, pore round {round}: {:.4} of the cortex, length {:.4}{}",
                new.map_or(0.0, |p| p.fraction),
                new.map_or(0.0, |p| p.length * step),
                if changed { "" } else { " (settled)" }
            );
            if !changed {
                break;
            }
            model.pores = new;
            let warm = Start {
                nodes: params.clone(),
                ..from_step
            };
            let st = crate::stage!("spectral fit, pores re-estimated");
            params = fit(&model, &warm, info, timings);
            timings.push((format!("spectral fit, pore round {round}"), st.end()));
            if model.pores.is_none() {
                break;
            }
        }
    }
    info.spectral = Some(model.info(step));
    info.spectral_model = Some(model);
    params
}

/// Most re-estimates of the cortical pores within a fit, and the relative
/// change in their fraction and length below which they have settled.
const PORE_ROUNDS: usize = 5;
const PORE_TOLERANCE: f64 = 0.05;

/// The spectral model of a global method's data term, estimated from the
/// residuals of `start` (the step model's fit): per scan, or per node pooled
/// over the regularisation's reach (`reg_sigma`, or the multigrid's finest
/// spacing).
fn spectral_model(
    data: &Data,
    nodes: &Nodes,
    start: &Start,
    held: Option<&spectral::SpectralModel>,
    timings: &mut Vec<(String, f64)>,
) -> spectral::SpectralModel {
    let o = data.options;
    if let Some(h) = held.filter(|h| h.textures.len() == 1) {
        log::debug!("spectral model held");
        return h.clone();
    }
    let (texture, pores) = match o.model.profile {
        ProfileModel::Spectral { texture, pores } => (texture, pores),
        ProfileModel::Step => (TextureScope::Scan, false),
    };
    let st = crate::stage!("spectral model");
    let near;
    let pool = match texture {
        TextureScope::Scan => None,
        TextureScope::Node => {
            let sigma = match &o.method {
                Method::Regularized { sigma, .. } => *sigma,
                Method::Multigrid { spacings, .. } => spacings.last().copied().unwrap_or(1.0),
                _ => 1.0,
            };
            near = crate::operators::Neighbours::new(nodes.mesh, o.distance());
            Some((&near, sigma))
        }
    };
    // the gate's width: the median blur of the step's fit (or held)
    let gate = held.map_or_else(
        || {
            let sigmas: Vec<f64> = start.nodes.iter().map(|p| p[SIGMA].abs()).collect();
            crate::util::median(&sigmas).max(1e-6)
        },
        |h| h.gate,
    );
    let fits = spectral::Fits {
        profiles: data.profiles,
        x: data.x,
        w: data.weights,
        starts: &start.nodes,
        rho_c: data.rho_c,
    };
    let model = spectral::estimate(&fits, pool, gate, held.map(|h| h.noise), pores);
    timings.push(("spectral model".to_string(), st.end()));
    model
}

/// Densities, residuals (and kept profiles) fitted at the common `ρc`,
/// scaled back to each node's own cortical density `node`.
fn scale_to_node_density(
    node: &[f64],
    rho_c: f64,
    params: &mut [Params],
    residual: &mut [f64],
    mut profiles: Option<&mut Profiles>,
) {
    for (i, &rn) in node.iter().enumerate() {
        let s = rn / rho_c;
        params[i][RHO_S] *= s;
        params[i][RHO_B] *= s;
        residual[i] *= s;
        if let Some(p) = profiles.as_deref_mut() {
            let m = p.m;
            p.values[i * m..(i + 1) * m].iter_mut().for_each(|v| *v *= s as f32);
        }
    }
}

/// Per fitted node: its warm start (by surface vertex), else `global`, with
/// a fixed σ inserted.
fn node_starts(
    global: &Params,
    warm_start: Option<&[Option<Params>]>,
    vertex_ids: &[u32],
    sigma_fixed: Option<&[f64]>,
) -> Vec<Params> {
    (0..vertex_ids.len())
        .map(|k| {
            let mut p = warm_start.and_then(|w| w[vertex_ids[k] as usize]).unwrap_or(*global);
            if let Some(sf) = sigma_fixed {
                p[SIGMA] = sf[k];
            }
            p
        })
        .collect()
}

/// Weighted RMS residual per node (over the samples used).
fn residuals(data: &Data, params: &[Params]) -> Vec<f64> {
    let (x, profiles) = (data.x, data.profiles);
    let wsum: f64 = data.weights.iter().sum();
    params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let y = profiles.row(i);
            let wr = profiles.row_weights(i, data.weights);
            let s: f64 = x
                .iter()
                .zip(y)
                .zip(wr.iter())
                .map(|((&xj, &yj), &w)| w * (eval(xj, p, data.rho_c) - yj as f64).powi(2))
                .sum();
            let ws: f64 = wr.iter().sum();
            (s / if ws > 0.0 { ws } else { wsum }).sqrt()
        })
        .collect()
}
