//! The volumetric model (extension): the profile model evaluated at every
//! voxel of a band around the surface (see the method page of the documentation).
//!
//! The 1D methods sample one interpolated profile per node along a normal
//! taken from the mesh. Here every voxel within `[−outside, inside]` of the
//! fixed surface is a sample, placed by its signed distance and owning the
//! parameters interpolated from the vertices of its closest face (`band`).
//! So the samples are real voxels, each used once, the normal of a sample is
//! the gradient of the distance at the sample (different on either side of a
//! corner), and the blur is one scanner PSF, `σ_n² = σ_xy² (1 − n_a²) +
//! σ_z² n_a²` for a normal with component `n_a` along the scanner axis,
//! instead of a fitted `σ` per node. That is the in-plane / out-of-plane
//! blur of Treece & Gee (2015, appendix A), which they regress on the blurs
//! of per-location 1D fits; here `σ_xy` and `σ_z` are fitted with the
//! model.
//!
//! The fit (`fit_surface`) runs:
//!
//! 1. the band, from the fixed surface;
//! 2. one model for all band voxels, every parameter global (as the 1D
//!    methods' initialisation; skipped when refinement passes a PSF to start
//!    from);
//! 3. the fields released: `m`, `t` per node with the spatial smoothing `ω`
//!    of the regularised method and optionally a curvature penalty on the
//!    fitted surfaces (they define the periosteal and endosteal surfaces),
//!    `ρs`, `ρb` per node with the same smoothing, and the PSF global
//!    (`problem`, on the shared Gauss–Newton/PCG solver);
//! 4. the reliability outputs (`reliability`).
//!
//! `ρc` is given, or, to be estimated, estimated beforehand from the nodes'
//! profiles by the 1D estimate (`fit::profile_rho_c`).
//!
//! The surface is fixed during a fit; refinement moves it by the fitted
//! `m − t/2`, as for the 1D methods. Neighbourhoods default to distance along
//! the surface ([`crate::operators::Distance::Surface`]).
//!
//! # References
//!
//! * G. M. Treece, A. H. Gee, *Independent measurement of femoral cortical
//!   thickness and cortical bone density using clinical CT*, Medical Image
//!   Analysis 20(1):249–264, 2015.

pub(crate) mod band;
#[cfg(feature = "bench")]
pub mod bench;
pub(crate) mod problem;
mod quantise;
mod reach;
mod reliability;
pub(crate) mod start;
#[cfg(test)]
mod tests;

use ndarray::ArrayView3;

use self::band::{Band, BandSpec};
use self::problem::{Prepared, VolumetricProblem, M, NV, RHO_B, RHO_S, SXY, SZ, T};
use self::reach::{node_reach, uniform_reach, Reach, ReachSpec};
use super::global::{minimise, Role};
use super::profiles::{sampling_normals, NormalConstraint};
use super::regularized::curvature_operator;
use super::{cortical_contrast, global_settings, held_subset, FitConstraints, Nodes};
use crate::error::Error;
use crate::model::{Params, M as PM, RHO_B as PRB, RHO_S as PRS, SIGMA as PS, T as PT};
use crate::operators::{CurvatureOperator, Neighbours, SmoothingOperator};
use crate::options::{AxialBlur, Options, VolumetricOptions};
use crate::result::{CbmResult, FitInfo, VolumetricInfo};
use crate::surface::mesh::Mesh;
use crate::units::{Length, Quantity, N2, P2};
use crate::util::{dot, scale, V3};
use crate::volume::{Geometry, Voxel};

/// Fit the volumetric model on the nodes `keep` of an (already smoothed)
/// `surface`; see the module documentation. `warm_start` holds initial
/// parameters per surface vertex.
pub(crate) fn fit_surface<T: Voxel>(
    image: &ArrayView3<T>,
    surface: Mesh,
    keep: &[bool],
    options: &Options,
    v: &VolumetricOptions,
    warm_start: Option<&[Option<Params>]>,
    c: &FitConstraints,
) -> Result<CbmResult, Error> {
    let st = crate::stage!("band");
    let mut timings = Vec::new();
    let (d0, d1, d2) = image.dim();
    let cut = ImageEdge::new([d0, d1, d2], &options.geometry);
    let nodes = FitNodes::new(&surface, keep, options.sampling.normal_constraint, &cut)?;
    let reach = band_reach(image, &nodes, options, v);
    let mut spec = band_spec(options, v, c.exclude);
    spec.grid = reliability_wanted(options, c);
    if v.adaptive_band.is_some() {
        spec.face_reach = Some(face_reach(&nodes.mesh, &reach));
    }
    let band = Band::build(image, &surface, &nodes.fitted, nodes.mesh.faces.len(), &spec);
    if band.is_empty() {
        log::warn!("the volumetric band is empty");
        return Err(Error::NoNodes);
    }
    timings.push((
        "band".to_string(),
        crate::done!(
            st,
            "{} nodes, {} fitted faces, {} voxels ({:.1} per node), outside {} / inside {}{}, stride {}",
            nodes.ids.len(),
            nodes.mesh.faces.len(),
            band.len(),
            band.len() as f64 / nodes.ids.len() as f64,
            options.sampling.outside,
            options.sampling.inside,
            if v.adaptive_band.is_some() { " (adaptive)" } else { "" },
            v.voxel_stride
        ),
    ));
    let held = held_subset(c.fixed, warm_start, &nodes.ids)?;
    let fit = Fit::new(&band, &nodes, options, v, *c, held.as_deref());
    let mut info = FitInfo {
        method: "volumetric".to_string(),
        ..Default::default()
    };
    let rho_c = fit.rho_c();
    let st = crate::stage!("global fit");
    let global = fit.global_stage(rho_c, &mut info);
    timings.push((
        "global fit".to_string(),
        crate::done!(
            st,
            "rho_c {rho_c:.1}; [m, t, rho_s, rho_b, sigma_xy, sigma_z] = {global:.3?}"
        ),
    ));
    let starts = fit.node_starts(&global, warm_start);
    let out = fit.field_stage(rho_c, &global, &starts, &mut info, &mut timings);
    timings.append(&mut info.timings);
    info.timings = timings;
    Ok(CbmResult {
        vertex_ids: nodes.ids.clone(),
        points: nodes.mesh.vertices.clone(),
        faces: nodes.mesh.faces.clone(),
        normals: nodes.directions.clone(),
        params: out.params,
        residual: out.residual,
        rho_c,
        rho_c_node: None,
        reach: None,
        global_params: global_params(&global),
        psf: Some(psf_per_axis(global_psf(&out.scalars), v.scanner_axis)),
        info,
        profiles: None,
        volumetric: Some(VolumetricInfo {
            reach: reach.outside.iter().zip(&reach.inside).map(|(&o, &i)| [o, i]).collect(),
            ..out.info
        }),
        surface,
    })
}

/// The fitted nodes: the sub-mesh of `keep`, the surface vertex of each
/// node, its inward normal and reporting direction, and the fitted-face
/// number of every surface face (`None` unless all its vertices are
/// fitted).
///
/// The model measures `m` and `t` along the surface normal (each voxel's
/// direction to its closest point); the curvature penalty and the axial
/// part of the PSF use the node's inward normal `n`. The results report
/// them along the direction `d` of the sampling's normal constraint, as the
/// 1D methods' profiles are: for a planar cortex, an edge at distance `x`
/// along `n` lies at `x / (n · d)` along `d`, so reported values are the
/// model's divided by `n · d` (and warm starts, which come in reported
/// values, multiplied by it). Without a constraint `d = n`. On a shaft the
/// in-plane constraint also keeps the reported edges from folding where the
/// surface is rounded off at the image's cut ends, whose normals tilt
/// towards the axis. That tilt is the rounding, not anatomy, so within
/// [`ImageEdge::MARGIN`] voxels of the image's edge no conversion is made
/// (`n · d` taken as 1); elsewhere it is clamped at [`MIN_COS`].
struct FitNodes {
    mesh: Mesh,
    ids: Vec<u32>,
    normals: Vec<V3>,
    directions: Vec<V3>,
    /// `n · d`, at least [`MIN_COS`].
    cos: Vec<f64>,
    fitted: Vec<Option<u32>>,
}

/// The smallest `n · d` used to convert between the model's and the
/// reported distances (60°).
const MIN_COS: f64 = 0.5;

/// The edge of the image, where a bone that leaves it is cut.
struct ImageEdge<'a> {
    dims: [usize; 3],
    geom: &'a Geometry,
}

impl<'a> ImageEdge<'a> {
    /// Voxels from the edge within which the surface is the cut's rounding.
    const MARGIN: f64 = 2.0;

    fn new(dims: [usize; 3], geom: &'a Geometry) -> Self {
        ImageEdge { dims, geom }
    }

    /// Whether physical point `p` is within [`Self::MARGIN`] voxels of the
    /// image's edge.
    fn near(&self, p: V3) -> bool {
        let q = self.geom.to_index(p);
        (0..3).any(|a| q[a] < Self::MARGIN || q[a] > self.dims[a] as f64 - 1.0 - Self::MARGIN)
    }
}

impl FitNodes {
    fn new(surface: &Mesh, keep: &[bool], constraint: NormalConstraint, cut: &ImageEdge) -> Result<Self, Error> {
        let outward = surface.vertex_normals();
        let dirs = sampling_normals(&outward, constraint);
        let keep: Vec<bool> = keep.iter().zip(&dirs).map(|(&k, d)| k && d.is_some()).collect();
        let (mesh, ids) = surface.submesh(&keep);
        if ids.is_empty() || mesh.faces.is_empty() {
            return Err(Error::NoNodes);
        }
        let mut next = 0u32;
        let fitted = surface
            .faces
            .iter()
            .map(|f| {
                f.iter().all(|&v| keep[v as usize]).then(|| {
                    next += 1;
                    next - 1
                })
            })
            .collect();
        let normals: Vec<V3> = ids.iter().map(|&v| scale(outward[v as usize], -1.0)).collect();
        let directions: Vec<V3> = ids.iter().map(|&v| dirs[v as usize].unwrap()).collect();
        let cos = ids
            .iter()
            .zip(normals.iter().zip(&directions))
            .map(|(&v, (n, d))| {
                if cut.near(surface.vertices[v as usize]) {
                    1.0
                } else {
                    dot(*n, *d).max(MIN_COS)
                }
            })
            .collect();
        Ok(FitNodes {
            mesh,
            ids,
            normals,
            directions,
            cos,
            fitted,
        })
    }
}

/// Each node's reach: adaptive ([`reach`]) with
/// [`VolumetricOptions::adaptive_band`], else the sampling range.
fn band_reach<T: Voxel>(image: &ArrayView3<T>, nodes: &FitNodes, o: &Options, v: &VolumetricOptions) -> Reach {
    let s = &o.sampling;
    match v.adaptive_band {
        Some(cap) => {
            let points: Vec<V3> = nodes.mesh.vertices.clone();
            let spec = ReachSpec {
                geom: &o.geometry,
                outside: s.outside,
                inside: s.inside,
                cap,
            };
            node_reach(image, &points, &nodes.normals, &spec)
        }
        None => uniform_reach(nodes.ids.len(), s.outside, s.inside),
    }
}

/// The reach of every fitted face: the largest of its nodes'.
fn face_reach(mesh: &Mesh, reach: &Reach) -> Vec<[f64; 2]> {
    mesh.faces
        .iter()
        .map(|f| {
            let pick = |r: &[f64]| f.iter().map(|&v| r[v as usize]).fold(0.0, f64::max);
            [pick(&reach.outside), pick(&reach.inside)]
        })
        .collect()
}

/// The band's settings from the options.
fn band_spec<'a>(o: &'a Options, v: &VolumetricOptions, exclude: Option<ArrayView3<'a, bool>>) -> BandSpec<'a> {
    BandSpec {
        geom: &o.geometry,
        outside: o.sampling.outside,
        inside: o.sampling.inside,
        boost: o.model.residual_boost,
        axis: v.scanner_axis,
        exclude,
        stride: v.voxel_stride,
        face_reach: None,
        grid: false,
    }
}

/// Whether the reliability outputs are wanted: by the options, and not in
/// refinement's intermediate fits.
fn reliability_wanted(o: &Options, c: &FitConstraints) -> bool {
    o.reliability && !c.skip_reliability && c.edge_tol == 0.0
}

/// What the stages of one fit share.
struct Fit<'a, 'c> {
    band: &'a Band,
    nodes: &'a FitNodes,
    o: &'a Options,
    v: &'a VolumetricOptions,
    c: FitConstraints<'c>,
    held: Option<&'a [bool]>,
    neighbours: Neighbours,
    /// The smoothing operator of the density fields (if they are fields) and
    /// of the edge fields (with `edge_lambda`).
    smoothing: Option<SmoothingOperator>,
    lower: [f64; NV],
    upper: [f64; NV],
}

/// The fitted values at the nodes, and the reliability outputs.
struct Outputs {
    params: Vec<Params>,
    residual: Vec<f64>,
    scalars: [f64; NV],
    info: VolumetricInfo,
}

impl<'a, 'c> Fit<'a, 'c> {
    fn new(
        band: &'a Band,
        nodes: &'a FitNodes,
        o: &'a Options,
        v: &'a VolumetricOptions,
        c: FitConstraints<'c>,
        held: Option<&'a [bool]>,
    ) -> Self {
        let neighbours = Neighbours::new(&nodes.mesh, o.distance());
        let density_fields = !v.global_densities && c.densities.is_none();
        let smoothing = (density_fields && v.lambda > 0.0 || v.edge_lambda > 0.0)
            .then(|| SmoothingOperator::new(&neighbours, v.neighbours, v.sigma, v.cutoff));
        let (lo, hi) = (o.model.lower, o.model.upper);
        Fit {
            band,
            nodes,
            o,
            v,
            c,
            held,
            neighbours,
            smoothing,
            lower: [lo[PM], lo[PT], lo[PRS], lo[PRB], lo[PS], lo[PS]],
            upper: [hi[PM], hi[PT], hi[PRS], hi[PRB], hi[PS], hi[PS]],
        }
    }

    /// The cortical density: given (held, or estimated from the profiles by
    /// the caller, `fit::profile_rho_c`), else the options' fixed value.
    fn rho_c(&self) -> f64 {
        self.c.rho_c.unwrap_or(self.o.model.rho_c)
    }

    /// Roles of the parameters: `fields` for the field stage, all global
    /// for the initialisation; held densities and PSF are fixed. Also
    /// whether `σ_z` is tied to `σ_xy`.
    fn roles(&self, fields: bool) -> ([Role; NV], bool) {
        let node = if fields { Role::Field } else { Role::Global };
        let density = |global: bool| {
            if self.c.densities.is_some() {
                Role::Fixed
            } else if global {
                Role::Global
            } else {
                node
            }
        };
        let rho_s = density(self.v.global_densities || self.v.global_soft_tissue);
        let rho_b = density(self.v.global_densities);
        let held_psf = self.c.psf.is_some();
        let sxy = if held_psf || self.v.sigma_xy.is_some() {
            Role::Fixed
        } else {
            Role::Global
        };
        let (sz, tied) = match (held_psf, self.v.sigma_z) {
            (true, _) | (false, AxialBlur::Fixed(_)) => (Role::Fixed, false),
            (false, AxialBlur::Tied) => (Role::Global, true),
            (false, AxialBlur::Fit) => (Role::Global, false),
        };
        ([node, node, rho_s, rho_b, sxy, sz], tied)
    }

    /// `scalars` with the fixed parameters (held densities and PSF, given
    /// widths) set.
    fn fixed_values(&self, scalars: &[f64; NV]) -> [f64; NV] {
        let mut f = *scalars;
        if let Some([rs, rb]) = self.c.densities {
            f[RHO_S] = rs;
            f[RHO_B] = rb;
        }
        if let Some(s) = self.v.sigma_xy {
            f[SXY] = s;
        }
        if let AxialBlur::Fixed(s) = self.v.sigma_z {
            f[SZ] = s;
        }
        if let Some([sxy, sz]) = self.c.psf {
            f[SXY] = sxy;
            f[SZ] = sz;
        }
        f
    }

    /// The problem of a stage (`fields` or the all-global initialisation).
    fn problem<'p>(
        &'p self,
        fields: bool,
        rho_c: f64,
        scalars: &[f64; NV],
        curvature: Option<&'p CurvatureOperator>,
    ) -> VolumetricProblem<'p> {
        let (roles, tied) = self.roles(fields);
        // the regularised method's weights: λ/N on the densities (relative to
        // the contrast), λ (ρc − ρs)² / (N t0²) on m and t (relative to the
        // global thickness), so that the smoothing costs have the units of
        // the data cost (squared contrast)
        let nn = self.nodes.ids.len() as f64;
        let kappa = self.v.lambda / nn;
        let t0 = Length::new(scalars[T].max(1e-6));
        let contrast = cortical_contrast(rho_c, scalars[RHO_S]);
        let kappa_edges: Quantity<N2, P2> = contrast * contrast * self.v.edge_lambda / (t0 * t0 * nn);
        let kappa_edges = kappa_edges.value();
        VolumetricProblem {
            band: self.band,
            faces: &self.nodes.mesh.faces,
            nodes: self.nodes.ids.len(),
            rho_c,
            roles,
            tied,
            fixed: self.fixed_values(scalars),
            frozen: if fields { self.held } else { None },
            smoothing: if fields {
                self.smoothing
                    .as_ref()
                    .map(|op| (op, [kappa_edges, kappa_edges, kappa, kappa]))
            } else {
                None
            },
            curvature: if fields { curvature } else { None },
            lower: self.lower,
            upper: self.upper,
        }
    }

    /// The initial scalars: the options' initial model, with warm-started
    /// densities and PSF.
    fn initial_scalars(&self) -> [f64; NV] {
        let i = self.o.model.init;
        let mut s = [i[PM], i[PT], i[PRS], i[PRB], i[PS], i[PS]];
        if let Some([rs, rb]) = self.c.density_start {
            s[RHO_S] = rs;
            s[RHO_B] = rb;
        }
        if let Some([sxy, sz]) = self.c.psf_start {
            s[SXY] = sxy;
            s[SZ] = sz;
        }
        self.fixed_values(&s)
    }

    /// Stage 2: one model for all band voxels (unless not wanted, or the PSF
    /// comes from a previous fit).
    fn global_stage(&self, rho_c: f64, info: &mut FitInfo) -> [f64; NV] {
        let start = self.initial_scalars();
        if !self.o.init_from_global || self.c.psf_start.is_some() {
            return start;
        }
        let pr = self.problem(false, rho_c, &start, None);
        let prep = Prepared::new(&pr);
        let mut x: Vec<f64> = prep.lay.globals.iter().map(|&c| start[c]).collect();
        let si = minimise(&prep, &mut x, &global_settings(self.o));
        info.add_solve(&si);
        let mut out = pr.fixed;
        for (gi, &c) in prep.lay.globals.iter().enumerate() {
            out[c] = x[gi];
        }
        if pr.tied {
            out[SZ] = out[SXY];
        }
        out
    }

    /// The starting node parameters `[m, t, ρs, ρb]`: warm starts, else the
    /// global model.
    fn node_starts(&self, global: &[f64; NV], warm: Option<&[Option<Params>]>) -> Vec<[f64; 4]> {
        self.nodes
            .ids
            .iter()
            .zip(&self.nodes.cos)
            .map(|(&v, &c)| match warm.and_then(|w| w[v as usize]) {
                // warm starts are in reported distances (along `d`)
                Some(p) => [p[PM] * c, p[PT] * c, p[PRS], p[PRB]],
                None => [global[M], global[T], global[RHO_S], global[RHO_B]],
            })
            .collect()
    }

    /// The curvature penalty on the fitted surfaces (lengths default to the
    /// global thickness).
    fn curvature(&self, rho_c: f64, global: &[f64; NV]) -> Option<CurvatureOperator> {
        let nodes = Nodes {
            mesh: &self.nodes.mesh,
            normals: &self.nodes.normals,
        };
        self.v.curvature.as_ref().map(|cv| {
            let contrast = cortical_contrast(rho_c, global[RHO_S]);
            curvature_operator(cv, &nodes, &self.neighbours, contrast, global[T].max(1e-6))
        })
    }

    /// Stages 3 and 5: the field fit from `starts`, then the outputs at its
    /// solution, on the same prepared problem.
    fn field_stage(
        &self,
        rho_c: f64,
        global: &[f64; NV],
        starts: &[[f64; 4]],
        info: &mut FitInfo,
        timings: &mut Vec<(String, f64)>,
    ) -> Outputs {
        let st = crate::stage!("volumetric fit");
        let curv = self.curvature(rho_c, global);
        let pr = self.problem(true, rho_c, global, curv.as_ref());
        let prep = Prepared::new(&pr);
        let mut x = field_variables(&prep, global, starts);
        let settings = super::global::Settings {
            edge_tol: self.c.edge_tol,
            ..global_settings(self.o)
        };
        let si = minimise(&prep, &mut x, &settings);
        info.add_solve(&si);
        timings.push(("volumetric fit".to_string(), st.end()));
        self.outputs(&prep, global, &x, timings)
    }

    /// Stage 5: node parameters, residuals and (unless not wanted) the
    /// reliability outputs at `x`.
    fn outputs(&self, prep: &Prepared, global: &[f64; NV], x: &[f64], timings: &mut Vec<(String, f64)>) -> Outputs {
        let st = crate::stage!("outputs and reliability");
        let values = prep.node_values(x);
        let scalars: [f64; NV] = std::array::from_fn(|c| values[c].first().copied().unwrap_or(global[c]));
        let axis = self.v.scanner_axis;
        let params: Vec<Params> = (0..self.nodes.ids.len())
            .map(|v| {
                let a2 = self.nodes.normals[v][axis].powi(2);
                let sn = (scalars[SXY].powi(2) * (1.0 - a2) + scalars[SZ].powi(2) * a2).sqrt();
                // reported along `d` (FitNodes)
                let c = self.nodes.cos[v];
                [
                    values[M][v] / c,
                    values[T][v] / c,
                    sn,
                    values[RHO_S][v],
                    values[RHO_B][v],
                ]
            })
            .collect();
        // only the residuals unless the reliability outputs are wanted
        let rel = if reliability_wanted(self.o, &self.c) {
            reliability::assess(prep, x, global_psf(&scalars), axis)
        } else {
            log::debug!("reliability outputs not computed (not wanted, or an intermediate fit): residuals only");
            reliability::residuals_only(prep, x, global_psf(&scalars), axis)
        };
        let t = crate::done!(
            st,
            "psf ({:.3}, {:.3}), median thickness {:.3}",
            scalars[SXY],
            scalars[SZ],
            crate::util::median(&params.iter().map(|p: &Params| p[PT]).collect::<Vec<_>>())
        );
        timings.push(("reliability".to_string(), t));
        Outputs {
            params,
            residual: rel.residual,
            scalars,
            info: rel.info,
        }
    }
}

/// The field stage's variables: every field channel's node starts, then the
/// globals.
fn field_variables(prep: &Prepared, global: &[f64; NV], starts: &[[f64; 4]]) -> Vec<f64> {
    let mut x = Vec::with_capacity(prep.lay.fields.len() * starts.len() + prep.lay.globals.len());
    for &c in &prep.lay.fields {
        x.extend(starts.iter().map(|s| s[c]));
    }
    x.extend(prep.lay.globals.iter().map(|&c| global[c]));
    x
}

/// The PSF `(σ_xy, σ_z)` of a set of scalars.
fn global_psf(s: &[f64; NV]) -> [f64; 2] {
    [s[SXY], s[SZ]]
}

/// The PSF as standard deviations per array axis.
fn psf_per_axis([sxy, sz]: [f64; 2], axis: usize) -> [f64; 3] {
    let mut p = [sxy; 3];
    p[axis] = sz;
    p
}

/// The global model in the 1D parameter order (`σ` = the in-plane blur).
fn global_params(s: &[f64; NV]) -> Params {
    [s[M], s[T], s[SXY], s[RHO_S], s[RHO_B]]
}
