//! Model-driven segmentation refinement (extension).
//!
//! A cortical bone mapping fit locates the periosteal edge of every profile
//! at `x = m − t/2` from its surface node, independently of where the input
//! segmentation put the node. Refinement repeatedly moves the surface toward
//! that fitted edge with under-relaxation:
//!
//! ```text
//! v_i ← v_i + α (m_i − t_i/2) n_i,     0 < α ≤ 1
//! ```
//!
//! then recomputes normals, resamples the profiles and refits (warm-started,
//! with `m` shifted by the move). This is a damped fixed-point iteration
//! `v ← v + α (F(v) − v)` whose fixed point is a surface on which every
//! trusted fit puts the edge at the node (`m = t/2`): with `α = ½` the
//! remaining displacement roughly halves each iteration, and damping prevents
//! the oscillation that a full step can cause when the normals, and hence the
//! profiles, change between iterations. The output is the refined periosteal
//! surface and masks of the periosteal, endosteal and cortical regions.
//!
//! **Convergence by direction** (`history`). Each vertex keeps its last few
//! moves, as the surface made them. A vertex whose moves all point one way
//! (and add up to more than a small floor) is still moving, however slowly:
//! a slow drift is not convergence, so no threshold on the size of the moves
//! is used. One whose moves change sign is settling about a position (the
//! fits' scatter). Refinement has converged when a full solve, itself
//! converged, leaves no region of radius `region_radius` mostly still moving.
//! Where the moves decay steadily, the rest of the way is extrapolated
//! (Aitken's Δ²) instead of taken in dozens of shrinking moves
//! ([`RefineOptions::extrapolate`]). If for `stall_iterations` iterations
//! neither the displacement nor the number of vertices still moving reaches a
//! new low (and no region freezes), refinement stops as *stalled*, with a
//! diagnosis of the profiles that miss the cortex (`diagnosis`).
//!
//! **Inexact inner fits.** While the surface still moves, a fit only needs
//! the edges to a fraction of the next move: the global solve stops once its
//! steps change the edges by less than `edge_ratio` × the last displacement
//! (RMS), as an inexact Newton method stops its linear solves early. The
//! initial fit and the final one are full solves.
//!
//! **Cut ends** (`padding`). The image's faces that cut the bone are left as
//! they are: there the bone goes on beyond the image, its cap is not a
//! surface, and the level set treats the face as open
//! ([`crate::surface::levelset`]), so the cut end follows the bone's surface
//! next to it. The other faces are padded with excluded voxels, so the
//! surface can lie against the image's edge there without becoming a cap.
//!
//! **Scanner parameters.** The blur and the cortical density are held
//! through a refinement pass and re-fitted between passes, with
//! under-relaxation, until they settle (`scanner`).
//!
//! Two options change how the surface is carried between iterations:
//!
//! * **Level set** ([`RefineOptions::level_set`]): the surface is the zero
//!   level of a signed distance ([`crate::surface::levelset`]; Osher & Sethian
//!   1988); every iteration moves the level set and extracts a new mesh
//!   (`motion`), so the node spacing stays at the grid spacing and the
//!   surface cannot fold, however far it travels.
//! * **Regional convergence** ([`RefineOptions::freeze`]): regions whose nodes
//!   have stopped moving (in position and thickness) are frozen (`state`).
//!   They are no longer refitted, except near moving regions, where they are
//!   refitted as fixed values: boundary conditions for the regularisation.
//!   The verifying full solve covers the whole surface and unfreezes what
//!   still moves.
//!
//! Next to other structures ([`refine_segmentation_excluding`]), their
//! voxels are excluded: profile samples there get zero weight and the surface
//! is never moved into them.
//!
//! The whole procedure is ours; no published method is reproduced here.
//!
//! # References
//!
//! * S. Osher, J. A. Sethian, *Fronts propagating with curvature-dependent
//!   speed: algorithms based on Hamilton–Jacobi formulations*, Journal of
//!   Computational Physics 79(1):12–49, 1988.

mod diagnosis;
mod fill;
mod history;
mod motion;
mod options;
mod padding;
mod scanner;
mod state;

pub use crate::result::cortical_masks;
pub use diagnosis::trusted_fits;
pub use options::{FreezeOptions, IterationStats, RefineOptions, RefineResult, AXIAL_ENDS};
pub use scanner::ScannerState;

use std::time::Instant;

use ndarray::{Array3, ArrayView3};

use crate::error::Error;
use crate::fit::{fit_surface_constrained, FitConstraints};
use crate::model::T;
use crate::options::Options;
use crate::pipeline::{candidate_nodes, prepare_surface, with_threads};
use crate::result::{add_timing, region_masks, CbmResult};
use crate::surface::levelset::LevelSet;
use crate::surface::mesh::{Adjacency, Mesh};
use crate::util::{dot, norm, V3};
use crate::volume::Voxel;
use diagnosis::{max_regional_rms, stall_diagnosis};
use fill::harmonic_fill;
use motion::{displacements, locked_axes, move_level_set, move_vertices, Step};
use scanner::Shared;
use state::{Freeze, NodeState};

/// Refine the outer-surface segmentation `mask` of `image`.
pub fn refine_segmentation<T: Voxel, U: Voxel, V: Voxel>(
    image: ArrayView3<T>,
    mask: ArrayView3<U>,
    sub_mask: Option<ArrayView3<V>>,
    options: &Options,
    refine: &RefineOptions,
) -> Result<RefineResult, Error> {
    refine_segmentation_excluding(image, mask, sub_mask, None::<ArrayView3<u8>>, options, refine)
}

/// [`refine_segmentation`] next to other structures: profile samples in the
/// `exclude` voxels (e.g. other bones) get zero weight, and the surface is
/// never moved into them (a hard constraint: with `level_set` those voxels
/// are kept outside the surface, also at the start; otherwise a move into
/// one is shortened until it stays out).
pub fn refine_segmentation_excluding<T: Voxel, U: Voxel, V: Voxel, W: Voxel>(
    image: ArrayView3<T>,
    mask: ArrayView3<U>,
    sub_mask: Option<ArrayView3<V>>,
    exclude: Option<ArrayView3<W>>,
    options: &Options,
    refine: &RefineOptions,
) -> Result<RefineResult, Error> {
    let exclude: Option<Array3<bool>> = match exclude {
        Some(e) if e.dim() != image.dim() => {
            return Err(Error::ShapeMismatch(format!(
                "image {:?} vs exclude {:?}",
                image.dim(),
                e.dim()
            )))
        }
        Some(e) => Some(e.mapv(|v| v.to_f64() != 0.0)),
        None => None,
    };
    if image.dim() != mask.dim() {
        return Err(Error::ShapeMismatch(format!(
            "image {:?} vs mask {:?}",
            image.dim(),
            mask.dim()
        )));
    }
    if !(refine.relaxation > 0.0 && refine.relaxation <= 1.0) {
        return Err(Error::InvalidOption("relaxation must be in (0, 1]".into()));
    }
    if !(refine.scanner_relaxation > 0.0 && refine.scanner_relaxation <= 1.0) || refine.scanner_passes == 0 {
        return Err(Error::InvalidOption(
            "scanner_relaxation must be in (0, 1] and scanner_passes at least 1".into(),
        ));
    }
    // room around a bone the image is cropped close to (`padding`)
    let pad = padding::Padding::of(&mask, 2 * options.surface.grid_step.max(1) + 2, &refine.cut_faces);
    if !pad.is_none() {
        log::debug!("padding faces the bone is not cut by: {pad:?} voxels (no data, excluded)");
        let dim = image.dim();
        let sub = sub_mask.map(|s| pad.mask(&s));
        let padded_options = pad.options(options);
        let mut r = run(
            pad.image(&image).view(),
            pad.mask(&mask).view(),
            sub.as_ref().map(|s| s.view()),
            Some(pad.exclude(exclude.as_ref(), dim)),
            &padded_options,
            refine,
        )?;
        r.periosteal_mask = r.periosteal_mask.map(|a| pad.crop(a, dim));
        r.endosteal_mask = r.endosteal_mask.map(|a| pad.crop(a, dim));
        r.cortical_mask = r.cortical_mask.map(|a| pad.crop(a, dim));
        return Ok(r);
    }
    run(image, mask, sub_mask, exclude, options, refine)
}

/// The refinement itself, on the (padded) image.
fn run<T: Voxel, U: Voxel, V: Voxel>(
    image: ArrayView3<T>,
    mask: ArrayView3<U>,
    sub_mask: Option<ArrayView3<V>>,
    exclude: Option<Array3<bool>>,
    options: &Options,
    refine: &RefineOptions,
) -> Result<RefineResult, Error> {
    let inputs = Inputs {
        image,
        sub_mask,
        exclude: exclude.as_ref().map(|e| e.view()),
        options,
        refine,
    };
    log::info!(
        "refinement{}: image {:?}, method {}, level set {}, freezing {}, at most {} moves",
        if refine.label.is_empty() {
            String::new()
        } else {
            format!(" of {}", refine.label)
        },
        image.dim(),
        options.method.name(),
        refine.level_set,
        refine.freeze.is_some(),
        refine.max_iterations
    );
    log::debug!("options: {options:?}");
    log::debug!("refine options: {refine:?}");
    with_threads(options.threads, || {
        let mut r = Refinement::start(inputs, &mask)?;
        let end = loop {
            let (step, trusted) = r.displacements();
            let measured = r.measure(&step, &trusted);
            if let Some(end) = r.should_stop(&measured, &trusted) {
                if r.rescan()? {
                    continue;
                }
                break end;
            }
            r.move_surface(&step, &measured)?;
            r.refit(&measured)?;
        };
        r.finish(end)
    })?
}

/// What refinement works on.
#[derive(Clone, Copy)]
struct Inputs<'a, T: Voxel, V: Voxel> {
    image: ArrayView3<'a, T>,
    sub_mask: Option<ArrayView3<'a, V>>,
    exclude: Option<ArrayView3<'a, bool>>,
    options: &'a Options,
    refine: &'a RefineOptions,
}

/// Tolerances and step limits resolved from the options.
struct Limits {
    alpha: f64,
    tol: f64,
    region_radius: f64,
    max_move: f64,
}

impl Limits {
    /// Defaults: tolerance a tenth of the smallest voxel spacing, regions of
    /// a radius of 5 voxels, and a move capped at `α`
    /// times the longer sampling half-range (a fitted edge beyond the profile is
    /// not measured).
    fn new(options: &Options, refine: &RefineOptions) -> Self {
        let geom = &options.geometry;
        let max_spacing = geom.spacing.iter().cloned().fold(0.0, f64::max);
        let tol = refine.tolerance.unwrap_or(0.1 * geom.min_spacing());
        Limits {
            alpha: refine.relaxation,
            tol,
            region_radius: refine.region_radius.unwrap_or(5.0 * max_spacing),
            max_move: refine
                .max_step
                .unwrap_or(f64::INFINITY)
                .min(refine.relaxation * options.sampling.outside.max(options.sampling.inside)),
        }
    }
}

/// What a fit implies, measured before the surface moves.
struct Measured {
    stats: IterationStats,
    /// Inward displacement per vertex (capped), and the outward normals.
    s: Vec<f64>,
    outward: Vec<V3>,
    /// Both the whole-surface and the regional displacement are small.
    settled: bool,
}

/// Why refinement stopped.
struct End {
    converged: bool,
    stalled: bool,
    message: String,
}

/// Progress toward the best displacement, for stall detection.
struct Progress {
    best_rms: f64,
    best_moving: usize,
    best_still_moving: usize,
    since_best: usize,
}

/// A refinement in progress: the surface, the last fit, and the state
/// carried from fit to fit.
struct Refinement<'a, T: Voxel, V: Voxel> {
    inp: Inputs<'a, T, V>,
    lim: Limits,
    tag: String,
    t0: Instant,
    clock: Timings,
    // the surface
    mesh: Mesh,
    border: Vec<bool>,
    keep: Vec<bool>,
    adj: Adjacency,
    level_set: Option<LevelSet>,
    /// Same-vertex moves: axes locked at the caps, and pinned vertices.
    locked: Vec<[bool; 3]>,
    pinned: Vec<bool>,
    freeze: Option<Freeze>,
    state: NodeState,
    // the last fit
    result: CbmResult,
    last_full: bool,
    fit_kind: String,
    shared: Shared,
    /// The scanner parameters held in each pass so far.
    passes: Vec<ScannerState>,
    // progress
    moves: usize,
    progress: Progress,
    history: Vec<IterationStats>,
    surfaces: Vec<Mesh>,
}

impl<'a, T: Voxel, V: Voxel> Refinement<'a, T, V> {
    /// Extract the surface, set up the level set and freezing, and fit once.
    fn start<U: Voxel>(inp: Inputs<'a, T, V>, mask: &ArrayView3<U>) -> Result<Self, Error> {
        let (options, refine) = (inp.options, inp.refine);
        let t0 = Instant::now();
        let mut clock = Timings::default();
        let (mesh, border) = prepare_surface(mask, options);
        if mesh.vertices.is_empty() {
            return Err(Error::EmptyMask);
        }
        let keep = candidate_nodes(&mesh, &border, inp.sub_mask.as_ref(), options);
        clock.since("surface extraction", t0);
        let lim = Limits::new(options, refine);
        let geom = &options.geometry;
        let shape = inp.image.dim();
        let dims = [shape.0, shape.1, shape.2];
        let max_spacing = geom.spacing.iter().cloned().fold(0.0, f64::max);
        let locked = locked_axes(&mesh, geom, dims.map(|v| v as f64));
        let pinned = locked.iter().map(|l| l.iter().any(|&b| b)).collect();
        log::debug!(
            "surface: {} vertices, {} candidate nodes; small move {:.4}, regions of radius {:.3}, \
             relaxation {}, largest move {:.3}",
            mesh.vertices.len(),
            keep.iter().filter(|&&k| k).count(),
            lim.tol,
            lim.region_radius,
            lim.alpha,
            lim.max_move
        );
        // the level set is built at the first move (a refinement that ends
        // after its first fit never needs it)
        let level_set = None;
        let freeze = refine
            .freeze
            .as_ref()
            .map(|f| Freeze::new(f, options, lim.tol, max_spacing));
        let tag = if refine.label.is_empty() {
            "refine".to_string()
        } else {
            format!("refine {}", refine.label)
        };
        let tf = Instant::now();
        log::debug!("initial fit");
        let first = FitConstraints {
            exclude: inp.exclude,
            skip_reliability: true,
            ..FitConstraints::default()
        };
        let result = fit_surface_constrained(&inp.image, mesh.clone(), &keep, options, None, &first)?;
        clock.since("fits", tf);
        clock.add_fit(&result);
        let shared = Shared::new(&result, options, freeze.is_some());
        let surfaces = if refine.keep_history {
            vec![mesh.clone()]
        } else {
            Vec::new()
        };
        Ok(Refinement {
            inp,
            lim,
            tag,
            t0,
            clock,
            adj: mesh.adjacency(),
            state: NodeState::new(mesh.vertices.len()),
            mesh,
            border,
            keep,
            level_set,
            locked,
            pinned,
            freeze,
            result,
            last_full: true,
            fit_kind: "initial fit".to_string(),
            passes: vec![shared.scanner],
            shared,
            moves: 0,
            progress: Progress {
                best_rms: f64::INFINITY,
                best_moving: usize::MAX,
                best_still_moving: usize::MAX,
                since_best: 0,
            },
            history: Vec::new(),
            surfaces,
        })
    }

    /// The displacements the last fit implies for every vertex: trusted
    /// nodes toward their fitted edge, frozen and unfitted cap vertices not
    /// at all, the rest filled in from their neighbours. Updates freezing.
    fn displacements(&mut self) -> (Step, Vec<bool>) {
        let ts = Instant::now();
        let trusted = trusted_fits(&self.result, self.inp.options);
        let mut step = displacements(
            &self.result,
            &trusted,
            self.lim.alpha,
            self.inp.refine.max_step,
            &mut self.state,
        );
        if let (true, Some(fz)) = (self.last_full, &self.freeze) {
            fz.thaw_moved(&mut self.state, &step);
        }
        for v in 0..self.mesh.vertices.len() {
            let fixed_cap = self.inp.refine.level_set && self.border[v] && !step.fitted[v];
            if self.state.frozen[v] || fixed_cap {
                step.disp[v] = [0.0; 3];
                step.known[v] = true;
            }
        }
        harmonic_fill(&self.adj, &step.known, &mut step.disp);
        if let Some(fz) = &self.freeze {
            fz.update(&mut self.state, &self.mesh, &step);
        }
        self.clock.since("displacements", ts);
        (step, trusted)
    }

    /// How far the move would take the surface (RMS, maximum and regional,
    /// over the fitted nodes that are not held), and the fit's statistics.
    fn measure(&mut self, step: &Step, trusted: &[bool]) -> Measured {
        let ts = Instant::now();
        let nv = self.mesh.vertices.len();
        let (state, result) = (&self.state, &self.result);
        let moving_fitted: Vec<usize> = (0..nv).filter(|&v| step.fitted[v] && !state.held[v]).collect();
        let outward = self.mesh.vertex_normals();
        let max_move = self.lim.max_move;
        let mut s: Vec<f64> = (0..nv)
            .map(|v| (-dot(step.disp[v], outward[v])).clamp(-max_move, max_move))
            .collect();
        // each vertex's recent moves of the surface (as made, not as asked
        // for): which still move one way, and the rest of steadily decaying
        // runs (`history`)
        let floor = history::FLOOR * self.inp.options.geometry.min_spacing();
        let moving: Vec<bool> = self.state.moves.iter().map(|m| m.moving(floor)).collect();
        let radius = self.lim.region_radius;
        // a region is judged over all its fitted vertices: held (frozen)
        // ones have settled and count as not moving, so that a lone vertex
        // among them is not a region on its own
        let fitted: Vec<usize> = (0..nv).filter(|&v| step.fitted[v]).collect();
        let moving_free: Vec<bool> = (0..nv).map(|v| moving[v] && !state.held[v]).collect();
        let still = history::moving_in_regions(&self.mesh.vertices, &fitted, &moving_free, radius);
        if !still.is_empty() && log::log_enabled!(log::Level::Debug) {
            // where the surface still moves one way, and how far
            let g = &self.inp.options.geometry;
            let idx: Vec<[f64; 3]> = still.iter().map(|&v| g.to_index(self.mesh.vertices[v])).collect();
            let range = |a: usize| {
                idx.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), p| {
                    (l.min(p[a]), h.max(p[a]))
                })
            };
            let net: Vec<f64> = still
                .iter()
                .map(|&v| self.state.moves[v].net() / g.min_spacing())
                .collect();
            let out = net.iter().filter(|&&n| n < 0.0).count();
            // the farthest movers: voxel index and net move
            let mut order: Vec<usize> = (0..still.len()).collect();
            order.sort_by(|&a, &b| net[b].abs().total_cmp(&net[a].abs()));
            let top: Vec<String> = order
                .iter()
                .take(5)
                .map(|&i| format!("{:.0?} {:.2}", idx[i], net[i]))
                .collect();
            log::trace!("still moving farthest: {}", top.join("; "));
            if log::log_enabled!(log::Level::Trace) {
                // every vertex still moving: voxel index and its moves
                // (voxels, inward positive, oldest first)
                let sp = g.min_spacing();
                for (i, &v) in still.iter().enumerate() {
                    let w: Vec<String> = self.state.moves[v]
                        .window()
                        .iter()
                        .map(|d| format!("{:.3}", d / sp))
                        .collect();
                    log::trace!("still moving vertex {:.1?}: moves {}", idx[i], w.join(" "));
                }
            }
            log::debug!(
                "still moving: {} vertices, voxel index ranges {:.0?} {:.0?} {:.0?}; net move over the window                  {:.3}..{:.3} voxels ({out} outwards)",
                still.len(),
                range(0),
                range(1),
                range(2),
                net.iter().cloned().fold(f64::INFINITY, f64::min),
                net.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            );
        }
        let still_moving = still.len();
        if log::log_enabled!(log::Level::Debug) {
            // where the fits ask for the largest moves
            let g = &self.inp.options.geometry;
            let top = moving_fitted.iter().map(|&v| s[v].abs()).fold(0.0, f64::max);
            let big: Vec<usize> = moving_fitted
                .iter()
                .copied()
                .filter(|&v| s[v].abs() >= 0.5 * top && top > 0.0)
                .collect();
            if !big.is_empty() {
                let idx: Vec<[f64; 3]> = big.iter().map(|&v| g.to_index(self.mesh.vertices[v])).collect();
                let mut z: Vec<i64> = idx.iter().map(|p| p[0].round() as i64).collect();
                z.sort_unstable();
                z.dedup();
                let trusted_big = big.iter().filter(|&&v| !step.failed[v]).count();
                log::debug!(
                    "large moves (at least half the largest, {top:.3}): {} vertices ({trusted_big} trusted fits, {} outwards) on slices {z:?}, rows {:.0?}, columns {:.0?}",
                    big.len(),
                    big.iter().filter(|&&v| s[v] < 0.0).count(),
                    idx.iter().map(|p| p[1]).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(x), h.max(x))),
                    idx.iter().map(|p| p[2]).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(x), h.max(x)))
                );
            }
        }
        let mut extrapolated = 0;
        if self.inp.refine.extrapolate {
            let remaining: Vec<Option<f64>> = (0..nv)
                .map(|v| {
                    if moving[v] {
                        self.state.moves[v].remaining()
                    } else {
                        None
                    }
                })
                .collect();
            let jumps = history::jumps(
                &self.mesh.vertices,
                &moving_fitted,
                &moving,
                &remaining,
                &s,
                radius,
                max_move,
            );
            for v in 0..nv {
                if jumps[v] != 0.0 {
                    s[v] += jumps[v];
                    extrapolated += 1;
                }
            }
        }
        let state = &self.state;
        let level_set = self.inp.refine.level_set;
        let mag = |v: usize| if level_set { s[v].abs() } else { norm(step.disp[v]) };
        let m2: Vec<f64> = moving_fitted.iter().map(|&v| mag(v).powi(2)).collect();
        let rms = (m2.iter().sum::<f64>() / moving_fitted.len().max(1) as f64).sqrt();
        let maxd = moving_fitted.iter().map(|&v| mag(v)).fold(0.0, f64::max);
        let pts: Vec<V3> = moving_fitted.iter().map(|&v| self.mesh.vertices[v]).collect();
        let regional = max_regional_rms(&pts, &m2, self.lim.region_radius);
        let fit_moving: Vec<usize> = (0..result.n())
            .filter(|&k| !state.held[result.vertex_ids[k] as usize])
            .collect();
        let nm = fit_moving.len().max(1) as f64;
        let stats = IterationStats {
            rms_displacement: rms,
            max_displacement: maxd,
            mean_thickness: fit_moving.iter().map(|&k| result.params[k][T]).sum::<f64>() / nm,
            mean_residual: fit_moving.iter().map(|&k| result.residual[k]).sum::<f64>() / nm,
            nodes: self.keep.iter().filter(|&&k| k).count(),
            moving_nodes: (0..nv).filter(|&v| self.keep[v] && !state.frozen[v]).count(),
            full_fit: self.last_full,
            fit_converged: !result.info.budget_exhausted,
            untrusted: fit_moving.iter().filter(|&&k| !trusted[k]).count(),
            max_regional_rms: regional,
            fit_iterations: result.info.iterations,
            spectral: result.info.spectral,
            elapsed: self.t0.elapsed().as_secs_f64(),
            flipped_voxels: 0,
            mask_change: 0.0,
            still_moving,
            extrapolated,
        };
        self.clock.since("displacements", ts);
        self.report(&stats);
        self.history.push(stats);
        Measured {
            stats,
            s,
            outward,
            settled: still_moving == 0,
        }
    }

    /// One progress line about the last fit.
    fn report(&self, st: &IterationStats) {
        if !self.inp.refine.verbose && !log::log_enabled!(log::Level::Debug) {
            return;
        }
        let moving_note = if self.freeze.is_some() {
            format!(", {} of {} nodes moving", st.moving_nodes, st.nodes)
        } else {
            String::new()
        };
        let line = format!(
            "{}: {}: displacement RMS {:.3} max {:.3} regional {:.3}, {} vertices still moving one way \
             ({} extrapolated), mean thickness {:.3}, {} untrusted{moving_note}, {}, {:.1} s",
            self.tag,
            self.fit_kind,
            st.rms_displacement,
            st.max_displacement,
            st.max_regional_rms,
            st.still_moving,
            st.extrapolated,
            st.mean_thickness,
            st.untrusted,
            self.result.summary(),
            self.t0.elapsed().as_secs_f64()
        );
        log::debug!("{line}");
        if self.inp.refine.verbose {
            eprintln!("{line}");
        }
    }

    /// Converged (a full, converged fit that barely moves the surface), out
    /// of moves, or stalled (for `stall_iterations` fits since the last full
    /// fit no new low of the displacement, of the vertices still moving one
    /// way, or of the nodes not frozen, unless the surface is already settled
    /// and only awaits its verifying fit).
    fn should_stop(&mut self, m: &Measured, trusted: &[bool]) -> Option<End> {
        let (st, refine) = (&m.stats, self.inp.refine);
        let (rms, regional) = (st.rms_displacement, st.max_regional_rms);
        if self.last_full && st.fit_converged && m.settled {
            let message = format!(
                "converged: no region of the surface still moves one way (a full fit; last moves \
                 {rms:.3} RMS, at most {regional:.3} RMS in any region)"
            );
            return Some(End {
                converged: true,
                stalled: false,
                message,
            });
        }
        if self.moves >= refine.max_iterations {
            let message = format!(
                "not converged after {} moves: {} vertices still move one way (the last fit moves the \
                 surface by {rms:.3} RMS)",
                self.moves, st.still_moving
            );
            return Some(End {
                converged: false,
                stalled: false,
                message,
            });
        }
        let p = &mut self.progress;
        if self.last_full {
            // a full fit (the first, or a verifying one that found the
            // surface still moving): progress is measured from here
            *p = Progress {
                best_rms: rms,
                best_moving: st.moving_nodes,
                best_still_moving: st.still_moving,
                since_best: 0,
            };
        } else if rms < 0.95 * p.best_rms || st.moving_nodes < p.best_moving || st.still_moving < p.best_still_moving {
            p.best_rms = p.best_rms.min(rms);
            p.best_moving = p.best_moving.min(st.moving_nodes);
            p.best_still_moving = p.best_still_moving.min(st.still_moving);
            p.since_best = 0;
        } else {
            p.since_best += 1;
        }
        // at least a window of moves: the count of vertices still moving one
        // way cannot fall faster than the window turns over
        let patience = refine.stall_iterations.max(history::WINDOW);
        if refine.stall_iterations > 0 && !m.settled && p.since_best >= patience {
            let (held, window) = (&self.state.held, patience);
            let message = stall_diagnosis(
                &self.result,
                trusted,
                held,
                self.inp.options,
                rms,
                st.still_moving,
                window,
            );
            return Some(End {
                converged: false,
                stalled: true,
                message,
            });
        }
        None
    }

    /// Move the surface: the level set (and a new mesh, with the per-node
    /// state carried over), or the same vertices (then lightly smoothed).
    fn move_surface(&mut self, step: &Step, m: &Measured) -> Result<(), Error> {
        let tm = Instant::now();
        let options = self.inp.options;
        let mv = crate::stage!("move");
        // the level set's band: this move's largest displacement and a margin
        // of grid steps (`LevelSet::set_band`)
        let max_spacing = options.geometry.spacing.iter().cloned().fold(0.0, f64::max);
        let band =
            m.s.iter().fold(0.0f64, |a, &v| a.max(v.abs())) + band_margin(options.surface.grid_step) * max_spacing;
        if self.inp.refine.level_set && self.level_set.is_none() {
            let tl = Instant::now();
            let (d0, d1, d2) = self.inp.image.dim();
            let s = crate::stage!("level set: initialisation");
            let ls = initial_level_set(
                &self.mesh,
                &self.border,
                [d0, d1, d2],
                band,
                self.lim.max_move,
                self.inp.exclude.as_ref(),
                options,
            );
            crate::done!(s, "band {band:.3}");
            self.level_set = Some(ls);
            self.clock.since("level set: initialisation", tl);
        } else if let Some(ls) = self.level_set.as_mut() {
            let tb = Instant::now();
            ls.set_band(&self.mesh, &self.border, band);
            self.clock.since("level set: band", tb);
        }
        if let Some(ls) = self.level_set.as_mut() {
            let mut stages = Vec::new();
            // φ at the vertices before the move (not exactly 0: the level set
            // is sampled between voxels and re-distanced to facets)
            let phi_before: Vec<f64> = self.mesh.vertices.iter().map(|&p| ls.at(p)).collect();
            let (e, map, flipped) = move_level_set(
                ls,
                &self.mesh,
                &m.outward,
                &m.s,
                &self.border,
                self.inp.exclude.as_ref(),
                &mut stages,
            );
            let g = &options.geometry;
            let voxel = g.spacing.iter().product::<f64>();
            let change = flipped as f64 * voxel / (self.mesh.area().max(f64::MIN_POSITIVE) * g.min_spacing());
            if let Some(h) = self.history.last_mut() {
                h.flipped_voxels = flipped;
                h.mask_change = change;
            }
            log::debug!(
                "{}: move {}: {flipped} voxels changed side, mask change {change:.3} voxels",
                self.tag,
                self.moves + 1
            );
            for (name, t) in stages {
                add_timing(&mut self.clock.0, name, t);
            }
            if e.mesh.vertices.is_empty() {
                return Err(Error::EmptyMask);
            }
            // how far the surface moved at each old vertex: the change of φ
            // there (inward positive; the same point before and after, so the
            // sampling's and the faceting's offsets cancel), which each new
            // vertex takes from its old vertex
            let moved: Vec<f64> = self
                .mesh
                .vertices
                .iter()
                .zip(&phi_before)
                .map(|(&p, &b)| ls.at(p) - b)
                .collect();
            self.state = self.state.remap(&map);
            for (i, &(j, _)) in map.iter().enumerate() {
                self.state.moves[i].push(moved[j]);
            }
            self.mesh = e.mesh;
            self.border = e.border;
            self.adj = self.mesh.adjacency();
            self.keep = candidate_nodes(&self.mesh, &self.border, self.inp.sub_mask.as_ref(), options);
        } else {
            let before = self.mesh.vertices.clone();
            move_vertices(
                &mut self.mesh,
                &step.disp,
                &self.locked,
                self.inp.exclude.as_ref(),
                &options.geometry,
            );
            let iterations = self.inp.refine.smoothing_iterations;
            if iterations > 0 {
                let pinned: Vec<bool> = (0..self.pinned.len())
                    .map(|v| self.pinned[v] || self.state.frozen[v])
                    .collect();
                let s = &options.surface;
                self.mesh
                    .taubin_smooth(iterations, s.taubin_lambda, s.taubin_passband, Some(&pinned));
            }
            // how far each vertex moved, smoothing included, along its inward normal
            for (v, mv) in self.state.moves.iter_mut().enumerate() {
                let d = crate::util::sub(self.mesh.vertices[v], before[v]);
                mv.push(-dot(d, m.outward[v]));
            }
        }
        self.clock.since("moves", tm);
        self.moves += 1;
        crate::done!(
            mv,
            "move {}: {} vertices, {} frozen",
            self.moves,
            self.mesh.vertices.len(),
            self.state.frozen.iter().filter(|&&f| f).count()
        );
        if self.inp.refine.keep_history {
            self.surfaces.push(self.mesh.clone());
        }
        Ok(())
    }

    /// Refit: a full solve of the whole surface to verify an apparently
    /// converged surface, otherwise an inexact solve of the moving nodes (and
    /// of the frozen ones next to them, held fixed).
    fn refit(&mut self, m: &Measured) -> Result<(), Error> {
        let refine = self.inp.refine;
        let nv = self.mesh.vertices.len();
        let keep = &self.keep;
        let any_moving = (0..nv).any(|v| keep[v] && !self.state.frozen[v]);
        let full = m.settled || !any_moving || refine.edge_ratio <= 0.0 && self.freeze.is_none();
        let fit_mask: Vec<bool> = match (full, &self.freeze) {
            (false, Some(fz)) => {
                self.state.held = fz.held_nodes(&self.state, &self.mesh, keep);
                (0..nv)
                    .map(|v| keep[v] && (!self.state.frozen[v] || self.state.held[v]))
                    .collect()
            }
            _ => {
                self.state.held = vec![false; nv];
                keep.clone()
            }
        };
        let held = (!full && self.freeze.is_some()).then_some(self.state.held.as_slice());
        let edge_tol = refine.edge_ratio * m.stats.rms_displacement;
        log::debug!(
            "refit: {} fit of {} nodes ({} held){}",
            if full { "full" } else { "inexact" },
            fit_mask.iter().filter(|&&f| f).count(),
            held.map_or(0, |h| h.iter().filter(|&&b| b).count()),
            if full {
                String::new()
            } else {
                format!(", edge tolerance {edge_tol:.4}")
            }
        );
        let constraints = self.shared.constraints(self.inp.exclude, full, held, edge_tol);
        let tf = Instant::now();
        let warm = Some(self.state.warm.as_slice());
        self.result = fit_surface_constrained(
            &self.inp.image,
            self.mesh.clone(),
            &fit_mask,
            self.inp.options,
            warm,
            &constraints,
        )?;
        self.clock.since("fits", tf);
        self.clock.add_fit(&self.result);
        self.shared.update(&self.result);
        // a full fit covers every candidate node with nothing held; the fit
        // may still drop a few (no valid sampling direction), which must not
        // keep it from counting as full
        self.last_full = full;
        self.fit_kind = format!(
            "iteration {}/{}{}",
            self.moves,
            refine.max_iterations,
            if full { " (full fit)" } else { "" }
        );
        Ok(())
    }

    /// Between passes: re-fit the scanner parameters on the refined surface
    /// and relax the held ones toward them (`scanner`). Returns whether
    /// another pass follows (they changed by more than the tolerance, and
    /// passes and moves remain), after a full fit with the new values.
    fn rescan(&mut self) -> Result<bool, Error> {
        let refine = self.inp.refine;
        if self.passes.len() >= refine.scanner_passes || self.moves >= refine.max_iterations {
            return Ok(false);
        }
        let tf = Instant::now();
        let constraints = self.shared.rescan_constraints(self.inp.exclude);
        let warm = Some(self.state.warm.as_slice());
        let (image, options) = (&self.inp.image, self.inp.options);
        let fit = fit_surface_constrained(image, self.mesh.clone(), &self.keep, options, warm, &constraints)?;
        self.clock.since("fits", tf);
        self.clock.add_fit(&fit);
        let before = self.shared.scanner;
        let change = self.shared.relax(&fit, refine.scanner_relaxation);
        let line = format!(
            "{}: scanner re-fit after pass {}: {:?} -> {:?} (re-fit changed by {:.1}%, tolerance {:.1}%)",
            self.tag,
            self.passes.len(),
            before,
            self.shared.scanner,
            100.0 * change,
            100.0 * refine.scanner_tolerance
        );
        log::debug!("{line}");
        if refine.verbose {
            eprintln!("{line}");
        }
        if change <= refine.scanner_tolerance {
            self.shared.scanner = before;
            return Ok(false);
        }
        self.passes.push(self.shared.scanner);
        self.full_fit()?;
        self.progress = Progress {
            best_rms: f64::INFINITY,
            best_moving: usize::MAX,
            best_still_moving: usize::MAX,
            since_best: 0,
        };
        Ok(true)
    }

    /// A full fit of the whole surface with the held scanner parameters.
    fn full_fit(&mut self) -> Result<(), Error> {
        let tf = Instant::now();
        self.state.held = vec![false; self.mesh.vertices.len()];
        let constraints = self.shared.constraints(self.inp.exclude, true, None, 0.0);
        let warm = Some(self.state.warm.as_slice());
        let (image, options) = (&self.inp.image, self.inp.options);
        self.result = fit_surface_constrained(image, self.mesh.clone(), &self.keep, options, warm, &constraints)?;
        self.clock.since("fits", tf);
        self.clock.add_fit(&self.result);
        self.shared.update(&self.result);
        self.last_full = true;
        self.fit_kind = format!("pass {}: full fit", self.passes.len());
        Ok(())
    }

    /// A fit of the whole surface with nothing held, for the outputs: after
    /// a last fit that covered only part of it, or to compute the volumetric
    /// model's reliability outputs, which the intermediate fits skip.
    fn output_fit(&mut self) -> Result<(), Error> {
        let tf = Instant::now();
        let constraints = FitConstraints {
            skip_reliability: false,
            ..self.shared.constraints(self.inp.exclude, true, None, 0.0)
        };
        let warm = Some(self.state.warm.as_slice());
        let (image, options) = (&self.inp.image, self.inp.options);
        self.result = fit_surface_constrained(image, self.mesh.clone(), &self.keep, options, warm, &constraints)?;
        self.clock.since("fits", tf);
        self.clock.add_fit(&self.result);
        let t = self.t0.elapsed().as_secs_f64();
        let line = format!(
            "{}: output fit on the whole surface, {}, {t:.1} s",
            self.tag,
            self.result.summary()
        );
        log::debug!("{line}");
        if self.inp.refine.verbose {
            eprintln!("{line}");
        }
        Ok(())
    }

    /// The outputs: a fit of the whole surface if the last fit covered only
    /// part of it or (volumetric model) skipped the reliability outputs; the
    /// fitted surfaces and their masks; and the timings.
    fn finish(mut self, end: End) -> Result<RefineResult, Error> {
        let (options, tag) = (self.inp.options, self.tag.clone());
        let volumetric = matches!(options.method, crate::options::Method::Volumetric(_));
        if volumetric && options.reliability || !self.last_full && self.freeze.is_some() {
            self.output_fit()?;
        }
        let periosteal = self.result.surface.clone();
        let endosteal = self.result.displaced_surface(1.0);
        let [periosteal_mask, endosteal_mask, cortical_mask] = if self.inp.refine.masks {
            let tk = Instant::now();
            let st = crate::stage!("masks");
            let shape = self.inp.image.dim();
            let [p, e, c] = region_masks(&periosteal, &endosteal, shape, &options.geometry);
            self.clock.since("masks", tk);
            if log::log_enabled!(log::Level::Debug) {
                let count = |m: &Array3<bool>| m.iter().filter(|&&b| b).count();
                crate::done!(st, "{} periosteal, {} cortical voxels", count(&p), count(&c));
            }
            [Some(p), Some(e), Some(c)]
        } else {
            log::debug!("masks not computed (not wanted)");
            [None, None, None]
        };
        add_timing(&mut self.clock.0, "total", self.t0.elapsed().as_secs_f64());
        let level = if end.converged {
            log::Level::Info
        } else {
            log::Level::Warn
        };
        log::log!(level, "{tag}: {} ({} moves)", end.message, self.moves);
        log::debug!("{tag}: time: {}", self.clock.summary(self.t0));
        if self.inp.refine.verbose {
            eprintln!("{tag}: {}", end.message);
            eprintln!("{tag}: time: {}", self.clock.summary(self.t0));
        }
        Ok(RefineResult {
            result: self.result,
            periosteal,
            endosteal,
            periosteal_mask,
            endosteal_mask,
            cortical_mask,
            history: self.history,
            surfaces: self.surfaces,
            converged: end.converged,
            stalled: end.stalled,
            message: end.message,
            scanner: self.passes,
            timings: self.clock.0,
        })
    }
}

/// Voxels of margin around the level set's box beyond the largest moves.
const LEVEL_SET_MARGIN: f64 = 3.0;

/// Voxels of margin in the level set's band beyond a move's largest
/// displacement: the extraction reads `φ` at the corners of the cells the
/// surface crosses, within `√3` extraction-grid steps (`grid_step` voxels
/// each) of it, and one voxel more for the distances' rounding.
fn band_margin(grid_step: usize) -> f64 {
    3f64.sqrt() * grid_step as f64 + 1.0
}

/// The level set of the starting surface, over the image grid within reach
/// of the profiles and of the largest moves allowed (exact within `band`);
/// `exclude` voxels kept outside.
fn initial_level_set(
    mesh: &Mesh,
    cap: &[bool],
    dims: [usize; 3],
    band: f64,
    max_move: f64,
    exclude: Option<&ArrayView3<bool>>,
    options: &Options,
) -> LevelSet {
    let max_spacing = options.geometry.spacing.iter().cloned().fold(0.0, f64::max);
    let margin = options.sampling.outside + options.sampling.inside + max_move + LEVEL_SET_MARGIN * max_spacing;
    let mut ls = LevelSet::from_mesh(
        mesh,
        cap,
        dims,
        &options.geometry,
        margin,
        band,
        options.surface.grid_step,
    );
    if let Some(e) = exclude {
        let mut changed = Array3::from_elem(ls.phi.dim(), false);
        ls.forbid(e, &mut changed);
    }
    ls
}

/// Wall time per stage of a refinement.
#[derive(Default)]
struct Timings(Vec<(String, f64)>);

impl Timings {
    fn since(&mut self, name: &str, t: Instant) {
        add_timing(&mut self.0, name, t.elapsed().as_secs_f64());
    }
    fn add_fit(&mut self, r: &CbmResult) {
        for (n, t) in &r.info.timings {
            add_timing(&mut self.0, &format!("fit: {n}"), *t);
        }
    }
    /// The stages with their share of the total since `t0`.
    fn summary(&self, t0: Instant) -> String {
        let total = t0.elapsed().as_secs_f64().max(1e-9);
        let parts: Vec<String> = self
            .0
            .iter()
            .filter(|(n, _)| n != "total")
            .map(|(n, t)| format!("{n} {t:.1} s ({:.0}%)", 100.0 * t / total))
            .collect();
        parts.join(", ")
    }
}
