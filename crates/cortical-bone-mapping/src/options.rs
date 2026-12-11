//! All options of the pipeline, the methods, the published parameters
//! (Table 1 of Neeteson & Boyd 2025) and the presets for each site and
//! scanner.

use crate::error::Error;
use crate::fit::profiles::NormalConstraint;
use crate::fit::psf::PsfModel;
use crate::model::{Params, NPARAM, SIGMA, T};
use crate::operators::{CurvatureMeasure, CurvatureMode, Distance};
use crate::volume::Geometry;

/// Surface extraction and smoothing.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceOptions {
    /// Gaussian blur of the mask before extraction (voxels; 0 = none).
    pub mask_smoothing: f64,
    pub taubin_iterations: usize,
    /// Taubin pass-band `k_pb` (`1/λ + 1/μ = k_pb`).
    pub taubin_passband: f64,
    pub taubin_lambda: f64,
    /// Skip nodes on caps where the mask touches the image edge.
    pub exclude_border: bool,
    /// Extract the surface on every `grid_step`-th voxel of the image grid
    /// (1 = every voxel): nodes about `grid_step` voxels apart, about
    /// `grid_step²` times fewer of them. The surface is then the zero level
    /// of the mask's exact signed distance, sampled on that coarser grid, so
    /// its vertices keep sub-voxel positions. The data are still every voxel.
    /// Not combined with `mask_smoothing`.
    pub grid_step: usize,
}

impl Default for SurfaceOptions {
    fn default() -> Self {
        SurfaceOptions {
            mask_smoothing: 0.0,
            taubin_iterations: 100,
            taubin_passband: 0.1,
            taubin_lambda: 0.5,
            exclude_border: true,
            grid_step: 1,
        }
    }
}

/// Profile sampling.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingOptions {
    /// Distance sampled outside the surface (physical units).
    pub outside: f64,
    /// Distance sampled inside the surface.
    pub inside: f64,
    /// Sample spacing; `None` = the smallest voxel spacing.
    pub resolution: Option<f64>,
    /// 1D Gaussian smoothing of each profile (standard deviation in samples).
    /// Not applied with the spectral profile model, whose covariance models
    /// the noise's correlation (smoothing would distort the spectrum it
    /// estimates).
    pub smoothing: f64,
    pub normal_constraint: NormalConstraint,
    /// Limit each profile's inside part to half the object's width along
    /// its normal (the distance to where the line leaves the region enclosed
    /// by the surface), but not below one voxel. Samples beyond get zero
    /// weight. At thin tips and plates the profile then stops at the
    /// object's middle instead of running out through the far side, where
    /// the model's trabecular plateau does not exist (extension).
    pub half_width_inside: bool,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        SamplingOptions {
            outside: 2.0,
            inside: 4.0,
            resolution: None,
            smoothing: 0.0,
            normal_constraint: NormalConstraint::None,
            half_width_inside: false,
        }
    }
}

/// How the blur `σ` is treated.
#[derive(Clone, Debug, PartialEq)]
pub enum SigmaMode {
    /// Fitted per node (Neeteson & Boyd).
    Free,
    /// Fixed to one value everywhere.
    Fixed(f64),
    /// Fixed per node from a known Gaussian PSF (standard deviations per axis).
    Psf([f64; 3]),
    /// Estimate the PSF from a first local fit with `σ` free (nodes with
    /// `t ≥ min_ratio · σ`), then fit with `σ` fixed from it (Treece-style).
    EstimatePsf { model: PsfModel, min_ratio: f64 },
}

/// How the (fixed, not fitted) cortical density `ρc` is chosen.
#[derive(Clone, Debug, PartialEq)]
pub enum RhoCMode {
    /// [`ModelOptions::rho_c`] as given (e.g. the mineralised tissue density
    /// of a density-calibrated scanner).
    Fixed,
    /// One value for all nodes, estimated from the data as the cortical
    /// plateau level where the cortex is thick enough to have one: local fits
    /// (σ free), then for nodes whose fitted cortex has samples farther than
    /// 2σ from both edges (at least 3), the median of those samples; `ρc` is
    /// the median over such nodes. Starts from the 90th percentile of the
    /// profile maxima and is iterated twice. Profile maxima alone are biased
    /// up by noise, and down by blur and profile smoothing on a thin cortex.
    Estimate,
    /// One value per node: the maximum of its (smoothed) profile, as the
    /// original Python implementation does when no density is given. A thin
    /// or blurred cortex never reaches the tissue density, so this trades
    /// the model's partial-volume correction for robustness to density
    /// variation.
    ProfileMax,
}

/// The profile model: fixed cortical density, residual weighting, initial
/// guesses and bounds for `[m, t, σ, ρs, ρb]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelOptions {
    pub rho_c: f64,
    pub rho_c_mode: RhoCMode,
    /// `γ0`: weight of residuals at the surface node relative to the inner end.
    pub residual_boost: f64,
    pub init: Params,
    pub lower: Params,
    pub upper: Params,
    pub sigma: SigmaMode,
    /// Global methods: which of `[m, t, σ, ρs, ρb]` take one value for the
    /// whole surface; the others are fields (per node, regularised in the
    /// regularised method). Neeteson & Boyd: `ρs`, `ρb` global. Per-node
    /// densities (all `false`) are needed where the trabecular density
    /// varies over the bone, e.g. dense epiphyses and fatty diaphyseal
    /// marrow in a clinical CT (extension).
    pub global: [bool; NPARAM],
    /// Weight of the smoothing of density fields relative to that of `m`
    /// and `t` (regularised method).
    pub density_smoothing: f64,
    /// The data term of the global methods (regularised, multigrid): the
    /// step model's least squares, or the spectral texture model's
    /// likelihood (extension; [`crate::fit::spectral`]).
    pub profile: ProfileModel,
}

/// The data term of the global methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ProfileModel {
    /// The blurred three-level step with white noise: weighted least squares
    /// (Treece et al. 2010; Neeteson & Boyd 2025).
    #[default]
    Step,
    /// The step as the mean, the trabecular zone's variation about it (an
    /// AR(2): an oscillation, a slowly wandering density, or both) and the
    /// scanner's correlated noise (an AR(2)) as its covariance: the
    /// Gaussian negative log-likelihood ([`crate::fit::spectral`]).
    Spectral {
        /// Where the texture is estimated: one for the scan, or one per node.
        texture: TextureScope,
        /// Model cortical pores: each cortical sample bone or pore, a hidden
        /// Markov chain whose pores are deep, one-sided dips
        /// ([`crate::fit::spectral::Pores`]). For a porous cortex (HR-pQCT
        /// radius and tibia), where otherwise the fit ends the cortex at the
        /// first large pore.
        pores: bool,
    },
}

/// Where the spectral model's texture is estimated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TextureScope {
    /// One texture for the whole scan.
    #[default]
    Scan,
    /// One per node, pooled over its neighbours within the regularisation's
    /// reach (`reg_sigma`, or the multigrid's finest spacing).
    Node,
}

impl Default for ModelOptions {
    fn default() -> Self {
        // Initial guesses and bounds follow Table 1 of Neeteson & Boyd (2025).
        ModelOptions {
            rho_c: 1000.0,
            rho_c_mode: RhoCMode::Fixed,
            residual_boost: 10.0,
            init: [0.0, 1.0, 0.1, 0.0, 0.0],
            lower: [-3.0, 0.0607, 0.01, -200.0, -200.0],
            upper: [6.0, 12.0, 2.0, 400.0, 400.0],
            sigma: SigmaMode::Free,
            global: [false, false, false, true, true],
            density_smoothing: 1.0,
            profile: ProfileModel::Step,
        }
    }
}

/// Stopping criteria shared by the local and global solvers. All are
/// dimensionless and do not depend on the number of nodes, the units of
/// lengths or of image values (nor their zero); see
/// [`fit::global`](crate::fit::global) and [`fit::local`](crate::fit::local).
#[derive(Clone, Debug, PartialEq)]
pub struct SolverOptions {
    pub max_iterations: usize,
    /// Relative cost decrease of an accepted step that ends a local
    /// (per-profile) fit.
    pub ftol: f64,
    /// Largest scaled gradient (the cosine between a variable's Jacobian
    /// column and its residuals) at convergence.
    pub gtol: f64,
    /// Smallest step, as the largest change of the predictions it makes, in
    /// units of the noise (the RMS residual).
    pub xtol: f64,
    pub cg_max_iterations: usize,
    pub cg_tolerance: f64,
    /// The loosest relative residual of a global solve's linear solves (the
    /// cap of the inexact-Newton forcing term `min(cg_forcing, √g)`).
    pub cg_forcing: f64,
    /// CG iterations allowed over one global solve (bounds the work on a
    /// badly posed problem; the fit is then flagged in
    /// [`FitInfo::budget_exhausted`](crate::result::FitInfo::budget_exhausted)).
    pub cg_max_total: usize,
    /// Print the state of the global (multigrid / regularised) solver to
    /// stderr every this many iterations; 0 = never.
    pub progress_every: usize,
}

impl Default for SolverOptions {
    fn default() -> Self {
        SolverOptions {
            max_iterations: 100,
            ftol: 1e-8,
            gtol: 1e-8,
            xtol: 1e-3,
            cg_max_iterations: 200,
            cg_tolerance: 1e-3,
            cg_forcing: 0.1,
            cg_max_total: 2000,
            progress_every: 1,
        }
    }
}

/// Curvature penalty on the fitted surfaces (extension).
#[derive(Clone, Debug, PartialEq)]
pub struct CurvatureOptions {
    pub mode: CurvatureMode,
    /// The curvature the absolute mode measures (the change mode always
    /// measures mean curvature).
    pub measure: CurvatureMeasure,
    /// Weight `μ` (dimensionless, like `λ`).
    pub weight: f64,
    /// Weight of the endosteal surface, if different (`None` = `weight`):
    /// the endosteal edge, a transition into trabecular bone, is noisier.
    pub endosteal_weight: Option<f64>,
    /// Length scale `ℓ` that makes curvature dimensionless; `None` = the
    /// globally fitted thickness `t0`.
    pub length: Option<f64>,
    /// Penalise the periosteal and/or endosteal surface.
    pub periosteal: bool,
    pub endosteal: bool,
    /// Scale at which curvature is measured ([`LaplacianScale`]).
    pub scale: LaplacianScale,
    /// Neighbours for the Gaussian Laplacian.
    pub neighbours: usize,
}

impl Default for CurvatureOptions {
    fn default() -> Self {
        CurvatureOptions {
            mode: CurvatureMode::Change,
            measure: CurvatureMeasure::Mean,
            weight: 1.0,
            endosteal_weight: None,
            length: None,
            periosteal: true,
            endosteal: true,
            scale: LaplacianScale::NodeSpacing(4.0),
            neighbours: 64,
        }
    }
}

/// The surface Laplacian of a curvature penalty, i.e. the scale at which the
/// curvature is measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LaplacianScale {
    /// The cotangent mesh Laplacian: curvature at mesh resolution (the
    /// Gauss–Newton systems are stiffer and need many more CG iterations).
    Cotangent,
    /// A Gaussian point-cloud Laplacian at this physical scale `σ_c`.
    Physical(f64),
    /// A Gaussian point-cloud Laplacian at this multiple of the mean node
    /// spacing (edge length): the default, 4, is about 0.25 mm at HR-pQCT
    /// resolution and 2.6 mm on 0.65 mm clinical CT. A scale fixed in
    /// millimetres is finer than the nodes on clinical CT, where it measures
    /// the leftover staircase of the starting surface rather than its shape.
    NodeSpacing(f64),
}

impl LaplacianScale {
    /// The physical scale for a mesh with mean edge length `spacing`
    /// (`None`: the cotangent Laplacian).
    pub fn sigma(&self, spacing: f64) -> Option<f64> {
        match *self {
            LaplacianScale::Cotangent => None,
            LaplacianScale::Physical(s) => Some(s),
            LaplacianScale::NodeSpacing(f) => Some(f * spacing),
        }
    }
}

/// How the volumetric model treats the blur along the scanner axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AxialBlur {
    /// Fitted, as a second global parameter.
    Fit,
    /// Equal to the in-plane blur (an isotropic PSF; HR-pQCT, or a short
    /// shaft whose normals are all nearly in-plane, where `σ_z` is not
    /// determined).
    Tied,
    /// Fixed to this value (physical units).
    Fixed(f64),
}

/// Options of the volumetric model ([`Method::Volumetric`]; extension).
#[derive(Clone, Debug, PartialEq)]
pub struct VolumetricOptions {
    /// The scanner axis (array axis) along which the PSF has `σ_z`.
    pub scanner_axis: usize,
    /// Fix the in-plane blur `σ_xy` (physical units); `None` = fitted.
    pub sigma_xy: Option<f64>,
    pub sigma_z: AxialBlur,
    /// Smoothing of the density fields: weight `λ` (`κ = λ/N`; 0 = none),
    /// Gaussian `σ_reg`, neighbours (`None` = every node within the
    /// cut-off), and neighbour cut-off (× `σ_reg`).
    pub lambda: f64,
    pub sigma: f64,
    pub neighbours: Option<usize>,
    pub cutoff: f64,
    /// One global `ρs` and `ρb` instead of fields.
    pub global_densities: bool,
    /// Weight `λ` of the spatial smoothing of the edge fields `m` and `t`
    /// (the regularised method's penalty, with the same operator and
    /// weighting, `λ ρc² / (N t0²)`; default 1, as Table 1 of Neeteson &
    /// Boyd 2025). With it the refinement of the knee CT converges, where the
    /// curvature penalty alone let the surface sink into marrow.
    pub edge_lambda: f64,
    /// One global soft-tissue density `ρs`, with `ρb` a field. Soft tissue
    /// varies less than marrow, and a global `ρs` keeps a node whose band
    /// lies inside the bone from explaining bone outside its surface as soft
    /// tissue (which lets the surface sink).
    pub global_soft_tissue: bool,
    /// Curvature penalty on the fitted surfaces (on `m`, `t`), beside the
    /// edge smoothing: by default the change mode at weight 0.3, which with
    /// the edge smoothing gave the most precise thickness on the noisy
    /// cylinder phantom and converged on the knee CT.
    pub curvature: Option<CurvatureOptions>,
    /// Use every `voxel_stride`-th voxel along each axis (1 = all).
    pub voxel_stride: usize,
    /// Extend each node's band along its normal until it has crossed a bone
    /// edge, up to this multiple of the sampling range (`None`: the sampling
    /// range everywhere; see `fit::volumetric::reach`).
    pub adaptive_band: Option<f64>,
    /// Start every node from its own 1D (local) fit, and the PSF from those
    /// fits' blur, instead of from one model of all band voxels
    /// (`fit::volumetric::start`).
    pub init_from_local: bool,
}

impl Default for VolumetricOptions {
    fn default() -> Self {
        VolumetricOptions {
            scanner_axis: 0,
            sigma_xy: None,
            sigma_z: AxialBlur::Fit,
            lambda: 1.0,
            sigma: 1.9424,
            neighbours: Some(500),
            cutoff: 3.0,
            global_densities: false,
            edge_lambda: 1.0,
            global_soft_tissue: false,
            curvature: Some(CurvatureOptions {
                weight: 0.3,
                ..CurvatureOptions::default()
            }),
            voxel_stride: 1,
            adaptive_band: None,
            init_from_local: false,
        }
    }
}

/// The model-fitting method.
#[derive(Clone, Debug, PartialEq)]
pub enum Method {
    /// Independent fit at every node (Treece et al.; "local" method).
    Local,
    /// `m, t, σ` on control points at decreasing spacings, interpolated to
    /// the nodes (Neeteson & Boyd 2025).
    Multigrid {
        /// Control point spacings (physical units), coarse to fine.
        spacings: Vec<f64>,
        neighbours: usize,
        seed: u64,
    },
    /// `m, t, σ` per node with spatial regularisation (Neeteson & Boyd
    /// 2025), optionally with a curvature penalty.
    Regularized {
        /// Regularisation coefficient `λ` (0 disables the smoothing term).
        lambda: f64,
        /// Regularisation Gaussian `σ_reg` (physical units).
        sigma: f64,
        /// The nearest nodes each node's smoothing averages over; `None` =
        /// every node within `cutoff · σ_reg`, so that `σ_reg` sets the
        /// reach at any node spacing.
        neighbours: Option<usize>,
        /// Neighbours farther than `cutoff · σ_reg` are dropped (∞ = plain kNN).
        cutoff: f64,
        /// Start from the local fit instead of the global fit.
        init_from_local: bool,
        curvature: Option<CurvatureOptions>,
        /// How far the smoothing of `m` measures the fitted surface's
        /// position rather than its offset from the input surface, in
        /// `[0, 1]` (ours; [`crate::fit::regularized`]): 0 is the paper's
        /// penalty; above 0 the input surface's own bumps and dents are
        /// penalised too, so a refinement converges to one balance of data and
        /// smoothness rather than moving on wherever the data pull. Default
        /// 0; 0.3 in the HR-pQCT presets (1 over-smoothed real bone shape on
        /// the standard sites; 0.1 left a few vertices creeping).
        absolute: f64,
    },
    /// The volumetric model: the profile model evaluated at every voxel of a
    /// band around the surface, with a global PSF, a curvature penalty on
    /// `m`, `t` and spatial smoothing of the density fields (extension).
    Volumetric(VolumetricOptions),
}

impl Method {
    /// The multigrid preset of Table 1 of Neeteson & Boyd (2025) for the radius
    /// and tibia: control-point spacings of 128, 64, 32 and 16 voxels of 60.7 µm,
    /// each node interpolating its 5 nearest control points.
    pub fn multigrid() -> Self {
        // Table 1 of Neeteson & Boyd (2025), radius & tibia: 128, 64, 32, 16
        // voxels of 60.7 µm.
        Method::Multigrid {
            spacings: vec![7.7696, 3.8848, 1.9424, 0.9712],
            neighbours: 5,
            seed: 0,
        }
    }
    /// The regularised preset of Table 1 of Neeteson & Boyd (2025): `λ = 1`,
    /// `σ_reg = 1.9424 mm` (32 voxels of 60.7 µm), 500 neighbours; plus our
    /// neighbour cut-off at `3σ_reg` (which leaves the paper's operator unchanged
    /// at HR-pQCT node spacing, where 500 neighbours lie well within it).
    pub fn regularized() -> Self {
        // Table 1: λ = 1, σ_reg = 1.942 mm (32 voxels), 500 neighbours.
        Method::Regularized {
            lambda: 1.0,
            sigma: 1.9424,
            neighbours: Some(500),
            cutoff: 3.0,
            init_from_local: false,
            curvature: None,
            absolute: 0.0,
        }
    }
    /// Multigrid with the control-point spacings of Table 1 for `site`, in
    /// voxels of size `voxel` (radius & tibia 128…16, knee 256…16).
    pub fn multigrid_for(site: Site, voxel: f64) -> Self {
        let coarsest = match site {
            Site::RadiusTibia => 128.0,
            Site::Knee => 256.0,
        };
        let mut spacings = vec![];
        let mut s: f64 = coarsest;
        while s >= 16.0 {
            spacings.push(s * voxel);
            s /= 2.0;
        }
        Method::Multigrid {
            spacings,
            neighbours: 5,
            seed: 0,
        }
    }
    /// Regularised fit with the Table 1 parameters for `site` (500
    /// neighbours for radius & tibia, 1000 for the knee).
    pub fn regularized_for(site: Site) -> Self {
        let mut m = Method::regularized();
        if let (Site::Knee, Method::Regularized { neighbours, .. }) = (site, &mut m) {
            *neighbours = Some(1000);
        }
        m
    }
    /// The method's name (as in the Python options).
    pub fn name(&self) -> &'static str {
        match self {
            Method::Local => "local",
            Method::Multigrid { .. } => "multigrid",
            Method::Regularized { .. } => "regularized",
            Method::Volumetric(_) => "volumetric",
        }
    }
}

/// All pipeline options.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub geometry: Geometry,
    pub surface: SurfaceOptions,
    pub sampling: SamplingOptions,
    pub model: ModelOptions,
    pub solver: SolverOptions,
    pub method: Method,
    /// Initialise the fit from one model fitted to all profiles.
    pub init_from_global: bool,
    /// Keep the sampled profiles in the result.
    pub keep_profiles: bool,
    /// Compute the volumetric model's reliability outputs (noise level and
    /// correlation, per-node standard error of `t`, data share, misfit).
    /// They are only reported, never used by the fit or by refinement.
    pub reliability: bool,
    /// Worker threads (`None` = all cores).
    pub threads: Option<usize>,
    /// How node neighbourhoods are measured for the regularisation operator
    /// `ω`, the Gaussian curvature Laplacian and the multigrid basis
    /// ([`Distance`]); `None` = the method's default (Euclidean for the 1D
    /// methods, as in Neeteson & Boyd 2025).
    pub neighbour_distance: Option<Distance>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            geometry: Geometry::default(),
            surface: SurfaceOptions::default(),
            sampling: SamplingOptions::default(),
            model: ModelOptions::default(),
            solver: SolverOptions::default(),
            method: Method::Local,
            init_from_global: true,
            keep_profiles: false,
            reliability: true,
            threads: None,
            neighbour_distance: None,
        }
    }
}

/// Checks of [`CurvatureOptions`].
fn validate_curvature(c: &CurvatureOptions) -> Result<(), Error> {
    let bad = |s: &str| Err(Error::InvalidOption(s.to_string()));
    let negative = c.weight < 0.0 || c.endosteal_weight.is_some_and(|w| !(w >= 0.0));
    let scale = match c.scale {
        LaplacianScale::Cotangent => None,
        LaplacianScale::Physical(s) | LaplacianScale::NodeSpacing(s) => Some(s),
    };
    if negative || c.length.is_some_and(|l| !(l > 0.0)) || scale.is_some_and(|l| !(l > 0.0)) {
        return bad("curvature weights must be >= 0, length and scale > 0");
    }
    if scale.is_some() && c.neighbours < 3 {
        return bad("curvature neighbours must be >= 3");
    }
    match c.mode {
        CurvatureMode::Absolute { kappa } if !(kappa >= 0.0) => bad("curvature threshold must be >= 0"),
        CurvatureMode::Change | CurvatureMode::Variation if c.measure == CurvatureMeasure::Total => {
            bad("the change and variation modes measure mean curvature only")
        }
        _ => Ok(()),
    }
}

/// Checks of [`VolumetricOptions`].
fn validate_volumetric(v: &VolumetricOptions, o: &Options) -> Result<(), Error> {
    let bad = |s: &str| Err(Error::InvalidOption(s.to_string()));
    if v.scanner_axis > 2 {
        return bad("the scanner axis must be 0, 1 or 2");
    }
    if v.sigma_xy.is_some_and(|s| !(s > 0.0)) || matches!(v.sigma_z, AxialBlur::Fixed(s) if !(s > 0.0)) {
        return bad("fixed PSF widths must be positive");
    }
    if v.adaptive_band.is_some_and(|c| !(c >= 1.0)) {
        return bad("adaptive_band must be at least 1");
    }
    if v.lambda < 0.0 || !(v.edge_lambda >= 0.0) || !(v.sigma > 0.0) || v.neighbours == Some(0) || v.voxel_stride == 0 {
        return bad("volumetric needs lambda >= 0, sigma > 0, neighbours > 0, voxel_stride > 0");
    }
    if v.neighbours.is_none() && !v.cutoff.is_finite() {
        return bad("every neighbour within the cut-off (neighbours None) needs a finite cut-off");
    }
    if let Some(c) = &v.curvature {
        validate_curvature(c)?;
    }
    if o.model.rho_c_mode == RhoCMode::ProfileMax {
        return bad("the volumetric model takes a fixed or estimated rho_c, not profile maxima");
    }
    Ok(())
}

/// The anatomical sites of Table 1 of Neeteson & Boyd (2025)
/// ([`Options::table1`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    /// Distal radius and tibia (HR-pQCT): normals in the transverse plane.
    RadiusTibia,
    /// Proximal tibia and distal femur at the knee: normals along the axis
    /// (subchondral plate of the articular surfaces).
    Knee,
}

/// Sites and scanners with presets: the settings that work there
/// ([`Options::preset`], [`RefineOptions::preset`](crate::RefineOptions::preset)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    /// HR-pQCT of the distal radius and tibia (the standard sites).
    RadiusTibia,
    /// HR-pQCT of the knee (proximal tibia and distal femur).
    Knee,
    /// Clinical CT of the knee.
    CtKnee,
}

impl Options {
    /// The settings that work for `preset`, with isotropic voxels of size
    /// `voxel` (array axis 0 the scan axis) and the regularised method.
    ///
    /// HR-pQCT ([`Preset::RadiusTibia`], [`Preset::Knee`]): Table 1
    /// ([`Options::table1`]) with profiles 5 mm inside (the cortex and
    /// enough trabecular bone; 15 mm reaches through the bone), the surface
    /// on every 4th voxel, `σ_reg` 25 voxels with every node within `3σ_reg`
    /// as a neighbour, the absolute smoothing at 0.3 (without it refinement
    /// creeps into narrow notches instead of converging) and no reliability
    /// outputs. Radius and tibia: `ρc` fixed at 1000 mg HA/cm³ (the scanner
    /// is calibrated, and the estimate came out 1090–1144) and up to 300
    /// solver iterations (the tibia's full fits need about 270). Knee:
    /// normals unconstrained (the whole periarticular surface, not only the
    /// subchondral plate of Table 1) and `ρc` estimated.
    ///
    /// Clinical CT of the knee ([`Preset::CtKnee`]): profiles 4 mm out and
    /// 8 mm in at 0.25 mm, 50 Taubin iterations, `ρc` estimated, every
    /// parameter a field (the trabecular density varies from the epiphyses
    /// to the diaphyseal marrow), guesses and bounds for a thick, blurred
    /// cortex, and `σ_reg` 3 mm.
    pub fn preset(preset: Preset, voxel: f64) -> Options {
        match preset {
            Preset::RadiusTibia | Preset::Knee => {
                let knee = preset == Preset::Knee;
                let mut o = Options::table1(if knee { Site::Knee } else { Site::RadiusTibia }, voxel);
                o.sampling.inside = 5.0;
                o.surface.grid_step = 4;
                o.reliability = false;
                o.method = Method::Regularized {
                    lambda: 1.0,
                    sigma: 25.0 * voxel,
                    neighbours: None,
                    cutoff: 3.0,
                    init_from_local: false,
                    curvature: None,
                    absolute: 0.3,
                };
                if knee {
                    o.sampling.normal_constraint = NormalConstraint::None;
                    o.model.rho_c_mode = RhoCMode::Estimate;
                } else {
                    o.solver.max_iterations = 300;
                }
                o
            }
            Preset::CtKnee => Options {
                geometry: Geometry::new([voxel; 3]),
                surface: SurfaceOptions {
                    taubin_iterations: 50,
                    taubin_passband: 0.1,
                    ..Default::default()
                },
                sampling: SamplingOptions {
                    outside: 4.0,
                    inside: 8.0,
                    resolution: Some(0.25),
                    ..Default::default()
                },
                model: ModelOptions {
                    rho_c_mode: RhoCMode::Estimate,
                    init: [0.0, 2.0, 0.5, 0.0, 100.0],
                    lower: [-4.0, 0.05, 0.05, -300.0, -300.0],
                    upper: [8.0, 8.0, 2.0, 400.0, 1200.0],
                    global: [false; NPARAM],
                    ..Default::default()
                },
                method: Method::Regularized {
                    lambda: 1.0,
                    sigma: 3.0,
                    neighbours: Some(500),
                    cutoff: 3.0,
                    init_from_local: false,
                    curvature: None,
                    absolute: 0.0,
                },
                ..Default::default()
            },
        }
    }

    /// The parameters of Table 1 of Neeteson & Boyd (2025) for `site`, with
    /// isotropic voxels of size `voxel` and the regularised method. Array
    /// axis 0 is taken as the scan (axial) direction.
    ///
    /// Taubin smoothing 100 iterations (pass-band 0.1, knee 0.01); sampling
    /// 5 mm outside and 15 mm inside at the voxel size; profile smoothing σ = 3
    /// samples; model guesses and bounds as [`ModelOptions::default`]. The
    /// optimiser tolerances of Table 1 belong to L-BFGS-B and are not used.
    pub fn table1(site: Site, voxel: f64) -> Options {
        let (passband, constraint) = match site {
            Site::RadiusTibia => (0.1, NormalConstraint::InPlane(0)),
            Site::Knee => (0.01, NormalConstraint::AlongAxis(0)),
        };
        Options {
            geometry: Geometry::new([voxel; 3]),
            surface: SurfaceOptions {
                taubin_iterations: 100,
                taubin_passband: passband,
                ..Default::default()
            },
            sampling: SamplingOptions {
                outside: 5.0,
                inside: 15.0,
                resolution: Some(voxel),
                smoothing: 3.0,
                normal_constraint: constraint,
                half_width_inside: false,
            },
            method: Method::regularized_for(site),
            ..Default::default()
        }
    }
}

impl Options {
    /// Check the options for values the fit cannot use.
    /// The distance used for node neighbourhoods (see
    /// [`Options::neighbour_distance`]).
    pub fn distance(&self) -> Distance {
        let default = match self.method {
            Method::Volumetric(_) => Distance::Surface,
            _ => Distance::Euclidean,
        };
        self.neighbour_distance.unwrap_or(default)
    }

    pub fn validate(&self) -> Result<(), Error> {
        let o = self;
        let bad = |s: &str| Err(Error::InvalidOption(s.to_string()));
        if o.geometry.spacing.iter().any(|&s| !(s > 0.0)) {
            return bad("spacing must be positive");
        }
        if !(o.sampling.inside > 0.0) || !(o.sampling.outside >= 0.0) {
            return bad("sampling distances must be positive");
        }
        if o.sampling.resolution.is_some_and(|r| !(r > 0.0)) {
            return bad("sampling resolution must be positive");
        }
        if o.surface.grid_step == 0 {
            return bad("grid_step must be at least 1");
        }
        if o.surface.grid_step > 1 && o.surface.mask_smoothing > 0.0 {
            return bad("grid_step > 1 extracts the surface from the mask's signed distance; set mask_smoothing to 0");
        }
        if matches!(o.model.profile, ProfileModel::Spectral { .. })
            && !matches!(o.method, Method::Regularized { .. } | Method::Multigrid { .. })
        {
            return bad("the spectral profile model needs a global method (regularized or multigrid)");
        }
        for c in 0..NPARAM {
            if !(o.model.lower[c] <= o.model.upper[c]) {
                return bad("lower bounds must not exceed upper bounds");
            }
        }
        if !(o.model.lower[SIGMA] > 0.0) || !(o.model.lower[T] >= 0.0) {
            return bad("the lower bound of sigma must be positive and of t non-negative");
        }
        match &o.method {
            Method::Multigrid {
                spacings, neighbours, ..
            } => {
                if spacings.is_empty() || spacings.iter().any(|&s| !(s > 0.0)) || *neighbours == 0 {
                    return bad("multigrid needs positive spacings and neighbours");
                }
            }
            Method::Regularized {
                lambda,
                sigma,
                neighbours,
                cutoff,
                curvature,
                absolute,
                ..
            } => {
                if *lambda < 0.0 || !(*sigma > 0.0) || *neighbours == Some(0) {
                    return bad("regularized needs lambda >= 0, sigma > 0, neighbours > 0");
                }
                if neighbours.is_none() && !cutoff.is_finite() {
                    return bad("every neighbour within the cut-off (neighbours None) needs a finite cut-off");
                }
                if !(0.0..=1.0).contains(absolute) {
                    return bad("the absolute smoothing must be in [0, 1]");
                }
                if let Some(c) = curvature.as_ref() {
                    validate_curvature(c)?;
                }
            }
            Method::Local => {}
            Method::Volumetric(v) => validate_volumetric(v, o)?,
        }
        Ok(())
    }
}
