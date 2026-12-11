"""Options of the fit and of refinement."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Literal, Optional, Sequence, Tuple, Union


from ._util import Quint, Triple, _triple


#: Column order of :attr:`CbmResult.params`.
PARAM_NAMES = ("center", "thickness", "sigma", "rho_s", "rho_b")



@dataclass
class Options:
    """All options of the cortical bone mapping pipeline.

    Lengths are in the physical units of ``spacing`` (e.g. mm), densities in
    image units. Defaults for the model follow Table 1 of Neeteson & Boyd (2025).

    **Geometry**

    spacing, origin
        Voxel size and position of voxel (0, 0, 0) per array axis.

    **Surface** (extraction from the mask by surface nets, then Taubin smoothing)

    mask_smoothing
        Gaussian blur of the mask (voxels) before extraction; 0 = none.
    taubin_iterations, taubin_passband, taubin_lambda
        Taubin lambda|mu smoothing with ``1/lambda + 1/mu = passband``.
    exclude_border
        Do not fit vertices on the caps where the mask is cut by the image edge.
    grid_step
        Extract the surface on every ``grid_step``-th voxel (1 = every voxel):
        nodes about ``grid_step`` voxels apart, about ``grid_step**2`` times
        fewer of them, from the mask's exact signed distance (vertices keep
        sub-voxel positions). The data are still every voxel. For
        high-resolution images (HR-pQCT), where the regularisation spans many
        voxels. Not combined with ``mask_smoothing``.

    **Sampling**

    outside, inside
        Profile extent outside and inside the surface.
    resolution
        Sample spacing (``None`` = the smallest voxel spacing).
    half_width_inside
        Limit each profile's inside part to half the object's width along its
        normal (where the line leaves the region enclosed by the surface),
        and at least one voxel: at thin tips and plates the profile stops at
        the middle instead of running out through the far side.
    profile_smoothing
        1D Gaussian smoothing of each profile (standard deviation in samples).
        Not applied with ``profile_model="spectral"``, whose covariance
        models the noise's correlation (smoothing would distort the spectrum
        it estimates).
    normal_constraint, normal_axis
        ``"none"``, ``"in_plane"`` (project normals into the plane
        perpendicular to ``normal_axis``, e.g. transverse plane of a long bone)
        or ``"along_axis"`` (sample along +/- ``normal_axis``, e.g. the
        subchondral plate).

    **Model**

    rho_c
        Cortical density (not fitted): a number, ``"estimate"`` (one value for
        all nodes: the median cortical plateau level of nodes whose locally
        fitted cortex has samples more than 2 sigma from both edges) or ``"profile_max"`` (per node: the maximum of
        its smoothed profile, as the original Python implementation does when
        no density is given; a thin or blurred cortex never reaches the tissue
        density, so its thickness is overestimated).
    residual_boost
        ``gamma_0``: weight of residuals at the surface relative to the inner
        end of the profile (Treece et al. 2010).
    init, lower, upper
        Initial guess and bounds of ``(m, t, sigma, rho_s, rho_b)``.
    sigma
        ``"free"`` (fitted per node), ``"fixed"`` (``sigma_value``), ``"psf"``
        (``sigma`` along each normal from the Gaussian PSF ``psf`` per axis) or
        ``"estimate_psf"`` (estimate the PSF from a first fit with free
        ``sigma`` using nodes with ``t >= psf_min_ratio * sigma``, then fix it;
        Treece-style). ``psf_model`` is ``"isotropic"``, ``"axial"`` (in-plane
        + along ``psf_axis``) or ``"anisotropic"``.
    global_params
        Global methods: the parameters (names from ``PARAM_NAMES``) that take
        one value for the whole surface; the others are per-node fields,
        regularised in the regularised method. Default ``("rho_s",
        "rho_b")`` (Neeteson & Boyd). ``()`` fits the densities per node too,
        needed where the trabecular density varies over the bone (dense
        epiphyses, fatty diaphyseal marrow in clinical CT).
    density_smoothing
        Weight of the smoothing of density fields relative to that of ``m``
        and ``t``.
    profile_model
        The data term of the global methods (``"regularized"``,
        ``"multigrid"``): ``"step"`` (default; the blurred three-level step
        with white noise, least squares) or ``"spectral"`` (extension: the
        step as the mean, and the trabecular zone's variation about it (an
        oscillation between bone and marrow, or a density that wanders
        slowly, as dense subchondral bone does) and the scanner's correlated
        noise, both second-order autoregressions, as its covariance; the Gaussian
        likelihood by a Kalman filter). The spectral model keeps the
        smoothing and curvature penalties; ``residual_boost`` does not apply
        to it. Its estimates are in ``result.info["spectral"]``.
    spectral_texture
        Where the spectral model's texture (its spectrum: a period or a
        correlation length, and its contrast) is estimated from the start's
        residuals: ``"scan"`` (default, one for the scan) or ``"node"`` (one
        per node, pooled over its neighbours within ``reg_sigma``, or the
        multigrid's finest spacing). Either way it is fitted to the scan,
        never assumed.
    spectral_pores
        Model cortical pores (spectral model; default ``False``): each sample
        of the cortex is bone or pore, a hidden Markov chain whose pores are
        deep, one-sided dips (up to the contrast between cortex and soft
        tissue). The pores' fraction and mean length are estimated per scan
        (``result.info["spectral"]["pore_fraction"]``, ``"pore_length"``). For
        a porous cortex, as at the HR-pQCT radius and tibia, where without it
        the fit ends the cortex at the first large pore.

    **Solver**

    max_iterations, ftol, gtol, xtol
        Levenberg-Marquardt stopping criteria, all dimensionless and
        independent of the number of nodes and of the units of lengths and
        image values: ``gtol`` the largest cosine between a variable's
        Jacobian column and its residuals; ``xtol`` the smallest step, as the
        largest change it makes in the predictions in units of the noise (the
        RMS residual); ``ftol`` the relative cost decrease that ends a local
        (per-profile) fit.
    cg_max_iterations, cg_tolerance, cg_forcing
        Conjugate-gradient inner solves of the global methods: each stops at
        the relative residual ``min(cg_forcing, sqrt(g))`` (``g`` the scaled
        gradient), but not below ``cg_tolerance``.
    cg_max_total
        CG iterations allowed over one global solve; a fit that exhausts it is
        flagged (``info["budget_exhausted"]``) and stops refinement.
    progress_every
        Print the state of the global (multigrid / regularised) solver to
        stderr every this many iterations (cost, gradient, CG work, time);
        0 = never.

    **Method**

    method
        ``"local"``: independent fit per node (Treece et al.).
        ``"multigrid"``: ``m, t, sigma`` on control points at
        ``multigrid_spacings`` (coarse to fine) interpolated to the nodes from
        ``multigrid_neighbours`` control points (Neeteson & Boyd).
        ``"regularized"``: per-node ``m, t, sigma`` with the spatial
        regularisation of Neeteson & Boyd (``reg_lambda``, Gaussian
        ``reg_sigma`` over ``reg_neighbours`` nearest nodes, truncated at
        ``reg_cutoff * reg_sigma``; ``reg_neighbours=None`` takes every node
        within that, so ``reg_sigma`` sets the reach at any node spacing),
        optionally plus a curvature penalty.
        ``"volumetric"``: the volumetric model (extension): the profile model evaluated at every
        voxel of the band ``[-outside, inside]`` around the surface, with a
        global PSF, a curvature penalty on ``m, t`` and spatial smoothing of
        the density fields (``vol_*`` options below).
    init_from_global
        Initialise from one model fitted to all profiles.
    init_from_local
        (regularized) Start from the local fit instead.
    reg_absolute
        (regularized; extension) How far the smoothing of ``m`` measures the
        fitted surface's position rather than its offset from the input
        surface, in [0, 1]: the penalty is on ``omega (m + beta h)``, with
        ``h`` the input surface's height above the Gaussian mean of its
        neighbours (0, the default, is Neeteson & Boyd's penalty; the HR-pQCT
        presets use 0.3). Bumps and
        dents narrower than ``reg_sigma`` are resisted whichever fit made
        them, so refinement converges to one balance of data and smoothness
        rather than creeping on where the data pull (into a narrow notch of
        the periosteal surface, say); smoothly curved bone costs nothing.

    **Curvature penalty** (``method="regularized"`` only; extension)

    curvature
        ``None``, ``"absolute"`` (penalise the curvature of the fitted
        periosteal/endosteal surfaces above ``curvature_kappa``, 1/length;
        ``curvature_kappa=0`` prefers a flat surface; the default, 5 / mm, is
        the contour curvature threshold of Neeteson et al. 2023, from real
        HR-pQCT radius and tibia segmentations), ``"variation"`` (penalise
        how fast the curvature changes along the surface, ``|grad(k1 + k2)|^2``:
        smoothly curved bone is free, bumps and dents are not; mean curvature
        only) or ``"change"`` (penalise curvature added relative to the
        parallel surface of the input, so uniform offsets are free; over a
        refinement its reference moves with the surface).
    curvature_measure
        ``"mean"`` (``|k1 + k2| = 2|H|``) or ``"total"``
        (``sqrt(k1^2 + k2^2)``, which unlike ``H`` is not zero at a saddle);
        both equal the contour curvature ``1/R`` on a shaft. ``"absolute"``
        only.
    curvature_weight
        Weight ``mu``. The residual is
        ``sqrt(mu / N) * rho_c * curvature_length * max(0, curvature - kappa)``.
    curvature_endosteal_weight
        Weight of the endosteal surface (``None`` = the same as the
        periosteal one).
    curvature_length
        Length scale (``None`` = globally fitted thickness).
    curvature_scale, curvature_scale_spacings, curvature_neighbours
        The scale at which curvature is measured: a Gaussian point-cloud
        Laplacian over ``curvature_neighbours`` neighbours at
        ``curvature_scale`` (physical units), or, with ``None`` (default),
        at ``curvature_scale_spacings`` (4) times the mean node spacing
        (about 0.25 mm at HR-pQCT resolution, 2.6 mm on 0.65 mm clinical
        CT); ``"cotangent"`` uses the cotangent mesh Laplacian (mesh
        resolution; slower to solve).
    curvature_surfaces
        ``"both"``, ``"periosteal"`` or ``"endosteal"``.

    **Volumetric model** (``method="volumetric"``; extension)

    vol_scanner_axis
        Array axis of the scanner (table) axis, along which the PSF has
        ``sigma_z``.
    vol_sigma_xy
        Fix the in-plane blur (``None`` = fitted, one global value).
    vol_sigma_z
        ``"fit"`` (a second global value), ``"tied"`` (equal to the in-plane
        blur: isotropic PSF, or a shaft whose normals are all in-plane) or a
        number (fixed).
    vol_lambda
        Weight of the spatial smoothing of the ``rho_s``, ``rho_b`` fields
        (operator as ``reg_sigma``, ``reg_neighbours``, ``reg_cutoff``);
        0 = none.
    vol_global_densities
        One global ``rho_s`` and ``rho_b`` instead of fields.
    vol_edge_lambda
        Weight of the spatial smoothing of ``m`` and ``t`` (the regularised
        method's ``reg_lambda`` penalty, same operator and weighting;
        default 1).
    vol_global_soft_tissue
        One global ``rho_s``, with ``rho_b`` a field: a node whose band lies
        inside the bone cannot explain bone outside its surface as soft
        tissue.
    vol_curvature, vol_curvature_weight
        The curvature penalty on the fitted surfaces (the regulariser of
        ``m, t``): ``"absolute"``, ``"variation"``, ``"change"`` or ``None``, with its weight;
        ``curvature_kappa``, ``curvature_measure``, ``curvature_length``, ``curvature_scale``,
        ``curvature_neighbours`` and ``curvature_surfaces`` apply.
    vol_voxel_stride
        Use every n-th voxel along each axis.
    vol_adaptive_band
        Extend each node's band along its normal until it has crossed a bone
        edge (outward through bright bone into soft tissue, or inward through
        soft tissue to bone), up to this multiple of ``outside`` / ``inside``;
        ``None`` = the sampling range everywhere.
    vol_init_from_local
        Start every node from its own 1D (local) fit, and the PSF from those
        fits' blur on thick-cortex nodes, instead of from one model fitted to
        all band voxels (which can collapse the cortex where it varies a lot
        over the bone and the band reaches deep into trabecular bone).

    **Neighbourhoods**

    neighbour_distance
        How the regularisation operator, the Gaussian curvature Laplacian and
        the multigrid basis measure the distance between nodes:
        ``"euclidean"`` (straight line, as in Neeteson & Boyd 2025) or
        ``"surface"`` (shortest path along the mesh, which does not couple
        the two walls of a notch or the two cortices of a plate). ``None`` =
        the method's default (Euclidean for the 1D methods, surface distance
        for the volumetric model).

    **Other**

    keep_profiles
        Return the sampled profiles.
    reliability
        Compute the volumetric model's reliability outputs
        (``result.volumetric``: noise, per-node standard error of ``t``, data
        share, misfit). They are only reported, never used by the fit or by
        refinement; turn them off when they will not be looked at.
    threads
        Worker threads (``None`` = all cores).
    """

    spacing: Triple = (1.0, 1.0, 1.0)
    origin: Triple = (0.0, 0.0, 0.0)
    # surface
    mask_smoothing: float = 0.0
    taubin_iterations: int = 100
    taubin_passband: float = 0.1
    taubin_lambda: float = 0.5
    exclude_border: bool = True
    grid_step: int = 1
    # sampling
    outside: float = 2.0
    inside: float = 4.0
    resolution: Optional[float] = None
    profile_smoothing: float = 0.0
    half_width_inside: bool = False
    normal_constraint: Literal["none", "in_plane", "along_axis"] = "none"
    normal_axis: int = 0
    # model
    rho_c: Union[float, Literal["estimate", "profile_max"]] = 1000.0
    residual_boost: float = 10.0
    init: Quint = (0.0, 1.0, 0.1, 0.0, 0.0)
    lower: Quint = (-3.0, 0.0607, 0.01, -200.0, -200.0)
    upper: Quint = (6.0, 12.0, 2.0, 400.0, 400.0)
    sigma: Literal["free", "fixed", "psf", "estimate_psf"] = "free"
    global_params: Tuple[str, ...] = ("rho_s", "rho_b")
    density_smoothing: float = 1.0
    profile_model: Literal["step", "spectral"] = "step"
    spectral_texture: Literal["scan", "node"] = "scan"
    spectral_pores: bool = False
    sigma_value: float = 0.1
    psf: Triple = (0.1, 0.1, 0.1)
    psf_model: Literal["isotropic", "axial", "anisotropic"] = "axial"
    psf_axis: int = 0
    psf_min_ratio: float = 3.0
    # solver
    max_iterations: int = 100
    ftol: float = 1e-8
    gtol: float = 1e-8
    xtol: float = 1e-3
    cg_max_iterations: int = 200
    cg_tolerance: float = 1e-3
    cg_forcing: float = 0.1
    cg_max_total: int = 2000
    progress_every: int = 1
    # method
    method: Literal["local", "multigrid", "regularized", "volumetric"] = "local"
    multigrid_spacings: Sequence[float] = (7.7696, 3.8848, 1.9424, 0.9712)
    multigrid_neighbours: int = 5
    seed: int = 0
    reg_lambda: float = 1.0
    reg_sigma: float = 1.9424
    reg_neighbours: Optional[int] = 500
    reg_cutoff: float = 3.0
    init_from_local: bool = False
    reg_absolute: float = 0.0
    init_from_global: bool = True
    # curvature
    curvature: Optional[Literal["absolute", "variation", "change"]] = None
    curvature_measure: Literal["mean", "total"] = "mean"
    curvature_weight: float = 1.0
    curvature_kappa: float = 5.0
    curvature_endosteal_weight: Optional[float] = None
    curvature_length: Optional[float] = None
    curvature_scale: Union[float, Literal["cotangent"], None] = None
    curvature_scale_spacings: float = 4.0
    curvature_neighbours: int = 64
    curvature_surfaces: Literal["both", "periosteal", "endosteal"] = "both"
    # volumetric
    vol_scanner_axis: int = 0
    vol_sigma_xy: Optional[float] = None
    vol_sigma_z: Union[Literal["fit", "tied"], float] = "fit"
    vol_lambda: float = 1.0
    vol_global_densities: bool = False
    vol_edge_lambda: float = 1.0
    vol_global_soft_tissue: bool = False
    vol_adaptive_band: Optional[float] = None
    vol_init_from_local: bool = False
    vol_curvature: Optional[Literal["absolute", "variation", "change"]] = "change"
    vol_curvature_weight: float = 0.3
    vol_voxel_stride: int = 1
    # neighbourhoods
    neighbour_distance: Optional[Literal["euclidean", "surface"]] = None
    # other
    keep_profiles: bool = False
    reliability: bool = True
    threads: Optional[int] = None

    def _to_core(self) -> dict:
        d = asdict(self)
        d["spacing"] = _triple(self.spacing, "spacing")
        d["origin"] = _triple(self.origin, "origin")
        d["psf"] = _triple(self.psf, "psf")
        for k in ("init", "lower", "upper"):
            v = tuple(float(x) for x in d[k])
            if len(v) != 5:
                raise ValueError(f"{k} must have 5 values (m, t, sigma, rho_s, rho_b)")
            d[k] = v
        d["multigrid_spacings"] = [float(s) for s in self.multigrid_spacings]
        bad = set(self.global_params) - set(PARAM_NAMES)
        if bad:
            raise ValueError(f"unknown global_params {sorted(bad)}; use names from {PARAM_NAMES}")
        d["global"] = [n in self.global_params for n in PARAM_NAMES]
        del d["global_params"]
        if isinstance(self.rho_c, str):
            if self.rho_c not in ("estimate", "profile_max"):
                raise ValueError('rho_c must be a number, "estimate" or "profile_max"')
            d["rho_c_mode"], d["rho_c"] = self.rho_c, 1000.0
        else:
            d["rho_c_mode"], d["rho_c"] = "fixed", float(self.rho_c)
        if self.profile_model not in ("step", "spectral"):
            raise ValueError('profile_model must be "step" or "spectral"')
        if self.spectral_texture not in ("scan", "node"):
            raise ValueError('spectral_texture must be "scan" or "node"')
        if self.threads is not None and (not isinstance(self.threads, int) or self.threads < 1):
            raise ValueError("threads must be a positive integer or None")
        if isinstance(self.vol_sigma_z, str):
            if self.vol_sigma_z not in ("fit", "tied"):
                raise ValueError('vol_sigma_z must be "fit", "tied" or a number')
            d["vol_sigma_z_mode"], d["vol_sigma_z"] = self.vol_sigma_z, 0.0
        else:
            d["vol_sigma_z_mode"], d["vol_sigma_z"] = "fixed", float(self.vol_sigma_z)
        if self.curvature_scale is None:
            d["curvature_scale_mode"], d["curvature_scale"] = "spacing", None
        elif self.curvature_scale == "cotangent":
            d["curvature_scale_mode"], d["curvature_scale"] = "cotangent", None
        elif isinstance(self.curvature_scale, str):
            raise ValueError('curvature_scale must be a number, "cotangent" or None')
        else:
            d["curvature_scale_mode"], d["curvature_scale"] = "physical", float(self.curvature_scale)
        if self.neighbour_distance not in (None, "euclidean", "surface"):
            raise ValueError('neighbour_distance must be None, "euclidean" or "surface"')
        return d

    @classmethod
    def preset(cls, preset: Literal["radius_tibia", "knee", "ct_knee"], voxel: float = 0.0607,
               **overrides) -> "Options":
        """The settings that work for a site and scanner, with the regularised
        method; :meth:`RefineOptions.preset` gives the refinement settings to
        go with them.

        ``"radius_tibia"`` and ``"knee"`` (HR-pQCT; isotropic voxels of size
        ``voxel``, array axis 0 the scan axis): :meth:`table1` with profiles
        5 mm inside (the cortex and enough trabecular bone; 15 mm reaches
        through the bone), the surface on every 4th voxel (``grid_step``),
        ``reg_sigma`` 25 voxels with every node within ``3 reg_sigma`` as a
        neighbour, ``reg_absolute=0.3`` (without it refinement creeps into
        narrow notches instead of converging) and no reliability outputs.
        Radius and tibia: ``rho_c`` fixed at 1000 mg HA/cm³ (the scanner is
        calibrated; the estimate came out 1090–1144) and up to 300 solver
        iterations (the tibia's full fits need about 270). Knee: normals
        unconstrained (the whole periarticular surface, not only Table 1's
        subchondral plate) and ``rho_c`` estimated.

        ``"ct_knee"`` (clinical CT of the knee; give the scan's ``spacing``):
        profiles 4 mm out and 8 mm in at 0.25 mm, 50 Taubin iterations,
        ``rho_c`` estimated, every parameter a field (the trabecular density
        varies from the epiphyses to the diaphyseal marrow), guesses and
        bounds for a thick, blurred cortex, ``reg_sigma`` 3 mm, multigrid
        spacings 16, 8, 4 and 2 mm.

        ``overrides`` replace any field.
        """
        if preset in ("radius_tibia", "knee"):
            knee = preset == "knee"
            base = replace(cls.table1(preset, voxel), inside=5.0, grid_step=4, reliability=False,
                           reg_sigma=25 * voxel, reg_neighbours=None, reg_cutoff=3.0, reg_absolute=0.3)
            if knee:
                base = replace(base, normal_constraint="none", rho_c="estimate")
            else:
                base = replace(base, max_iterations=300)
        elif preset == "ct_knee":
            base = cls(
                spacing=(voxel,) * 3,
                outside=4.0,
                inside=8.0,
                resolution=0.25,
                taubin_iterations=50,
                taubin_passband=0.1,
                global_params=(),
                rho_c="estimate",
                init=(0.0, 2.0, 0.5, 0.0, 100.0),
                lower=(-4.0, 0.05, 0.05, -300.0, -300.0),
                upper=(8.0, 8.0, 2.0, 400.0, 1200.0),
                method="regularized",
                multigrid_spacings=(16.0, 8.0, 4.0, 2.0),
                reg_sigma=3.0,
                reg_neighbours=500,
            )
        else:
            raise ValueError('preset must be "radius_tibia", "knee" or "ct_knee"')
        return replace(base, **overrides)

    @classmethod
    def table1(cls, site: Literal["radius_tibia", "knee"], voxel: float = 0.0607, **overrides) -> "Options":
        """The parameters of Table 1 of Neeteson & Boyd (2025) for ``site``
        (HR-pQCT), as published.

        Isotropic voxels of size ``voxel`` (mm), array axis 0 the scan axis,
        regularised method. Taubin smoothing 100 iterations (pass-band 0.1,
        knee 0.01); sampling 5 mm outside and 15 mm inside at the voxel size;
        profile smoothing sigma = 3 samples; normals in the transverse plane
        (radius & tibia) or along the scan axis (knee); multigrid spacings
        128...16 (knee 256...16) voxels; regularisation lambda = 1,
        sigma_reg = 1.942 mm, 500 (knee 1000) neighbours. Table 1's L-BFGS-B
        tolerances do not apply to this solver. ``overrides`` replace any
        field.
        """
        if site not in ("radius_tibia", "knee"):
            raise ValueError('site must be "radius_tibia" or "knee"')
        knee = site == "knee"
        coarsest = 256 if knee else 128
        spacings = []
        s = coarsest
        while s >= 16:
            spacings.append(s * voxel)
            s //= 2
        base = cls(
            spacing=(voxel,) * 3,
            taubin_iterations=100,
            taubin_passband=0.01 if knee else 0.1,
            outside=5.0,
            inside=15.0,
            resolution=voxel,
            profile_smoothing=3.0,
            normal_constraint="along_axis" if knee else "in_plane",
            normal_axis=0,
            method="regularized",
            multigrid_spacings=tuple(spacings),
            reg_neighbours=1000 if knee else 500,
        )
        return replace(base, **overrides)


@dataclass
class RefineOptions:
    """Options of :func:`refine_segmentation`.

    refine_iterations
        Maximum number of move/refit iterations (default 60; real scans
        converge in about 10–35).
    relaxation
        Under-relaxation ``alpha`` in (0, 1]: each iteration moves vertices by
        ``alpha * (m - t/2)`` along the sampling normal.
    tolerance
        The scale of a small move (``None`` = a tenth of the smallest voxel
        spacing): the default thresholds of freezing. Convergence has no
        threshold on the size of the moves; it is decided by their direction
        (see ``region_radius``).
    smoothing_iterations
        Taubin iterations after every move.
    max_step
        Optional cap on the displacement per iteration.
    keep_history
        Keep the surface of every iteration (:attr:`RefineResult.surfaces`).
    masks
        Rasterise the refined surfaces into periosteal, endosteal and
        cortical masks of the image's shape (``None`` otherwise; the surfaces
        are always returned).
    verbose
        Print one line to stderr after the initial fit and after every
        iteration (displacement, mean thickness, fit iterations, elapsed time).
    label
        Prefix of the progress lines (``refine_bones`` uses the bone's label).
    edge_ratio
        Inexact inner fits: while the surface still moves, each global solve
        stops once its steps change the fitted edges (``m - t/2``) by less
        than ``edge_ratio`` times the last displacement (RMS); 0 solves
        fully. The initial fit and the verifying fit are always full solves:
        refinement has converged only when a full, converged solve leaves no
        region still moving one way.
    stall_iterations
        Stop as stalled (``RefineResult.stalled``, with a diagnosis in
        ``message``) when for this many fits since the last full fit the
        displacement has not fallen below 95% of its best, the number of
        vertices still moving one way has not reached a new low, and no
        further region has frozen (default 8; never fewer than the 8 moves
        the convergence test looks back over).
    region_radius
        Convergence by direction: a vertex whose last 8 moves all point the
        same way (and add up to more than a quarter of a voxel) is still
        moving, however slowly, unless they decay to a rest within that; one
        whose moves change sign is settling. Refinement
        has converged when no region of this radius (default 5 voxels) is
        mostly still moving: a narrow band that still moves (a surface
        zipping into a concavity) holds it up, a few scattered vertices do
        not.
    level_set
        Carry the surface as a level set (signed distance on the image grid)
        and extract a new mesh every iteration, instead of moving the same
        vertices: the node spacing stays even and the surface cannot fold,
        however far it moves. ``smoothing_iterations`` is then unused.
        Default on.
    freeze
        Regional convergence: a node is *still* once, for
        ``freeze_patience`` consecutive iterations, it moved less than
        ``freeze_displacement`` and its thickness changed by less than
        ``freeze_thickness`` (both default to the tolerance). It freezes
        when every node within ``freeze_radius`` (default 3 voxels) is
        still. Frozen nodes are no longer moved or refitted, except those
        within ``freeze_halo`` of a moving node (default: the reach of the
        regularisation, ``cutoff * sigma_reg``), which are refitted as fixed
        values: boundary conditions for the regularisation. A node whose fit
        fails (cannot locate an edge) is never still. A frozen node thaws
        when the moving nodes within ``freeze_radius`` have moved
        ``freeze_thaw`` in total (largest nearby move summed over iterations;
        default 1 voxel). ``rho_c`` and the
        densities are fixed after the initial fit, and the whole surface is
        fitted once more at the end. Default on; off in the HR-pQCT
        presets, where frozen regions sat up to a voxel from where the
        verifying full fit put them, and refitting every node cost no more
        time.
    scanner_passes, scanner_relaxation, scanner_tolerance
        The scanner parameters (the volumetric model's PSF, a global
        ``sigma``, an estimated ``rho_c``) are held through a refinement
        pass, then re-fitted on the refined surface and moved
        ``scanner_relaxation`` of the way toward the new values; another
        pass follows while a re-fit changes them by more than
        ``scanner_tolerance`` (relative), up to ``scanner_passes`` passes
        (1 = hold the first fit's values throughout).
    extrapolate
        Vertices whose last moves keep one direction and shrink by a steady
        ratio ``r`` are moved the rest of the way at once, ``d r/(1 - r)``
        from the last move ``d`` (Aitken's extrapolation), averaged over
        their region and capped at the largest move (default on).
    cut_faces
        The faces of the image that may cut the bone, as
        ``((first, last), (first, last), (first, last))`` per array axis;
        default the two ends of axis 0, the first and last slices, where
        scans cut bone off. A listed face is a cut end, left open, only where
        the bone crosses it (meets it over at least half the sections just
        inside it). Every other face is padded with voxels that hold no data,
        so the surface can lie against it without opening there: a bone that
        only comes near the edge, or that the field of view clips along its
        side. List a side face only if the protocol cuts bone there.

    Refinement has converged when a full fit leaves no region of the surface
    still moving one way: a vertex is still moving if its last 8 moves all
    have the same sign and add up to more than a quarter of a voxel (unless
    they decay to a rest within that).

    :meth:`RefineOptions.preset` gives the settings for a site and scanner,
    to go with :meth:`Options.preset`.
    """

    refine_iterations: int = 60
    relaxation: float = 0.5
    tolerance: Optional[float] = None
    smoothing_iterations: int = 2
    max_step: Optional[float] = None
    keep_history: bool = False
    masks: bool = True
    verbose: bool = True
    label: str = ""
    edge_ratio: float = 0.1
    stall_iterations: int = 8
    region_radius: Optional[float] = None
    level_set: bool = True
    freeze: bool = True
    freeze_patience: int = 3
    freeze_displacement: Optional[float] = None
    freeze_thickness: Optional[float] = None
    freeze_radius: Optional[float] = None
    freeze_halo: Optional[float] = None
    freeze_thaw: Optional[float] = None
    scanner_passes: int = 3
    scanner_relaxation: float = 0.5
    scanner_tolerance: float = 0.01
    extrapolate: bool = True
    cut_faces: Tuple[Tuple[bool, bool], Tuple[bool, bool], Tuple[bool, bool]] = (
        (True, True), (False, False), (False, False))

    @classmethod
    def preset(cls, preset: Literal["radius_tibia", "knee", "ct_knee"], **overrides) -> "RefineOptions":
        """Refinement settings for a site and scanner, to go with
        :meth:`Options.preset`: the defaults, except on HR-pQCT
        (``"radius_tibia"``, ``"knee"``), where freezing is off (frozen
        regions sat up to a voxel from where the verifying full fit put them,
        which set them moving again, and refitting every node cost no more
        time). ``overrides`` replace any field.
        """
        if preset in ("radius_tibia", "knee"):
            base = cls(freeze=False)
        elif preset == "ct_knee":
            base = cls()
        else:
            raise ValueError('preset must be "radius_tibia", "knee" or "ct_knee"')
        return replace(base, **overrides)

    def _to_core(self) -> dict:
        d = asdict(self)
        d["max_iterations"] = d.pop("refine_iterations")
        return d


def _make_options(options: Optional[Options], spacing, kwargs) -> Options:
    o = options if options is not None else Options()
    valid = {f.name for f in fields(Options)}
    bad = set(kwargs) - valid
    if bad:
        raise TypeError(f"unknown option(s): {', '.join(sorted(bad))}")
    if spacing is not None:
        kwargs = dict(kwargs, spacing=spacing)
    return replace(o, **kwargs)
