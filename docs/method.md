# Method

What the package computes. The notation follows our 2025 paper (Neeteson &
Boyd, *Comput. Biol. Med.*).

## Pipeline

| step | what happens |
|---|---|
| 1. surface | the mask's outer surface by surface nets, smoothed by Taubin λ\|μ smoothing |
| 2. nodes | every surface vertex, except those on caps where the image cuts the bone (and outside a `sub_mask`) |
| 3. profiles | the image sampled by trilinear interpolation along each node's inward normal, from `-outside` to `+inside` |
| 4. initial fit | one model fitted to all profiles at once |
| 5. fit | the chosen method (below) |
| 6. refinement (optional) | move the surface to the fitted periosteum and repeat from step 2 |

## The profile model

$$
\hat f(x) = \rho_s + \frac{\rho_c - \rho_s}{2}\left[1 + \mathrm{erf}\frac{x - m + t/2}{\sigma\sqrt2}\right] + \frac{\rho_b - \rho_c}{2}\left[1 + \mathrm{erf}\frac{x - m - t/2}{\sigma\sqrt2}\right]
$$

| symbol | meaning |
|---|---|
| $x$ | distance along the inward normal from the node |
| $m$ | position of the cortical mid-line |
| $t$ | cortical thickness |
| $\sigma$ | blur |
| $\rho_s$, $\rho_b$ | soft-tissue and trabecular densities |
| $\rho_c$ | cortical density, never fitted |

- Periosteal edge at $m - t/2$, endosteal edge at $m + t/2$.
- Residuals are weighted $\gamma_j = \gamma_0 + (1-\gamma_0)|x_j|/\max|x|$
  ($\gamma_0 = 10$), so edges near the surface are preferred over trabeculae
  (Treece et al. 2010).

## Methods

| method | unknowns | coupling between nodes | source |
|---|---|---|---|
| `local` | $m, t, \sigma, \rho_s, \rho_b$ per node | none | Treece et al. 2010 |
| `multigrid` | $m, t, \sigma$ on control points, coarse to fine; $\rho_s, \rho_b$ global | interpolation from nearby control points | Neeteson & Boyd 2025 |
| `regularized` | $m, t, \sigma$ per node; $\rho_s, \rho_b$ global or per node | smoothing penalty $\lVert\omega v\rVert^2$ | Neeteson & Boyd 2025 |
| `volumetric` | $m, t, \rho_s, \rho_b$ per node; one PSF for the scan | smoothing + curvature penalty | extension |

`regularized` and `multigrid` can fit the spectral profile model instead of
least squares (`profile_model="spectral"`, below).

The global methods minimise

$$
L = \frac{1}{2NM}\sum_{ij}\gamma_j(\hat f_{ij} - f_{ij})^2 + \frac{\lambda(\rho_c - \rho_{s0})^2}{2N}\left[\frac{\lVert\omega m\rVert^2}{t_0^2} + \frac{\lVert\omega t\rVert^2}{t_0^2} + \frac{\lVert\omega\sigma\rVert^2}{\sigma_0^2}\right]
$$

- $\omega x_i = x_i - \sum_k g(d_{ik})x_k / \sum_k g(d_{ik})$ over the `reg_neighbours`
  nearest nodes (or, with `reg_neighbours=None`, every node within
  `reg_cutoff` $\times$ `reg_sigma`), with a Gaussian $g$ of standard
  deviation `reg_sigma`.
- $t_0$, $\sigma_0$, $\rho_{s0}$ come from the initial fit.
- The penalty is weighted by the squared contrast of the cortex against soft
  tissue. Our 2025 paper weights it by $\rho_c^2$, which depends on where the
  image's units put their zero; in calibrated mg HA/cm³ or in HU, where soft
  tissue is near 0, the two nearly agree.
- Solved by bounded Gauss–Newton / Levenberg–Marquardt with matrix-free
  preconditioned conjugate gradients; the local fit by bounded
  Levenberg–Marquardt with analytic derivatives.
- Stopping tests are dimensionless and per variable: the largest cosine
  between a variable's Jacobian column and its own residuals (`gtol`), and
  the largest change a step makes in any node's predictions, in units of the
  noise (`xtol`). They do not depend on the number of nodes, the length unit,
  or the units of the image values and their zero.
- Results are bitwise identical across runs and thread counts.

### Absolute smoothing

$\omega m$ measures how the fit's offset from the input surface varies, not
how the fitted surface does. In a refinement the input surface is the
previous fit's, so a dent the data pull the surface into is free in the next
fit, and the surface moves on, a fraction of the way each move, for as long
as the data pull. On the HR-pQCT tibia, vertices at narrow notches in the
periosteal surface crept inwards like this at a constant rate, and
refinement never converged.

`reg_absolute` $= \beta \in [0, 1]$ (ours; default 0, the paper's
penalty; 0.3 in the HR-pQCT presets) smooths the fitted surface's height instead:

$$
\lVert\omega m\rVert^2 \rightarrow \lVert\omega (m + \beta h)\rVert^2,\qquad h_i = n_i\cdot(\omega V)_i
$$

- $V$ are the input surface's node positions and $n$ the inward sampling
  normals, so $h_i$ is how far the input surface lies above the Gaussian mean
  of its neighbours, and $m + h$ is, to first order, the fitted surface's
  height above that mean surface.
- On smoothly curved bone $h$ varies slowly and $\omega h \approx 0$: the
  bone's shape costs nothing (smoothing the height $h$ itself would shrink a
  convex bone, as Laplacian smoothing does). A dent or bump narrower than
  `reg_sigma` has $\omega h \approx h$ and is resisted whichever fit made it.
- $\omega h$ is fixed during a fit, so the penalty stays quadratic in $m$.
- Any $\beta > 0$ gives a refinement a balance of data and smoothness to
  settle on. On the HR-pQCT standard sites, $\beta = 1$ (with $\lambda$ and
  `reg_sigma` of the paper) also flattened real bone shape a few millimetres
  across. With 0.1 and 0.3 the periosteal surface looked right; 0.3
  converged on every scan, 0.1 left the tibia stalled with a few vertices
  still creeping. On the clinical knee CT, 0.3 with freezing off kept most
  bones from converging within 60 moves, where the paper's penalty with
  freezing converged on all of them; so 0.3 is in the HR-pQCT presets
  only.

## Volumetric model

Instead of one profile per node, every voxel of a band around the surface
is fitted. Each voxel takes the parameters of its closest surface point
(interpolated over the triangle), and its model value is the profile model
at its depth $d$ with one PSF for the scan:

$$
I(x) = \hat f(d; m, t, \sigma_n, \rho_s, \rho_b),\qquad
\sigma_n^2 = \sigma_{xy}^2(1 - a^2) + \sigma_z^2 a^2
$$

- $a$ is the normal's component along the scanner axis (Treece & Gee 2015).
- $\sigma_{xy}$, $\sigma_z$ are fitted with the model, fixed, or tied
  (`vol_sigma_z="tied"`, for a straight shaft where $\sigma_z$ is not
  measurable).
- $m$, $t$ and the densities are smoothed with the same operator $\omega$
  (`vol_edge_lambda`, `vol_lambda`), and the fitted surfaces carry the
  `"change"` curvature penalty (`vol_curvature_weight`).
- `result.volumetric` reports the PSF, the image noise and, per node, the
  standard error of $t$ from its own voxels.

## Spectral profile model

An alternative data term for the global methods (`profile_model="spectral"`,
with `regularized` or `multigrid`; extension). [The spectral profile model](spectral.md)
explains it step by step, with figures. The step model takes the
trabecular zone as one density with white noise. At HR-pQCT resolution
trabeculae are resolved and the zone fluctuates between bone and marrow,
and the scanner's noise is correlated between neighbouring voxels; the step
can only explain either by moving its edges. The spectral model keeps the
step as the mean and adds the fluctuations as random processes:

$$
y(x) = \hat f(x; m, t, \sigma, \rho_s, \rho_b) + g(x)\varepsilon(x) + \nu(x),
\quad g(x) = \kappa\Phi\left(\frac{x - p}{w}\right) + (1 - \kappa)\Phi\left(\frac{x - e}{w}\right)
$$

- $\varepsilon$, the texture, is a second-order autoregression along the
  profile, $\varepsilon_j = a_1\varepsilon_{j-1} + a_2\varepsilon_{j-2} + \eta_j$,
  $\eta_j \sim \mathcal{N}(0, s^2)$. With complex poles it is a resonance
  (a period and a regularity, the poles' angle and modulus): the
  marrow–trabecular oscillation. With real poles it is a density that
  wanders above and below $\rho_b$ over its correlation length: the dense
  trabecular bone under a subchondral plate, denser than deeper down, which
  one $\rho_b$ cannot fit. With two real poles it is a fast and a slow
  component together.
- $g$ is its amplitude: none in soft tissue, $\kappa \in [0, 1]$ in the
  cortex (its pores, relative to the trabeculae), full beyond the endosteal
  edge; it switches at $p = m - t/2$ and $e = m + t/2$ over the blur's width
  $w$. A porous cortex is no cheaper as trabecular bone than as cortex, and
  the endosteal edge is where the texture grows from $\kappa$ to 1.
- $\nu$, the scanner noise, is also a second-order autoregression
  ($\nu_j = b_1\nu_{j-1} + b_2\nu_{j-2} + \xi_j$, $\xi_j \sim \mathcal{N}(0, s_\nu^2)$,
  stationary variance $\sigma_n^2$): the reconstruction's kernel and the
  sampling correlate neighbouring samples. A kernel's correlation is flat at
  the origin and then falls faster than an exponential, which an AR(1)
  cannot follow (it would take the slow part of the noise as texture). AR(1)
  and white noise are special cases.

The profile is then Gaussian, $y \sim \mathcal{N}(\hat f, \Sigma)$, and its
negative log-likelihood replaces the least squares:

$$
L_{\mathrm{data}} = \frac{S_\infty}{NM}\sum_i\left[\tfrac12 (y_i - \hat f_i)^\top \Sigma_i^{-1}(y_i - \hat f_i) + \tfrac12\log\frac{\det\Sigma_i}{\det\Sigma_i^\circ}\right],
\qquad S_\infty = \sum_h \gamma_h^\nu = \frac{s_\nu^2}{(1 - b_1 - b_2)^2}
$$

- $m$ and $t$ enter twice: through the mean, where the density steps, and
  through the covariance, where the texture's amplitude changes. Dense
  trabeculae cost little as texture, but much as cortex, which predicts less
  oscillation.
- A Kalman filter evaluates each profile in $O(n)$, with a four-dimensional
  state $(\varepsilon_j, \varepsilon_{j-1}, \nu_j, \nu_{j-1})$. Samples without data
  (inside an excluded bone) are predicted over but not observed.
- The gradient is exact:
  - mean parameters: the filter applied to the Jacobian's columns, since
    the gains do not depend on the data;
  - $m$ and $t$ through $g$: forward-mode dual numbers through the filter.

  The curvature for the Gauss–Newton solver is the generalised Gauss–Newton
  block of the innovations, positive semi-definite.
- $\Sigma_i^\circ$ is the noise alone's covariance, so that the cost is zero
  at a perfect fit of the noise. The scale $S_\infty$, the noise's long-run
  variance, has two effects:
  - with white noise and no texture, $L_{\mathrm{data}}$ is exactly the
    unweighted least squares;
  - with correlated noise, its weight on the slowest variations is still
    that of least squares.

  So $\lambda$, the curvature weight and the stopping tests keep their
  meaning. The near-surface weights $\gamma_j$ do not apply: the covariance
  weights the samples. Nor does profile smoothing: the covariance models the
  noise's correlation, and smoothing would distort the spectrum it
  estimates (the cortical density is still measured on the smoothed
  profiles, so it does not depend on the profile model).
- The noise and the texture are estimated from each scan, never assumed (people
  differ in trabecular density, thickness and spacing, and cortical
  porosity):
  1. The method first fits the step model (in refinement, the previous fit
     serves instead); every node's residuals of that fit are split into a
     soft-tissue, a cortical and a trabecular segment. A single start's
     residuals would hold whole cortices where its one thickness is wrong,
     and a texture estimated from them is that misfit: large and slow
     enough to explain a cortex.
  2. The autocovariances over a window of lags: lags 0–2, and beyond them
     those with at least half as many products as lag 0 (about half the
     segments' length, at most 32 samples). A kernel-shaped noise or a broadband texture shows its shape
     over many lags, not in the first two.
  3. The noise: an AR(2) fitted to the soft tissue's autocovariances by
     least-squares Yule–Walker over the window
     ($\gamma_k = b_1\gamma_{k-1} + b_2\gamma_{|k-2|}$), with the measured
     variance.
  4. The texture: the same fit to the trabecular autocovariances, less the
     noise's.
  5. $\kappa^2$: the cortex's variogram, $V_k = E[(r_j - r_{j-k})^2]/2$,
     above the noise's, relative to the texture's, over the first 4 lags. A
     variogram does not depend on the segment's mean, and the cortex's
     segments are too short to correct for it.
  6. Each soft-tissue and trabecular segment's mean is removed and the bias
     this causes (about $S/L$ for a segment of $L$ samples, $S$ the long-run
     variance) is corrected.
  7. A texture without a stationary AR(2) above the noise is off, and so is
     one that cannot be told from the trabecular density itself: more than a
     quarter of its variance lost to the segment's mean ($S/L > \gamma_0/4$).
     Where the trabeculae are not resolved (clinical CT), the trabecular
     residuals are a slowly varying misfit of the plateau, a near-unit-root
     drift; gated into the cortex, a drift of a few hundred HU would explain
     the cortex away. A resonance (whose lobes cancel) or a density that
     wanders over a millimetre or two of a longer segment passes.
  8. So is a texture no trabecular bone could produce: a variance above
     $(\rho_c - \rho_s)^2/4$, the Bhatia–Davis bound for a mixture of marrow
     (about $\rho_s$) and bone (at most $\rho_c$). Pooled over a few
     neighbours, the misfit of a dense subchondral plateau otherwise passes
     for a texture with an SD of thousands of HU.

  The spectral fit then starts from the step model's solution.

  With `spectral_texture="scan"` (default) one texture serves the scan; with
  `"node"` each node gets its own, pooled over its neighbours within
  `reg_sigma` (or the finest multigrid spacing). Both are held during a
  solve. A refinement holds them through a pass, like $\rho_c$ and the blur
  (the partial fits between full ones cover a biased few nodes, whose
  estimate drifts), and re-estimates them between passes; per-node textures,
  whose nodes change with the surface, are re-estimated with the held noise.
- Cortical pores (`spectral_pores=True`; off by default): each cortical
  sample is bone or pore, a hidden two-state Markov chain (pores a fraction
  $\pi$ of the cortex, $L$ samples long on average). A pore lowers the
  sample by $c(x)u$, $u$ uniform over $[0, \rho_c - \rho_s]$, with
  $c(x) = \Phi\left(\frac{x - p}{w}\right) - \Phi\left(\frac{x - e}{w}\right)$
  the cortex's indicator. The filter splits its belief between the two
  states at every sample and merges them by their posterior probabilities
  (first-order generalised pseudo-Bayesian; Ackerson & Fu 1970); the cost
  is the mixture's negative log-likelihood, its derivatives by dual numbers
  in all five parameters. $\pi$ is fitted by EM to the cortical residuals,
  $L$ is the mean run of samples more likely pore than bone, and both are
  re-estimated from the fit with pores until they settle (the step fit's
  cortex ends at the first large pore, so its $\pi$ is too small).
- `result.info["spectral"]` reports:
  - the noise's SD, lag-one correlation and correlation length;
  - the texture's period (resonances), regularity, correlation length, SD
    and cortical amplitude $\kappa$ (medians over the nodes with texture);
  - the fraction of nodes with texture;
  - the pores' fraction of the cortex, mean length and mean depth (0
    without pores).

## Curvature penalty

An optional penalty on the curvature of the fitted surfaces
$S = V + (m \mp t/2)n$:

| `curvature=` | penalises | free |
|---|---|---|
| `"change"` | curvature added by the fit relative to the input surface | uniform offsets |
| `"absolute"` | curvature above `curvature_kappa` (default 5 mm⁻¹, Neeteson et al. 2023) | curvature below the threshold |
| `"variation"` | $\tfrac12\int\lvert\nabla(\kappa_1+\kappa_2)\rvert^2$, how fast curvature changes | smoothly curved bone |

Curvature is measured with a Gaussian point-cloud Laplacian at four times
the node spacing (`curvature_scale_spacings`).

## Cortical density

$\rho_c$ trades off against $t$ (a thinner, denser cortex blurs into nearly
the same profile), so it is fixed, never fitted:

| `rho_c=` | value | note |
|---|---|---|
| a number | as given | right for a calibrated scanner with known tissue density |
| `"estimate"` | one value: the median plateau of nodes whose cortex is wide enough (> 4σ) to show it | the apparent density, including sub-resolution porosity |
| `"profile_max"` | each profile's maximum | as Bonelab; overestimates thin cortices |

Bones of one scan share the estimate (`shared_scanner`).

## Segmentation refinement

$$
v_i \leftarrow v_i + \alpha(m_i - t_i/2)n_i,\qquad \alpha = 0.5
$$

- Only trusted fits move a node: edge inside the sampled range, parameters
  off their bounds, a cortex brighter than its surroundings and a residual at
  most three times the median. Other nodes follow their trusted neighbours
  (harmonic interpolation).
- The surface is a level set on the image grid, remeshed every move, so it
  cannot fold.
- Regions that have stopped moving can be frozen (`freeze`, on by
  default, off in the HR-pQCT presets: there frozen regions sat up to a
  voxel from where a full fit put them). The scanner parameters ($\rho_c$,
  PSF) are re-estimated between passes.
- Converged: a full fit leaves no region (radius 5 voxels) mostly still
  moving one way; frozen vertices count as settled.
  - A vertex is still moving when its last $W = 8$ moves share a sign and
    add up to more than a quarter of a voxel. By chance the fits' scatter
    keeps one sign over $W$ moves once in $2^{W-1} = 128$; with 5 moves (1
    in 16) chance runs clustered into regions at every move on the HR-pQCT
    tibia.
  - Moves that change sign are scatter about its position.
  - Moves that keep one sign but decay, $d_k = d_0 r^k$, have a limit
    $d_n r/(1-r)$ further on, with $r$ the median ratio of consecutive moves;
    the vertex has converged when that is under the floor. Where most of a
    region's moving vertices decay steadily, they are moved to the limit
    (Aitken's $\Delta^2$).
- Stalled: for `stall_iterations` fits (at least $W$) neither the
  displacement nor the number of vertices still moving reached a new low.
- Where the image cuts the bone, the level set treats the cut face as open
  ($\partial\varphi/\partial n = 0$): the cut end follows the bone's
  surface next to it. Faces the bone is not cut by are padded with excluded
  voxels. Only the faces the scanning protocol may cut bone at can be cut
  (`cut_faces`, by default the first and last slices); a side the field of
  view clips the bone at is padded. A listed face is cut where the mask
  meets it over at least half its
  largest section within a few voxels of the face: a cut end continues past
  the face (the sections next to it are as large), a bone that only grazes
  the face meets it over a sliver that widens quickly inwards. The test is
  local, so a femur's shaft cut by the image is a cut end even though its
  section through the condyles is nearly four times as large.

## Starting segmentations

| function | for | how |
|---|---|---|
| `hull_segmentation` | one bone (HR-pQCT radius, tibia) | threshold, median, largest component, convex hull per slice |
| `bone_hulls(closing_radius=4)` | several bones (clinical CT) | per bone: closing with a 4 mm ball, holes filled; keeps wide concavities such as the femoral notch |
| `buie_segmentation` | comparison | dual-threshold method of Buie et al. (2007) |

## Differences from Bonelab

| | Bonelab (Python) | this package |
|---|---|---|
| optimiser | SciPy L-BFGS-B (global), TRF with numerical Jacobian (local) | Gauss–Newton/LM + PCG (global), bounded LM with analytic Jacobian (local) |
| regularised loss | penalty scaled by $\rho_c^2/t_0$ in the loss but $\rho_c^2/t_0^2$ in the gradient | $(\rho_c - \rho_{s0})^2/t_0^2$ in both |
| stopping tests | SciPy's `ftol`, `gtol`, relative to the whole problem | per variable, in units of the noise |
| local residual weights | $\gamma^2$ | $\gamma$, as the global methods |
| $\omega$ neighbours | $k$ including the node | $k$ excluding it, with a distance cut-off |
| smoothing of $m$ | the offset from the input surface | also the input surface's own narrow dents and bumps (`reg_absolute`; 0 by default, as Bonelab; 0.3 in the HR-pQCT presets) |
| surface | PyVista contour + windowed-sinc smoothing | surface nets + Taubin λ\|μ |

## References

- G. M. Treece, A. H. Gee, P. M. Mayhew, K. E. S. Poole, *High resolution
  cortical bone thickness measurement from clinical CT data*, Med. Image
  Anal. 14(3):276–290, 2010.
- G. M. Treece, A. H. Gee, *Independent measurement of femoral cortical
  thickness and cortical bone density using clinical CT*, Med. Image Anal.
  20(1):249–264, 2015.
- N. J. Neeteson, S. K. Boyd, *Advancing Cortical Bone Mapping with global
  optimization*, Comput. Biol. Med., 2025,
  [doi:10.1016/j.compbiomed.2025.110636](https://doi.org/10.1016/j.compbiomed.2025.110636).
- N. J. Neeteson et al., *Automatic segmentation of trabecular and cortical
  compartments in HR-pQCT images using an embedding-predicting U-Net and
  morphological post-processing*, Sci. Rep. 13:252, 2023.
- H. R. Buie et al., *Automatic segmentation of cortical and trabecular
  compartments based on a dual threshold technique for in vivo micro-CT bone
  analysis*, Bone 41:505–515, 2007.
- R. E. Kalman, *A new approach to linear filtering and prediction
  problems*, J. Basic Eng. 82(1):35–45, 1960.
- G. U. Yule, *On a method of investigating periodicities in disturbed
  series*, Phil. Trans. R. Soc. A 226:267–298, 1927; G. Walker, *On
  periodicity in series of related terms*, Proc. R. Soc. A 131:518–532,
  1931.
- R. Dahlhaus, *Fitting time series models to nonstationary processes*,
  Ann. Stat. 25(1):1–37, 1997.
- G. A. Ackerson, K. S. Fu, *On state estimation in switching
  environments*, IEEE Trans. Autom. Control 15(1):10–17, 1970.
- A. P. Dempster, N. M. Laird, D. B. Rubin, *Maximum likelihood from
  incomplete data via the EM algorithm*, J. R. Stat. Soc. B 39(1):1–38,
  1977.
