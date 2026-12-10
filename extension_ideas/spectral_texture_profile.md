# A spectral texture model of the profile

Implemented (2026-12-04) as the spectral profile model of the global 1D
methods, `profile_model="spectral"` (`crates/cortical-bone-mapping/src/fit/spectral/`;
docs: `docs/spectral.md`, and Method, "Spectral profile model"). As built
(updated 2026-12-08):
- the texture is an AR(2) with the blur folded in (no PSF lags in the
  state), with real or complex poles (a slow wander or a resonance), and the
  noise an AR(2) too, so the Kalman state has four dimensions;
- optional cortical pores (`spectral_pores`): a hidden bone/pore chain in
  the cortex, filtered by a first-order generalised pseudo-Bayesian filter;
- the texture is estimated per scan or per node from the residuals of a
  step-model fit, and held during each solve; the spectral fit starts from
  that fit;
- the cortex carries the texture at a relative amplitude $\kappa$ (its
  pores): with a texture-free cortex the fit thinned porous cortices into the
  textured zone;
- the data term is scaled by the noise's long-run variance so the penalties
  keep their weights.

Still open: per-node texture as fitted fields (optimised jointly), and the 3D
(volumetric) version below. Recorded 2026-12-03. Figures from
`spectral_texture_profile.py` on an XtremeCT II proximal tibia (TRIKNEE,
participant 22, right tibia, scan 1; used with the participant's
permission, not in the repository).

## The idea

The profile model is deterministic: a blurred step from soft tissue through
the cortex to one trabecular density, plus white noise. At HR-pQCT resolution
the trabecular zone is not a constant but an oscillation between bone and
marrow, whose density, thickness and spacing vary over the bone and with
depth. The proposal is one model in the intensity domain whose trabecular
zone is described by its spectrum, so that the oscillations are expected
(and cheap to explain) where trabeculae are, and the fit can estimate their
spectral parameters as fields over the surface, like $m$ and $t$.

## The model

The density along a profile is a mean and a random fluctuation, blurred by
the scanner and observed with noise:

$$
\rho(x) = \mu(x; m, t, \rho_s, \rho_c, \rho_b) + \varepsilon(x),
\qquad y = h * \rho + n .
$$

The mean $\mu$ is the usual step: $\rho_s$ outside, $\rho_c$ on
$[m - t/2, m + t/2]$, $\rho_b$ beyond (the trabecular zone's average,
related to BV/TV). The fluctuation $\varepsilon$ is zero in soft tissue and
cortex and, in the trabecular zone, a random oscillation with power spectrum
$S(f)$. The profile is then Gaussian, $y \sim \mathcal{N}(H\mu, \Sigma)$,
with

$$
\Sigma = H W C W H^\top + \sigma_n^2 R ,
$$

$H$ the blur, $W$ the indicator of the trabecular zone (switching on at the
endosteal edge $m + t/2$), $C$ the trabecular autocovariance (the inverse
Fourier transform of $S$) and $R$ the correlation of the scanner noise. The
fit minimises one negative log-likelihood,

$$
-\log L = \tfrac12 (y - H\mu)^\top \Sigma^{-1} (y - H\mu) + \tfrac12 \log\det\Sigma ,
$$

in which $m$ and $t$ enter twice: through the mean (where the density steps)
and through the covariance (where the texture switches on). The current model
is the special case $S = 0$, $R = I$: $\Sigma = \sigma^2 I$ and least squares.
Multiplying by $\Sigma^{-1}$ is a whitening filter that, inside the
trabecular zone, suppresses the frequencies where trabeculae are expected.

### The oscillation as a filter

A dense $\Sigma$ per profile (about $165 \times 165$ at 61 µm over 10 mm) is
feasible but slow. A trabecular process with a short filter makes it
$O(n)$: a second-order autoregression,

$$
\varepsilon_i = a_1 \varepsilon_{i-1} + a_2 \varepsilon_{i-2} + \eta_i,
\qquad \eta_i \sim \mathcal{N}(0, s^2),
$$

with the one-sided spectral density, at sampling rate $f_s$,

$$
S(f) = \frac{2 s^2 / f_s}{\left|1 - a_1 e^{-2\pi i f / f_s} - a_2 e^{-4\pi i f / f_s}\right|^2} .
$$

Its poles $r e^{\pm i\omega_0}$ give the oscillation's period
$2\pi/(\omega_0 f_s)$ (about $\mathrm{Tb.Th} + \mathrm{Tb.Sp}$ projected on
the profile) and its regularity $r$ (towards 1, regular spacing); $s^2$ is
its contrast. Parameters that vary with depth make the process locally
stationary (Dahlhaus 1997): a dense layer under a subchondral plate is
trabecular bone with a higher mean and contrast, not cortex. The scanner
noise gets its own short filter, measured in soft tissue (it is far from
white; below).

The profile is then a state-space model with one regime per zone (noise only
in soft tissue and cortex, the oscillator added in the trabecular zone), the
blur in the observation equation (lagged densities in the state, over the
PSF's width, about 6 samples here), and a Kalman filter evaluates
$-\log L$ exactly in $O(n)$.

### Implementation sketch

- A profile model beside the current one (`model.rs`): per node $m$, $t$,
  $\rho_s$, $\rho_b$ and the oscillator's period, regularity and contrast;
  $\rho_c$, the PSF and the noise's filter per scan, as now.
- The cost: the Kalman negative log-likelihood per profile, the zones'
  boundaries switched softly (about one sample) so that it is differentiable
  in $m$ and $t$; gradients by differentiating the Kalman recursion
  (adjoint, or forward-mode dual numbers: a few parameters per node).
- The solver: Fisher scoring in place of Gauss–Newton. The Fisher information
  is positive definite like $J^\top J$ and fits the same damped, block-
  preconditioned conjugate gradients; the oscillator's parameters become
  regularised fields like the densities.
- The volumetric model, later: in 3D the counterpart is a Gaussian Markov
  random field with an oscillating covariance and a sparse precision (the
  SPDE approach, Lindgren et al. 2011), on the band's voxels.

## What the profiles look like

Two patches of the provided bone mask's surface: the medial plateau inside the
periarticular analysis regions, and the anterior wall 12 mm above the scan's
bottom. At about 20 000 nodes each, the image and the provided labels are
sampled along the inward normal, at the voxel spacing, from 2 mm outside to
6 mm inside.

![Where the profiles come from](images/spectral_context.png)

*The provided bone surface (cortex and trabecular masks, every 4th voxel,
translucent) with every 120th sampled profile of each patch, from 2 mm
outside to 6 mm inside along the inward normal. Red: the medial plateau,
inside the periarticular analysis region; blue: the anterior wall, 12 mm
above the scan's bottom.*

![Profiles](images/spectral_profiles.png)

*Three profiles per site; shaded, the provided cortex and trabecular zones
(median depths). The provided cortex is 0.91 mm thick on the plateau and
0.42 mm on the wall (medians).*

![Spectra](images/spectral_segments.png)

*Top: power spectra of the soft-tissue, cortical (plateau only: elsewhere
under 1 mm) and trabecular segments, averaged over the profiles, with the
AR(2) spectrum fitted to the trabecular segments (Yule–Walker on their mean
autocovariance). Bottom: the cortical and trabecular spectra over the soft
tissue's.*

![Spectrogram and local variance](images/spectral_spectrogram.png)

*Top: the mean power spectrum of a 1 mm window sliding along the normal.
Bottom: the local variance (linear trend removed, 0.4 mm windows) over the
soft tissue's. Lines: the median provided periosteal (solid) and endosteal
(dashed) depths.*

## What the figures say

These are observations on **one scan of one person**. Cortical and trabecular
density, trabecular spacing and thickness all differ between people (and
between sites and with age and disease), so none of the values below is a
constant of the method: the model's spectral parameters, like its densities,
are fitted per scan and per node, and the conclusions need checking across
many people before they shape the design.

- **Trabeculae are bright.** On the plateau, trabeculae within a few mm of
  the plate reach 1000–1200 mg HA/cm³, as bright as the plate itself: the
  mean density alone cannot place the endosteal edge there, which is the
  failure of the current model on this scan.
- **The noise is far from white.** The soft tissue's spectrum falls by about
  2.5 decades from 1 to 8 cycles/mm: the reconstruction correlates
  neighbouring voxels (about 0.7). The noise needs its own spectral model;
  an AR(2) for the trabeculae alone flattens at high frequency where the data
  keep falling.
- **The trabecular texture is a broad resonance over that noise.** Both sites
  fit the same AR(2) period, 0.79 mm along the normal, with pole radii 0.75
  (plateau) and 0.80 (wall): a low, wide peak. The trabecular spectrum
  exceeds the noise by 3–5 times below about 2 cycles/mm and by about 1.5
  times above.
- **The plate is not homogeneous either.** On the plateau the local variance
  rises to about 1.8 times the noise just below the surface and stays there
  through the provided plate and the trabecular zone alike; the plate's
  spectrum (1 mm segments) is like the trabecular one. At 61 µm the
  subchondral plate is porous or partly resolved, or the provided plate
  includes trabecular bone. So the endosteal edge is not simply "where the
  texture switches on" under an articular surface, and a variance-only model
  (`trabecular_texture_profile.md`, idea 1) would not separate them there. On
  the wall the variance peak at the surface is the edge itself (a step a
  linear trend cannot remove).
- **One profile is short.** A 1 mm window holds 16 samples, a frequency
  resolution of 1 cycle/mm, about the trabecular peak's own frequency: the
  spectrogram cannot show the texture switching on, and a single profile's
  3.5 mm trabecular segment holds only about four periods. Fitting the
  texture per node will need pooling over neighbouring profiles (regularised
  fields), or the 3D neighbourhoods of the volumetric model.

## Open questions

- Whether the figures' picture holds across people: subjects and
  participants with low and high trabecular density, thin and thick
  trabeculae and cortices, at the knee and at the radius and tibia (the
  model must work across that whole range, with every such quantity
  fitted).

- Whether the plate's own texture differs from the trabeculae's in
  frequency or orientation (3D), if not in variance along a profile: a 3D
  local spectrum over a patch of surface, in the band's (closest point,
  depth) coordinates.
- Whether a deeper texture model (mean, contrast and period varying with
  depth) can place a plate that is itself textured, or whether the
  subchondral plate needs a model of its own (a porous cortex).
- Identifiability of $t$ against the onset of the texture when the plate is
  a few voxels thick; how the noise's correlation trades off against the
  trabecular spectrum.
- Gaussian is an approximation for a two-phase (bone or marrow) medium, and
  a profile crosses trabeculae obliquely, so the fitted period is a
  projection, not Tb.Sp.

## References

- P. Whittle, *Estimation and information in stationary time series*, Arkiv
  för Matematik 2(5):423–434, 1953.
- R. Dahlhaus, *Fitting time series models to nonstationary processes*,
  Annals of Statistics 25(1):1–37, 1997.
- F. Lindgren, H. Rue, J. Lindström, *An explicit link between Gaussian
  fields and Gaussian Markov random fields: the stochastic partial
  differential equation approach*, Journal of the Royal Statistical Society
  B 73(4):423–498, 2011.
- G. M. Treece, A. H. Gee, P. M. Mayhew, K. E. S. Poole, *High resolution
  cortical bone thickness measurement from clinical CT data*, Medical Image
  Analysis 14(3):276–290, 2010.
- N. J. Neeteson, S. K. Boyd, *Advancing Cortical Bone Mapping with global
  optimization*, Computers in Biology and Medicine, 2025,
  doi:10.1016/j.compbiomed.2025.110636.
