# A profile model that knows trabecular bone is not uniform

*Idea for future work (not implemented). Recorded 2026-11-27, after the
HR-pQCT proximal tibia example. See also `spectral_texture_profile.md`, which
develops idea 2 into a single likelihood and measures what HR-pQCT profiles
look like in frequency.*

## The problem

The profile model (Treece et al. 2010; ours, Neeteson & Boyd 2025) is a
blurred three-level step: soft tissue $\rho_s$, cortex $\rho_c$ over thickness
$t$, then one trabecular density $\rho_b$ inwards. At clinical resolution the
PSF averages trabecular bone into something close to a constant, and the
model holds. At HR-pQCT resolution (61 µm voxels, PSF $\sigma \approx 0.12$ mm)
individual trabeculae (about 0.1–0.3 mm thick, 0.5–1 mm apart) are resolved,
and the interior of the profile oscillates between bone and marrow.

Under the knee's articular surfaces this breaks the model. The subchondral
plate is thin (about 0.2–0.8 mm), and right beneath it lies dense subchondral
trabecular bone. A single $\rho_b$ cannot be both the marrow-rich deep
trabecular bone and the dense bone just under the plate, so the fit absorbs
the dense trabeculae into the cortex. On TRIKNEE TR_1 the 1D regularised fit
gives a cortex two to three times deeper than the provided subchondral plate
(Ct.Th 2.21 mm against 0.80 mm in the periarticular regions; examples page,
"HR-pQCT proximal tibia"). The radius and tibia shafts, with a thick compact
cortex over sparse trabeculae, suffer much less, so a site may need its own
model.

## Ideas

### 1. Mean and variance: cortex is homogeneous, trabecular bone is not

The physical distinction that matters here is texture, not mean density:
compact cortex is nearly uniform (only scanner noise), trabecular bone
alternates between bone and marrow. Model both the mean and the variance of
the profile:

$$
y(x) \sim \mathcal{N}\big(f(x;\, m, t, \rho_s, \rho_c, \rho_b, \sigma),\; v(x)\big),
\qquad
v(x) = \sigma_n^2 + \sigma_{tb}^2\, \Phi\!\left(\frac{x - e}{s}\right),
\qquad e = m + \tfrac{t}{2},
$$

$\sigma_n^2$ the noise variance (measured in soft tissue, as the reliability
outputs already do), $\sigma_{tb}^2$ the trabecular texture variance after the
PSF, $s$ a transition width (the PSF), $e$ the endosteal edge. Fit by maximum
likelihood:

$$
-\log L = \sum_x \left[ \frac{\big(y(x) - f(x)\big)^2}{2\, v(x)} + \tfrac12 \log v(x) \right].
$$

The endosteal edge $e$ is then where the variance switches on, which dense
subchondral trabeculae cannot fake: they raise the mean but also the
variance. $m$ stays the periosteal edge of the mean model. This is a small
change (two parameters, $\sigma_{tb}$ and $s$, possibly fixed per scan), it
keeps $m$ and $t$ as the outputs, and the Gauss–Newton machinery generalises
(iteratively reweighted least squares for the variance part).

**Measured since** (`spectral_texture_profile.md`): on the TR_1 plateau the
local variance is about 1.8 times the noise through the provided subchondral
plate and the trabecular zone alike. There the plate is not homogeneous at
61 µm, and this idea alone would not separate them along 1D profiles. That
is one scan of one person; whether it holds across people (who differ in
cortical and trabecular density, thickness and spacing) is open.

### 2. A spectral profile model

Go further and model the interior's spatial spectrum. Along a profile (or,
better, in the 3D neighbourhood the volumetric model already uses), the
trabecular region's fluctuations have a power spectrum peaked near
$1/(\mathrm{Tb.Th} + \mathrm{Tb.Sp})$ (about 1–3 cycles/mm), shaped by the
PSF's transfer function $|H(k)|^2$; the cortex's fluctuations are the noise
only:

$$
S(x, k) = \sigma_n^2 + |H(k)|^2\, \sigma_{tb}^2\, P_{tb}(k;\, \mathrm{Tb.Th}, \mathrm{Tb.Sp})\, \mathbf{1}[x > e],
$$

$P_{tb}$ from a stationary random two-phase medium with the given thickness
and spacing (e.g. a Boolean or Gaussian-level-cut model). The local spectrum
(short-time Fourier or wavelet transform of the profile) is compared with
$S(x, k)$, jointly with the mean profile. This links the fit to physical
microarchitecture (Tb.Th, Tb.Sp, comparable with local thickness of the masks,
Whittier et al. 2020) and could estimate them as by-products. It is heavier:
spectra need windows of several trabecular periods (about 2–3 mm), which
blurs $e$ unless the mean model still places the edges.
`spectral_texture_profile.md` replaces the windows by one likelihood with an
autoregressive (filter) model of the texture.

### 3. A depth-dependent trabecular density

A cheaper, purely mean-based alternative: let the trabecular density decay
with depth below the endosteal edge,

$$
\rho_b(x) = \rho_{b,\infty} + (\rho_{b,0} - \rho_{b,\infty})\, e^{-(x - e)/\lambda},
$$

so dense subchondral trabecular bone is explained as trabecular bone near the
plate rather than as cortex. Two more parameters per node (or $\lambda$ per
scan). It does not use the texture, so a dense, thin layer of trabeculae and
a thick plate remain hard to tell apart.

### 4. Site-specific models

The knee's subchondral plate and the radius/tibia shaft cortex differ enough
that a preset may need to choose the model, not only its parameters: the
three-level step where the cortex is thick and compact, a texture model
under articular surfaces.

## Open questions

- Correlated noise (HR-pQCT: about 0.7 between neighbouring voxels) is
  itself texture; the variance model must separate it from trabeculae
  ($\sigma_n^2$ and its correlation measured in soft tissue).
- Identifiability of $\sigma_{tb}$ and $s$ per node from one profile; probably
  per scan or smoothed fields, as the PSF is.
- Whether the volumetric model's 3D neighbourhoods make the variance (or the
  spectrum) much better determined than 1D profiles.
- The reference: Buie et al. (2007)-style dual-threshold masks place the
  endosteal boundary by morphology; compare against those and against local
  thickness of the provided cortex near the plateaus.

## References

- G. M. Treece, A. H. Gee, P. M. Mayhew, K. E. S. Poole, *High resolution
  cortical bone thickness measurement from clinical CT data*, Medical Image
  Analysis 14(3):276–290, 2010.
- G. M. Treece, A. H. Gee, *Independent measurement of femoral cortical
  thickness and cortical bone density using clinical CT*, Medical Image
  Analysis 20(1):249–264, 2015.
- H. R. Buie, G. M. Campbell, R. J. Klinck, J. A. MacNeil, S. K. Boyd,
  *Automatic segmentation of cortical and trabecular compartments based on a
  dual threshold technique for in vivo micro-CT bone analysis*, Bone
  41(4):505–515, 2007.
- R. M. Haralick, K. Shanmugam, I. Dinstein, *Textural features for image
  classification*, IEEE Transactions on Systems, Man, and Cybernetics
  3(6):610–621, 1973.
- D. E. Whittier, S. K. Boyd, A. J. Burghardt, et al., *Guidelines for the
  assessment of bone density and microarchitecture in vivo using
  high-resolution peripheral quantitative computed tomography*, Osteoporosis
  International 31:1607–1627, 2020.
- N. J. Neeteson, S. K. Boyd, *Advancing Cortical Bone Mapping with global
  optimization*, Computers in Biology and Medicine, 2025,
  doi:10.1016/j.compbiomed.2025.110636.
