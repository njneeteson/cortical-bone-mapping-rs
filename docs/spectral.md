# The spectral profile model

Cortical bone mapping fits a model to intensity profiles sampled along the
normals of a bone surface. The model has always been deterministic: a blurred
step from soft tissue through the cortex to a trabecular plateau, plus white
noise. At high resolution that is not what a profile looks like. Once the
trabeculae are resolved, the "plateau" fluctuates between bone and marrow, and
the scanner's noise is correlated between neighbouring voxels. The step model
can explain neither, except by moving its edges.

The spectral profile model keeps the step as the profile's *mean* and adds a
statistical description of the fluctuations: how strong they are and over
what distance they stay correlated, in the trabecular bone and in the noise.
Fitting then asks a different question. Least squares asks which edges make
the profile closest to a step. The spectral model asks which edges make the
profile, fluctuations included, most probable.

This page explains how the model works, step by step, for readers who know
image processing but not time-series analysis, on profiles sampled from an
HR-pQCT scan of a proximal tibia. The [method
reference](method.md#spectral-profile-model) has the condensed version, and
[Choosing a method](guide/methods.md) has the option.

**In short**

- The profile is a step, plus a trabecular *texture* that switches on at the
  endosteal edge, plus correlated scanner *noise*. Each is described by its
  autocovariance (equivalently, its power spectrum) with two or three
  numbers.
- The texture is a second-order autoregression, AR(2): a resonance (the
  oscillation between bone and marrow, with a typical period) or a density
  that wanders slowly above and below the trabecular mean (as the dense
  bone under a subchondral plate does), or both. The noise is an AR(2) too,
  which can follow the reconstruction kernel's correlation.
- The fit minimises the profile's negative log-likelihood, which a Kalman
  filter evaluates in time proportional to the profile's length. With white
  noise and no texture it is exactly the least squares of the step model.
- The noise and texture are estimated from each scan, from the residuals of a
  step-model fit; nothing is assumed about a population.
- The smoothing and curvature regularisation of the global methods works
  unchanged.
- On the HR-pQCT scan shown here the texture is on: a slowly wandering
  density under the plateau, an oscillation with a period of about 1.2 mm
  along the wall (section 6). The model fits unsmoothed profiles, and
  refinement holds the noise and texture through a pass (section 7).
- Optionally, the cortex's pores: each cortical sample is bone or pore, a
  hidden two-state chain (section 8).

## 1. The problem

![A sagittal section of the plateau and one of its profiles](../examples/images/spectral_problem.png)

**Figure 1.** (a) A sagittal section through the medial tibial plateau of an
XtremeCT II scan (61 µm voxels; TRIKNEE participant 22, scan 1), with the
provided cortical mask's outline and one profile, sampled along the inward
normal of the provided bone surface from 2 mm outside to 6 mm inside. (b)
The profile, with the step model fitted by least squares, the spectral
model's mean (with the texture fitted to this scan as in section 6) and the
provided cortex (shaded). (c) The residuals of the step fit. Of 200 plateau
profiles, this is the one whose step fit exceeds the provided cortex most,
among those with a provided cortex under 1.5 mm and both fits under 2.5 mm.

The profiles come from two patches of the provided bone surface: the medial
plateau inside the periarticular analysis regions, where the subchondral
plate is thin and the trabecular bone under it dense, and the anterior wall
12 mm above the scan's bottom. The [extension
note](../extension_ideas/spectral_texture_profile.md) shows where they lie
on the bone. The provided masks are a reference, not ground truth: on the
plateau about a fifth of the provided "cortex" is 3–4 mm thick, dense
subchondral bone included (figure 5).

The step model (Treece et al. 2010, and our 2025 global variants) is

$$
\hat f(x) = \rho_s + \frac{\rho_c - \rho_s}{2}\left[1 + \mathrm{erf}\frac{x - p}{\sigma\sqrt2}\right] + \frac{\rho_b - \rho_c}{2}\left[1 + \mathrm{erf}\frac{x - e}{\sigma\sqrt2}\right]
$$

with soft tissue density $\rho_s$, cortical density $\rho_c$, trabecular
density $\rho_b$, blur $\sigma$, and the periosteal and endosteal edges
$p = m - t/2$ and $e = m + t/2$ ($m$ the cortex's middle, $t$ its
thickness). Least squares picks the parameters that minimise
$\sum_j (y_j - \hat f(x_j))^2$, which is the most probable fit if the
residuals are independent with equal variance.

In figure 1(b) the provided cortex is 0.73 mm. Below it lies subchondral
trabecular bone as dense as the plate, about 750 mg HA/cm³ for another
1.5 mm. To a three-level step with one cortical density that is cortex: the
step fit's cortex is 2.13 mm. The spectral model's is 2.17 mm. On this
profile the noise and texture do not help, because nothing in a single
profile tells dense subchondral bone from the plate (sections 4 and 10). What
the spectral model changes is how the fluctuations around the step are
weighed.

The residuals (c) are not independent. In soft tissue they wander together
over a few samples (correlated noise), and beyond the cortex they swing by
several hundred mg HA/cm³ over fractions of a millimetre (the trabeculae).
Both are information the step model throws away: a bright spot inside a
zone that is expected to fluctuate is less evidence of cortex than a bright
spot where only noise is expected.

On whole surfaces the consequence is large. Refined on the plateau, the step
model takes the dense subchondral trabecular bone as cortex: 2.2 mm against
a provided 0.8 mm ([examples](examples.md#hr-pqct-proximal-tibia)).

## 2. Describing fluctuations

We need a way to describe the fluctuations without knowing where each
trabecula is. The standard tools treat the fluctuation $z_j$ (the residual at
sample $j$) as a random process and describe it by statistics that do not
depend on position.

**Autocovariance.** How similar the fluctuation is to itself a lag of $k$
samples later:

$$
\gamma_k = \mathrm{E}\left[z_j z_{j+k}\right], \qquad \rho_k = \gamma_k / \gamma_0
$$

$\gamma_0$ is the variance, and $\rho_k$ the autocorrelation. A process
whose statistics do not change along the profile is *stationary*; its
$\gamma_k$ depends only on the lag.

**Power spectrum.** The same information by frequency: the Fourier transform
of $\gamma_k$, the variance carried by each spatial frequency (cycles/mm).
White noise has a flat spectrum. Smooth, correlated fluctuations have most
of their power at low frequencies. A regular oscillation has a peak at one
over its period.

![Three processes and the scan](../examples/images/spectral_processes.png)

**Figure 2.** Three generic random processes, sampled every 61 µm, and the
scan: a sample path (top), the autocorrelation (middle) and the power
spectrum (bottom). White noise is uncorrelated beyond lag 0. AR(1) noise
decays smoothly. An AR(2) resonance oscillates, and its spectrum peaks at
1/period. Right: the step-fit residuals of figure 1's profile in soft tissue
and in the trabecular zone, and their statistics pooled over 200 plateau
profiles (each segment's mean removed, which pulls the autocorrelations
slightly below zero at long lags).

The scan's column is what the model has to describe:

- **The noise** (soft tissue) is correlated over about 0.15 mm, two or three
  voxels, and its spectrum falls by more than two decades from 1 to
  8 cycles/mm. That is the reconstruction kernel's smoothing.
- **The trabecular zone** carries 3–5 times the noise's power at the lowest
  frequencies, falling to about the noise's by 4 cycles/mm, and stays
  correlated for about 0.5 mm. On these profiles it
  has no spectral peak: along the normals, the trabeculae do not repeat at a
  regular spacing. Their fluctuation is smooth and broadband.

**Autoregressions.** A convenient family of processes is the autoregression,
where each sample is a weighted sum of the previous ones plus a fresh random
kick. The first-order one, AR(1), is

$$
\nu_j = \varphi\nu_{j-1} + \xi_j, \qquad \xi_j \sim \mathcal{N}\left(0,\ \sigma_n^2(1 - \varphi^2)\right)
$$

with variance $\sigma_n^2$ and autocorrelation $\rho_k = \varphi^k$: an
exponential decay. It is too simple for a scanner's noise. A reconstruction
kernel correlates neighbouring voxels more than an exponential does over the
first voxel, and less beyond (figure 8).

The second-order one, AR(2), is

$$
\varepsilon_j = a_1\varepsilon_{j-1} + a_2\varepsilon_{j-2} + \eta_j, \qquad \eta_j \sim \mathcal{N}(0, s^2)
$$

It is the discrete form of a damped oscillator driven by noise: two past
samples are enough to "remember" a phase, so the process can oscillate, but
it can also describe a smooth, non-oscillating fluctuation. It is the model's
trabecular texture, and also its scanner noise
($\nu_j = b_1\nu_{j-1} + b_2\nu_{j-2} + \xi_j$): a pair of real poles close
together gives the kernel's shape, flat at the origin and then falling
faster than an exponential.

**Poles: period and regularity.** The behaviour of an AR(2) is set by the
roots of $z^2 - a_1 z - a_2 = 0$, its *poles*. For a stationary process both
lie inside the unit circle. When they are complex, $z = r e^{\pm i\omega_0}$,
the process is a resonance:

- the period is $T = 2\pi h / \omega_0$ for samples $h$ apart, about
  Tb.Th + Tb.Sp along the profile if the trabeculae repeat regularly;
- the radius $r < 1$ is the *regularity*: near 1, a sharp spectral peak and
  a long, regular oscillation; smaller, a broad peak and an oscillation that
  loses its phase within a period or two;
- $s^2$ sets the contrast.

When the poles are real, or complex with a small angle, the process does not
oscillate: it is a smooth fluctuation whose correlation length grows as the
poles approach 1. Under a subchondral plate that is what the trabecular
density does: denser for a millimetre or two, then less dense deeper down,
which one trabecular density $\rho_b$ cannot fit and the step model takes as
cortex. With two real poles, one fast and one slow, the AR(2) is both kinds
of fluctuation at once.

We measure a fluctuation's reach by its **correlation length**, half its
long-run variance (the spectrum at zero frequency, $\sum_k \gamma_k$) over its
variance, in mm: $\ell$ for an exponential correlation $e^{-|x|/\ell}$, near
zero for a regular oscillation, whose positive and negative lobes cancel.

![Poles and spectra](../examples/images/spectral_poles.png)

**Figure 3.** (a) Poles of generic AR(2) processes (crosses: resonances of
period 0.8 mm; circles: real poles) and of the scan's trabecular textures as
the library estimates them (diamonds; section 6). (b) The spectra of the
generic processes and of the scan's textures.

On the scan the two sites differ. Along the anterior wall the texture is a
broad resonance: a period of 1.22 mm with poles of modulus 0.72, a
correlation length of 0.19 mm. Under the plateau it has two real poles (0.78
and 0.61): no period, a correlation length of 0.36 mm, the slowly wandering
density of the dense subchondral bone. Neither spectrum has a sharp peak.

## 3. The observation model

The spectral model writes a profile as the sum of three parts:

$$
y(x) = \hat f(x; m, t, \sigma, \rho_s, \rho_b) + g(x)\varepsilon(x) + \nu(x)
$$

| part | what it is | parameters |
|---|---|---|
| $\hat f$ | the step model, now the profile's mean | per node: $m, t, \sigma, \rho_s, \rho_b$ (and $\rho_c$ per scan) |
| $\varepsilon$ | the trabecular texture, an AR(2) | per scan (or per node): $a_1, a_2, s^2$ |
| $g$ | the texture's amplitude along the profile | per scan: $\kappa$; per node: the edges $p, e$ |
| $\nu$ | the scanner noise, an AR(2) | per scan: $b_1, b_2$ and its variance $\sigma_n^2$ |

The gate $g$ switches the texture on:

$$
g(x) = \kappa\Phi\left(\frac{x - p}{w}\right) + (1 - \kappa)\Phi\left(\frac{x - e}{w}\right)
$$

$\Phi$ is the standard normal cumulative distribution and $w$ the blur's
width, so $g$ is 0 in soft tissue, $\kappa$ in the cortex and 1 beyond the
endosteal edge, with transitions as smooth as the image's. $\kappa \in [0, 1]$
is the cortex's texture amplitude relative to the trabeculae's: cortical
pores make the cortex fluctuate too. Without it, a porous cortex costs
little to call trabecular, and the fit thins it (we saw this on the
phantoms, section 9).

![The parts of the model](../examples/images/spectral_model.png)

**Figure 4.** The model fitted to figure 1's profile, part by part, with the
plateau's noise and texture as the library estimates them: the mean, the gate,
a random draw of the gated texture, a random draw of the noise, and their
sum next to the measured profile. The draw is not meant to match the profile
sample by sample, only to look like it: the same smoothness and contrast,
switching on at the endosteal edge.

The edges $p$ and $e$ now appear twice: in the mean, where the density
steps, and in the gate, where the texture's amplitude changes. This is the
key to the model. Moving the endosteal edge deeper makes the region between
the old and new edge cortex, so the model then expects *less* fluctuation
there (amplitude $\kappa$ instead of 1). A trabecula in that region is
then a surprise. Leaving it as texture costs little, because the texture is
expected to have bright spots.

## 4. From the model to a cost

With Gaussian processes, the profile is Gaussian with the step as its mean
and a covariance $\Sigma$ built from the texture's and the noise's
autocovariances:

$$
\Sigma_{jk} = g_j g_k \gamma^{\varepsilon}_{|j-k|} + \gamma^{\nu}_{|j-k|}
$$

The fit minimises the negative log-likelihood of the profile:

$$
-\log p(y) = \tfrac12 (y - \hat f)^\top \Sigma^{-1} (y - \hat f) + \tfrac12 \log\det\Sigma + \mathrm{const}
$$

- The first term is a *generalised* least squares. $\Sigma^{-1}$ discounts
  fluctuations the model expects (large, smooth swings in the trabecular
  zone) and weights unexpected ones (the same swings inside the cortex).
  With correlated noise it also discounts a run of samples that all deviate
  together, which least squares counts as many independent errors.
- The second term penalises claiming more variance than needed. Without it
  the fit could switch the texture on everywhere and explain everything.
- With white noise and no texture, $\Sigma = \sigma_n^2 I$, and the cost is
  the step model's least squares divided by $\sigma_n^2$. The spectral model
  contains the step model as a special case.

![The cost against thickness, and the thickness of 400 profiles](../examples/images/spectral_edge.png)

**Figure 5.** (a) The cost of figure 1's profile against the cortical
thickness, periosteal edge held and the other parameters at each model's
fit, scaled to the same range. (b, c) The cortical thickness of 200 plateau
and 200 wall profiles: provided, and fitted by each model, each profile on
its own (no regularisation), with the noise and texture of each site.

On figure 1's profile (a) both costs have their minimum near 2.2 mm, in the
dense subchondral bone. The spectral cost's shoulder over that bone, near
1.5 mm, is shallower, but not enough to move the minimum. Over the 400
profiles (b, c), each fitted alone, the two models' thicknesses are close:
plateau medians 0.86 mm (step) and 0.92 mm (spectral) against 0.97 mm
provided; wall 0.32 and 0.28 mm against 0.42 mm. A fifth of the plateau's
provided "cortex" is 3–4 mm thick, and both models find such thicknesses
too. A single profile says little about which edge is right; the
regularisation of the global methods adds the neighbours' evidence
(sections 7 and 9).

## 5. Evaluating the cost: the Kalman filter

Computed directly, the likelihood needs the inverse and determinant of an
$n \times n$ matrix per profile: $O(n^3)$ operations, for 100 000 profiles of
100–200 samples, at every iteration of the solver. A Kalman filter computes
exactly the same number in $O(n)$.

**State space.** An autoregression has a short memory. Everything the
past says about the future fluctuation is in a small *state*, here four
numbers:

```math
s_j = \left(\varepsilon_j,\ \varepsilon_{j-1},\ \nu_j,\ \nu_{j-1}\right)^\top, \qquad s_j = F s_{j-1} + q_j, \qquad F = \begin{pmatrix} a_1 & a_2 & 0 & 0 \\ 1 & 0 & 0 & 0 \\ 0 & 0 & b_1 & b_2 \\ 0 & 0 & 1 & 0 \end{pmatrix}
```

with $q_j$ the fresh kicks ($\eta_j$, 0, $\xi_j$, 0). The residual is what
we observe of the state: $r_j = y_j - \hat f_j = h_j^\top s_j$ with
$h_j = (g_j, 0, 1, 0)^\top$.

**The recursion.** The filter walks along the profile, keeping a Gaussian
belief about the state (mean $\hat s$, covariance $P$):

```mermaid
flowchart LR
    A["belief about the state<br/>after sample j−1"] -->|"predict:<br/>apply F, add the kicks' variance"| B["prediction of sample j<br/>mean h·ŝ, variance S_j"]
    B -->|"observe r_j"| C["innovation v_j = r_j − h·ŝ<br/>(the surprise)"]
    C -->|"update: correct the belief<br/>by the gain K_j = P h / S_j"| D["belief after sample j"]
    D -->|"next sample"| A
    C -->|"add ½ v²/S + ½ log S"| E["cost"]
```

In equations, for each sample:

$$
\hat s_{j|j-1} = F \hat s_{j-1}, \qquad P_{j|j-1} = F P_{j-1} F^\top + Q
$$

$$
v_j = r_j - h_j^\top \hat s_{j|j-1}, \qquad S_j = h_j^\top P_{j|j-1} h_j
$$

$$
K_j = P_{j|j-1} h_j / S_j, \qquad \hat s_j = \hat s_{j|j-1} + K_j v_j, \qquad P_j = P_{j|j-1} - K_j S_j K_j^\top
$$

with $Q = \mathrm{diag}\left(s^2, 0, s_\nu^2, 0\right)$ ($s_\nu^2$ the noise's kick variance), and the
filter starts from the processes' stationary covariance. The likelihood
factors into one-step predictions (the *prediction error decomposition*):

$$
-\log p(y) = \sum_j \left[\frac{v_j^2}{2 S_j} + \tfrac12 \log S_j\right] + \mathrm{const}
$$

Each sample costs a few operations on 4×4 matrices. Samples without data
(inside an excluded bone) are predicted but not observed.

![The Kalman filter on a profile](../examples/images/spectral_kalman.png)

**Figure 6.** (a) The residuals of figure 1's profile under the spectral fit
(grey), the filter's prediction of each from the samples before it (blue),
and the prediction's ±2 SD band. In soft tissue and the cortex the
prediction follows the previous samples a little (correlated noise) and the
band is the noise's. Where the texture switches on the band widens, and the
prediction follows the slow swings. (b) The standardised innovations. (c)
The autocorrelation in the trabecular zones of the plateau profiles with at
least 30 trabecular samples (175 of 200): residuals, and standardised
innovations.

In the trabecular zones the residuals' lag-one autocorrelation is 0.88; the
standardised innovations' is 0.31, and beyond two lags they are
uncorrelated. The model accounts for most of the fluctuation's structure.
(With an AR(1) noise, the previous version of the model, the innovations'
was 0.47: it could not follow the kernel's shape.)

**Gradients.** The solver also needs the cost's gradient and a curvature
approximation. For the mean's parameters the filter is applied to the
columns of the step model's Jacobian (the gains do not depend on the data).
The edges also move the gate, so their derivatives are carried through the
filter by forward-mode dual numbers. The curvature is the generalised
Gauss–Newton approximation, which is positive semi-definite, as the solver
needs.

## 6. Estimating the noise and the texture

The noise and texture parameters are not fitted node by node with the
edges; they are estimated from the scan first, then held during the fit.
People differ in trabecular thickness, spacing and density, and in cortical
porosity, so nothing is fixed in advance.

```mermaid
flowchart TB
    A["profiles<br/>(unsmoothed)"] --> B["fit the step model<br/>(in refinement: the previous fit)"]
    B --> C["residuals of every node,<br/>split by its fitted edges"]
    C --> D["soft tissue<br/>(before p − 3σ)"]
    C --> E["cortex<br/>(p + 2σ to e − 2σ)"]
    C --> F["trabecular<br/>(beyond e + 3σ)"]
    D --> G["noise AR(2):<br/>least-squares Yule–Walker<br/>over the window of lags"]
    F --> H["texture AR(2):<br/>the same, on the trabecular<br/>autocovariances less the noise's"]
    E --> I["κ: the cortex's variogram<br/>above the noise's, over the texture's"]
    G --> H
    H --> J{"identifiable, and a texture<br/>trabeculae could produce?"}
    J -->|yes| K["spectral fit, starting<br/>from the step solution"]
    J -->|no| L["texture off: correlated<br/>noise only"]
    L --> K
    G --> I
    H --> I
```

**Unsmoothed profiles.** The step model is often fitted to profiles smoothed
along the line (the knee preset smooths them by 3 samples). The spectral
model skips that smoothing: its covariance models the noise's correlation,
and smoothing would only distort the spectrum it estimates. On TR_1 the
smoothed profiles' noise looked like a Gaussian kernel with a correlation
length of 0.4 mm, and the fit took slow misfits for noise (a mean cortex of
2.2 mm). The cortical density $\rho_c$ is still measured on the smoothed
profiles, so it does not depend on the profile model.

**Segments.** The residuals of a step-model fit are split into a soft-tissue
segment, a cortical segment and a trabecular segment, each clear of the
blurred edges. Each segment's mean is removed (the step's densities are only
approximate), and the products of its samples are summed over all nodes (per
scan) or over each node's neighbours (per node), at every lag of a *window*:
lags 0–2, and beyond them the lags with at least half as many products as
lag 0, about half the segments' length (at most 32 samples; at clinical
resolution a segment is a few samples, and the window stays at lags 0–2). A kernel-shaped noise or a broadband
texture shows its shape over many lags, not in the first two. Removing a
mean lowers a segment's autocovariance by about the variance of that mean,
$S/L$ for a segment of $L$ samples ($S$ the long-run variance), which is
added back from the current estimate over a few rounds.

The step fit matters. An earlier version estimated from the method's start,
one global thickness for all nodes. Where the cortex was thicker than that,
whole cortices landed in the "trabecular" segment, and the texture estimated
was that misfit (an SD of 420 against a noise of 20, a 16 mm period): large
and slow enough to explain any cortex away.

**Noise.** An AR(2) fitted to the soft tissue's autocovariances by
least-squares Yule–Walker: the AR's own recursion, which every lag of the
window must satisfy,

$$
\gamma_k = b_1\gamma_{k-1} + b_2\gamma_{|k-2|}, \qquad k = 1, \ldots, K
$$

solved for $b_1, b_2$ by least squares (weighted by the products at each
lag), with the kick variance that gives the measured variance $\gamma_0$.
Classic Yule–Walker uses lags 0–2 only. At one voxel per sample they span
0.12 mm, and they see only the autocovariance's curvature at the origin,
which the reconstruction smooths.

**Texture.** The trabecular segment holds texture and noise. Their
autocovariances add, so the texture's are the trabecular ones less the
noise's, $\gamma^{\varepsilon}_k = \gamma_k - \gamma^{\nu}_k$, and the same
fit gives its AR(2), with real or complex poles.

**Cortex.** $\kappa$ from the cortex's *variogram*,
$V_k = \mathrm{E}\left[(r_j - r_{j-k})^2\right]/2 = \gamma_0 - \gamma_k$, over the first
four lags: $V^{\mathrm{cortex}}_k = \kappa^2 V^{\varepsilon}_k + V^{\nu}_k$,
solved by least squares, clamped to $[0, 1]$. A variogram does not depend on
the segment's mean, and the cortex's segments are too short (a few samples)
for the $S/L$ correction, which there is about twice the true one.

![Estimation on the scan](../examples/images/spectral_estimation.png)

**Figure 7.** The scan's autocovariances (left) and spectra (right), pooled
over 200 profiles per site, measured (dots; the mean removal's bias added
back) and as the library fits them (lines): the AR(2) noise and the AR(2)
texture plus that noise. Dashed: an AR(1) through lag 1, for comparison. The
dotted line marks the end of the window of lags.

The AR(2) noise follows the measured autocovariance (plateau: SD 124,
lag-one correlation 0.73, correlation length 0.10 mm; wall: SD 99, 0.80,
0.14 mm), where an AR(1) through lag 1 decays far too slowly and takes the
noise's slow tail for more than it is. In the spectrum both levels off
above about 5 cycles/mm, where the measured power keeps falling; the
kernel's high frequencies carry little of the cost. The texture plus noise
follows the trabecular autocovariance on the wall (SD 162) and over the
first 0.5 mm on the plateau (SD 244). Beyond that the plateau's measured
autocovariance keeps a slow tail, 10–15% of its variance out to 1.8 mm,
which this single AR(2) does not follow (section 10).

**When the texture is off.** A texture is accepted only if it is something
trabecular bone could produce. Each rule below came from a failure on real
data:

1. **A stationary AR(2) with positive variance above the noise.** Otherwise
   there is no texture to find.
2. **Identifiable: at most a quarter of its variance lost to the segment's
   mean** ($S/L \le \gamma_0/4$, $1/L$ averaged over the segments). Beyond
   that, the texture cannot be told from the trabecular density $\rho_b$
   itself. On clinical CT (0.65 mm voxels) trabeculae are not resolved, and
   the trabecular residuals are a slow misfit of the plateau. An AR(2)
   fitted to them had real poles of 0.97–0.99, an SD of 190–570 HU and
   $\kappa = 1$. Gated into the cortex, it explained the cortex away: one
   tibia did not converge and left 11.6 cm³ of bone outside the surface. A
   resonance, whose lobes cancel, or a density that wanders over a
   millimetre or two of a longer segment, passes.
3. **A variance of at most $(\rho_c - \rho_s)^2/4$.** Trabecular density is a
   mixture of marrow (about $\rho_s$) and bone (at most $\rho_c$). By the
   Bhatia–Davis inequality, a quantity between two bounds varies by at most
   a quarter of their squared range. Pooled over a few neighbours (the
   per-node option), the misfit of a dense subchondral plateau passed for
   "textures" with SDs of 500–11 600 HU, at a cortical density of 754 (a
   bound of about 377), and bone Dice fell to 0.63.

Two earlier rules were dropped. Complex poles (a texture must be a
resonance) excluded the clinical drift, but it also rejected HR-pQCT's
broadband texture and the dense subchondral bone's slow one; rule 2
excludes the drift for the right reason. At least two periods in a mean
trabecular segment switched off the phantoms' genuine texture (a 0.95 mm
period in segments of about 1.2 mm), and an estimate pooled over many
segments does not need each segment to hold whole periods.

With the texture off, the model is still not the step model: its noise is
correlated, which on HR-pQCT already matters a lot (section 9).

## 7. Fitting with regularisation

The global methods fit all nodes at once, adding to the data term a
smoothing penalty (neighbouring nodes should agree) and optionally a
curvature penalty. The spectral model replaces only the data term:

$$
L = \frac{S_\infty}{NM} \sum_i \left[-\log p(y_i) + \log p^{\circ}(y_i)\right] + \lambda L_{\mathrm{smooth}} + \mu L_{\mathrm{curvature}}, \qquad S_\infty = \sum_k \gamma^{\nu}_k = \frac{s_\nu^2}{(1 - b_1 - b_2)^2}
$$

for $N$ nodes of $M$ samples. Two details keep the penalties' weights
meaningful.

- **The noise-only baseline** $\log p^{\circ}$ (the same profile under the
  noise alone) makes the cost zero for a perfect fit of the noise, as for
  least squares.
- **The scale** $S_\infty$ is the noise's *long-run variance*, its spectrum
  at zero frequency. With white noise it is $\sigma_n^2$, and the data term
  is exactly the step model's least squares. With correlated noise, a
  generalised least-squares term carries less information about slow
  changes, by $\sigma_n^2/S_\infty$ for a constant offset. Scaling by
  $S_\infty$ restores the weight least squares gives the slowest
  variations, which are the ones the smoothing penalty competes with. With
  the plain $\sigma_n^2$ the penalties over-smoothed a phantom (thickness
  RMSE 30 µm against under 20 µm).

So $\lambda$, the curvature weight and the solver's stopping tests mean the
same with either profile model. The near-surface residual weights of the
step model ("residual boost") do not apply: the covariance already weights
the samples.

**Per scan or per node.** By default one texture serves the whole scan.
With `spectral_texture="node"` each node gets its own, pooled over its
neighbours within the smoothing's $\sigma$. Both are held during a solve.

**Refinement.** A refinement holds the noise and the texture through a pass,
as it holds the cortical density and the blur: the first fit estimates them
(from its step fit), the fits that follow use them, and the re-fit between
passes estimates them again from the refined surface. The fits between full
ones cover the nodes still moving, a biased few: estimating from them, the
texture's period drifted from 1.45 to 2.9 mm on TR_1, and the surface moved
toward a solution the next full fit disagreed with. With one texture per
node (whose nodes change with the surface) the noise is held and the
textures are re-estimated with it. A warm-started fit (refinement's) needs
no step pre-fit.

## 8. Cortical pores (optional)

A porous cortex is solid bone with holes in it: Haversian canals and, at
the radius and tibia, larger resorption spaces, more of them towards the
endosteal surface. Along a profile a pore is a run of samples that drops
towards the soft tissue's density and comes back: one-sided (never
brighter than bone), deep, and several samples long. The texture's
amplitude in the cortex, $\kappa$, describes the cortex's fluctuation as a
Gaussian, symmetric about the cortical density, so a deep pore is a
surprise in the cortex and costs far less as trabecular bone. The fit then
ends the cortex at the first large pore.

With `spectral_pores=True` each sample of the cortex is either bone or pore:

```mermaid
flowchart LR
    B["bone<br/>y = mean + texture + noise"] -->|"enter: π / ((1 − π) L)"| P["pore<br/>y lowered by c(x)·u, u ~ uniform(0, ρc − ρs)"]
    P -->|"leave: 1/L"| B
    B -->|"stay"| B
    P -->|"stay"| P
```

- The state is a hidden Markov chain along the profile: pores make up a
  fraction $\pi$ of the cortex and are $L$ samples long on average.
- A pore lowers the sample by $c(x) u$, with the depth $u$ uniform between
  0 and the contrast $\rho_c - \rho_s$: a pore filled with soft tissue,
  partly or wholly inside the voxel (partial volume). The filter uses its
  mean $\delta = (\rho_c - \rho_s)/2$ and variance $\tau^2 = (\rho_c - \rho_s)^2/12$.
- $c(x) = \Phi\left(\frac{x - p}{w}\right) - \Phi\left(\frac{x - e}{w}\right)$
  is the cortex's indicator, blurred like the gate. Outside the cortex both
  states predict the same, and the chain has no effect.

**The filter.** With a hidden switch the profile is no longer Gaussian, but
a mixture of Gaussians over every sequence of states, too many to sum. The
filter keeps one Gaussian belief and, at each sample, splits it in two (the
first-order generalised pseudo-Bayesian filter; Ackerson & Fu 1970):

1. predict the state as before, and the chain's prior probability of a pore
   $\alpha_j$ from the previous sample's posterior;
2. the bone state's innovation $(v_j, S_j)$ as before; the pore state's
   $(v_j + c_j\delta, S_j + c_j^2\tau^2)$;
3. the cost is the negative log of their mixture,
   $-\log\left[(1 - \alpha_j) N(v_j; S_j) + \alpha_j N(v_j + c_j\delta; S_j + c_j^2\tau^2)\right]$
   (zero-based by the noise alone, as before);
4. each state updates the belief, and the two are merged by their posterior
   probabilities (means and covariances matched).

The mixture is not linear in the mean, so all derivatives are carried
through the filter by dual numbers in all five parameters. The curvature
block is the Gauss–Newton block of the two states weighted by their
posterior probabilities, that of the expectation–maximisation (EM)
algorithm's surrogate, positive semi-definite as before. With $\pi = 0$ the
filter is the Gaussian one exactly (tested).

**Estimation.** Per scan, with the noise and the texture:

1. the cortical segments' residuals (not mean-removed: $\rho_c$ is the
   cortex's median, close to its bone) are fitted by EM as a mixture of bone,
   $N(0, v)$, and pore, $N(-\delta, v + \tau^2)$, for the fraction $\pi$
   and the bone's variance $v$;
2. $L$ is the mean length of the runs of samples more likely pore than bone
   (the maximum-likelihood mean of a geometric run length). Averaging the
   posterior probabilities instead counts every slight dip as a pore one
   sample long; real pores of 5–10 samples then become improbable, and on
   the tibia this made the pores cost more, not less;
3. the cortical segment is that of the previous fit, which, fitted without
   pores, ends at the first large pore: the porous inner cortex is missing
   from it, and $\pi$ comes out too small. So the fit alternates: estimate
   the pores, fit, estimate them again from the new fit's cortex, until
   $\pi$ and $L$ change by under 5% (at most 5 rounds; on the scans below,
   2);
4. pores are off below 0.5% of the cortex, and $\pi$ is at most a half.

$\kappa$ is still fitted to all the cortex's samples. Fitted to the samples
more likely bone, it fell (0.56 to 0.45 on the tibia below), and the porous
inner cortex then cost more as cortex than without pores.

**On synthetic profiles** drawn from the model (a 1.6 mm cortex, pores 15%
of it, 4 samples long), the mean gradient at the true parameters is about
zero with pores modelled (a thickness bias under 1 µm), and many times
larger without: the Gaussian model takes the pores for a thinner cortex.
The estimate recovers $\pi$ to within 0.05 and $L$ to within a third.

**On the HR-pQCT radius and tibia** ([examples](examples.md#hr-pqct-radius-and-tibia)),
the pores come out at 2% (radius) and 8–9% (tibia) of the cortex, 0.16 and
0.22 mm long; in the provided cortices, 8% and 10% of the voxels are
darker than halfway from the cortex to soft tissue. The refined masks hardly
change: the cortex Dice is within 0.004 of the spectral model's without
pores, Ct.Th within 0.02 mm, and the large pores inside the provided cortex
are labelled cortex as often (98–99% of their voxels on the tibia). Where
the pores would matter most, the porous inner cortex next to the
trabecular region, a pore cannot be told from the marrow between trabeculae
in a single profile, with or without pores in the model; the
regularisation decides there.

The option is off by default. It is meant for a porous cortex at high
resolution; at clinical resolution the pores are not resolved, and on the
knee we do not use it.

## 9. What it changes

On the [HR-pQCT proximal tibia](examples.md#hr-pqct-proximal-tibia),
refinement of the whole periarticular surface from our own segmentation,
compared with the provided masks in the analysis regions:

| | regularised, step | regularised, spectral |
|---|---:|---:|
| bone Dice | 0.974 | 0.970 |
| trabecular Dice | 0.877 | **0.935** |
| cortex Dice | **0.320** | 0.109 |
| Ct.Th (provided 0.80 mm) | 2.31 mm | 0.17 mm |
| run time (60 moves, not converged) | 52 min | 71 min |

The texture is on (per scan: SD 174, period 1.1 mm), and the noise
kernel-shaped (lag-one correlation 0.81, length 0.17 mm). The step
model takes the dense subchondral bone as cortex. The spectral model
first fits a thin plate along the bright subchondral line (after 15 moves:
bone Dice 0.993, cortex Dice 0.553, Ct.Th 0.38 mm), but neither
refinement converges there, and with more moves the spectral plate thins
to a line one or two voxels thick. This is a known limitation, still open:
refinement creeps where the profiles barely fix the edge
([the example](examples.md#hr-pqct-proximal-tibia)). Much of the
disagreement is where the provided cortex reaches 1–3 mm into the dense
subchondral bone, or holds islands of it detached from the plate; the
provided masks are a reference, not ground truth, under articular
surfaces, so the Dice measures agreement, not accuracy.

On the [phantoms](examples.md#phantoms), whose trabeculae are regular enough
to be a resonance, refinement from a hull, thickness RMSE against the truth:

| site | regularised, step | regularised, spectral | volumetric |
|---|---:|---:|---:|
| distal radius (texture: period 1.01 mm, $r$ 0.78, $\kappa$ 0.40) | 69 µm | **14 µm** | 25 µm |
| distal tibia (period 0.82 mm, $r$ 0.85, $\kappa$ 0.43) | 102 µm | 31 µm | **29 µm** |
| proximal femur (clinical resolution: texture off) | 168 µm | 192 µm | **139 µm** |
| run time, radius / tibia | 21 / 53 s | 31 / 70 s | 86 / 262 s |

The phantoms show what the texture can do when it is found: a fifth to a
third of the step model's error, as good as the volumetric model (better
on the radius, 2 µm worse on the tibia) at a quarter of its time or less.
Their texture is more regular than the scan's (figure 3), so this is an
upper bound on what to expect from it on real bone. At clinical resolution there is no texture to use, and the spectral
model loses slightly by dropping the step model's near-surface weights.

**Cost.** The filter's state has four numbers, so a profile's evaluation is
a few small matrix products per sample, still linear in its length. On the
[benchmark](benchmarks.md) cylinder (134 112 nodes, 500 neighbours) the
spectral fit takes about twice the time of the step model, at the same
memory: the smoothing operator dominates both.

## 10. Limitations and next steps

**The noise.** An AR(2) follows the reconstruction kernel's correlation over
the lags that carry the cost (figure 8), but not its spectrum above about
5 cycles/mm, where the measured power keeps falling and the AR(2)'s levels
off. Those frequencies carry little of the cost. An ARMA noise, or the
kernel measured per scan, would follow them too.

![Noise autocorrelation](../examples/images/spectral_noise.png)

**Figure 8.** The scan's soft-tissue autocorrelation along the normals, at
the plateau and the wall (the mean removal's bias added back), against an
AR(1) through lag 1 and the library's AR(2) over the window of lags.

**The texture under the plateau has two scales.** Its autocovariance falls
quickly over the first 0.5 mm and then keeps a slow tail (figure 7). One
AR(2) with real poles follows the first and not the second. A texture of a
resonance plus a slow component (an AR(2) and an AR(1), two more states in
the filter) would follow both, with rule 2 applied to the slow one.

**Refinement where there is no cortex.** Where the trabeculae reach the soft
tissue with almost no cortical shell, a profile barely fixes the
periosteal edge (synthetic profiles: an interquartile range of 0.5 mm per
profile, with either model, unbiased). There the regularisation carries the
edge, and on TR_1 a patch of the tibia's side crept outward by about
0.2 voxel a move into soft tissue, which kept refinement from converging.
That is refinement's numerics (how far a fit moves the surface for a given
change in the data), not the profile model's. At the radius and tibia the
same kind of creep stopped with absolute smoothing (`reg_absolute`) and
without freezing, and every refinement converged; TR_1 has not been run
with them yet.

**Next**, in order:

1. evaluation that does not lean on the provided masks under articular
   surfaces: accuracy against expert-corrected masks and precision over
   repeated scans (the standard sites are compared with their provided
   masks in the [examples](examples.md#hr-pqct-radius-and-tibia));
2. TR_1 refined with absolute smoothing and without freezing;
3. a texture of a resonance plus a slow component;
4. the noise's high frequencies (ARMA or the measured kernel).

**Clinical CT.** Without resolved trabeculae the texture is mostly off (on
the [knee](examples.md#clinical-knee-ct), seven of eight bones), and the
model is the step model with correlated noise, without the near-surface
weights and without profile smoothing. On one tibia the estimate passed as a
weak, slow resonance (a 5.4 mm period, an SD about the noise's): the
plateau's misfit, which rule 2 lets through because its lobes cancel. It
did no harm there, but a rule on the period relative to the trabecular
segment, or on the amplitude relative to the noise, would keep it out.

**One profile is short.** A 3–4 mm trabecular segment holds a few
correlation lengths. A per-node texture needs pooling over neighbours, and
pooling over a dense plateau can mislead (rule 3 of section 6). Single
profiles fitted alone can also run away (figure 5): 2 of the 200 plateau
profiles and 3 of the 200 wall profiles end over 2.5 mm thick with the
spectral model where the step model does not. The regularisation of the
global methods is what keeps fits of real surfaces stable.

**Order.** These are accuracy questions. We made the numerics robust first:
convergence that does not depend on node count or units, and run times
feasible on normal hardware.

## Glossary

| term | meaning here |
|---|---|
| autocovariance $\gamma_k$ | the covariance of a fluctuation with itself $k$ samples later |
| power spectrum | the fluctuation's variance by spatial frequency; the Fourier transform of $\gamma_k$ |
| stationary | statistics that do not change along the profile |
| AR(1), AR(2) | autoregressions: each sample a weighted sum of the previous one or two, plus a random kick |
| pole | a root of the AR's characteristic polynomial; its angle sets a resonance's frequency, its radius the regularity |
| long-run variance | the spectrum at zero frequency: how much the noise moves a profile's mean |
| correlation length | half the long-run variance over the variance, in mm: how far a fluctuation reaches |
| variogram | half the mean squared difference of samples $k$ apart; $\gamma_0 - \gamma_k$, free of the mean |
| likelihood | the probability of the measured profile under the model, as a function of its parameters |
| innovation | the part of a sample the filter could not predict from the samples before it |
| Kalman filter | the recursion that computes the likelihood of a state-space model sample by sample |
| Yule–Walker | the AR's coefficients from its autocovariances; least-squares Yule–Walker uses a window of lags |
| hidden Markov chain | a sequence of unobserved states (bone, pore), each depending only on the one before |
| EM | expectation–maximisation: alternately the states' probabilities given the parameters, and the parameters given those probabilities |

## Reproducing the figures

```bash
cd examples
python spectral_illustrations.py /path/to/TRIKNEE TRIKNEE_22_TR_1   # examples/images/spectral_*.png
```

The scan is not public. Figures 2 and 3 also show generic processes. The
figures come from a short NumPy re-implementation of the model (dense
likelihood, Kalman filter, estimation as the library does it, per site),
written for illustration; it fits each profile on its own.
The library's Rust implementation is tested to equal the dense likelihood.
The results of sections 8 and 9 come from the library ([examples](examples.md),
[benchmarks](benchmarks.md)).

## References

- G. M. Treece, A. H. Gee, P. M. Mayhew, K. E. S. Poole, *High resolution
  cortical bone thickness measurement from clinical CT data*, Medical Image
  Analysis 14(3):276–290, 2010.
- N. J. Neeteson, S. K. Boyd, *Advancing cortical bone mapping with global
  optimization*, Computers in Biology and Medicine, 2025.
- R. E. Kalman, *A new approach to linear filtering and prediction
  problems*, Journal of Basic Engineering 82(1):35–45, 1960.
- G. U. Yule, *On a method of investigating periodicities in disturbed
  series*, Philosophical Transactions of the Royal Society A 226:267–298, 1927.
- P. Whittle, *Hypothesis Testing in Time Series Analysis*, Almqvist &
  Wiksell, 1951.
- G. E. P. Box, G. M. Jenkins, G. C. Reinsel, G. M. Ljung, *Time Series
  Analysis: Forecasting and Control*, 5th ed., Wiley, 2015 (autoregressions,
  their spectra and Yule–Walker).
- J. Durbin, S. J. Koopman, *Time Series Analysis by State Space Methods*,
  2nd ed., Oxford University Press, 2012 (the Kalman filter's likelihood).
- R. Bhatia, C. Davis, *A better bound on the variance*, The American
  Mathematical Monthly 107(4):353–357, 2000.
- R. Dahlhaus, *Fitting time series models to nonstationary processes*,
  The Annals of Statistics 25(1):1–37, 1997.
- G. A. Ackerson, K. S. Fu, *On state estimation in switching
  environments*, IEEE Transactions on Automatic Control 15(1):10–17, 1970.
- A. P. Dempster, N. M. Laird, D. B. Rubin, *Maximum likelihood from
  incomplete data via the EM algorithm*, Journal of the Royal Statistical
  Society B 39(1):1–38, 1977.
