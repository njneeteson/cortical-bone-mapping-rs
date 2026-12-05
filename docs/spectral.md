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
- The texture is a second-order autoregression, AR(2), which can describe a
  resonance (an oscillation with a typical period) or a smooth fluctuation.
  The noise is a first-order autoregression, AR(1).
- The fit minimises the profile's negative log-likelihood, which a Kalman
  filter evaluates in time proportional to the profile's length. With white
  noise and no texture it is exactly the least squares of the step model.
- The noise and texture are estimated from each scan, from the residuals of a
  step-model fit; nothing is assumed about a population.
- The smoothing and curvature regularisation of the global methods works
  unchanged.
- On the HR-pQCT scan shown here, the library's current estimate switches the
  texture off: the noise is not an AR(1), and the trabecular fluctuation is
  smooth and broadband, not the oscillation the estimator looks for. The
  model then fits the step with correlated noise, which already improves the
  cortex there considerably (sections 8 and 9).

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
step fit's cortex is 2.13 mm. The spectral model's is 2.21 mm. On this
profile the noise and texture do not help, because nothing in a single
profile tells dense subchondral bone from the plate (sections 4 and 9). What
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
exponential decay. It is the model's scanner noise.

The second-order one, AR(2), is

$$
\varepsilon_j = a_1\varepsilon_{j-1} + a_2\varepsilon_{j-2} + \eta_j, \qquad \eta_j \sim \mathcal{N}(0, s^2)
$$

It is the discrete form of a damped oscillator driven by noise: two past
samples are enough to "remember" a phase, so the process can oscillate, but
it can also describe a smooth, non-oscillating fluctuation. It is the model's
trabecular texture.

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
poles approach 1.

![Poles and spectra](../examples/images/spectral_poles.png)

**Figure 3.** (a) Poles of generic AR(2) processes (crosses: resonances of
period 0.8 mm; circles: real poles) and of the scan's trabecular texture,
estimated two ways (section 6): squares, the library's Yule–Walker estimate
from lags 0–2; diamonds, fitted over 1.2 mm of lags. (b) The spectra of the
generic processes and of the scan's textures fitted over 1.2 mm of lags.

On the scan, the two estimates disagree. The library's lags 0–2 put the
poles outside the unit circle ($|z|$ = 1.13 on the plateau, 1.10 on the wall): not a stationary process, so the
texture is switched off. Fitted over 1.2 mm of lags, the poles lie inside,
at a small angle: on the wall a period of 1.19 mm with $r$ = 0.69, on the
plateau a 4.5 mm "period" with $r$ = 0.66. Both are smooth fluctuations
rather than oscillations. Neither spectrum has a peak.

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
| $\nu$ | the scanner noise, an AR(1) | per scan: $\sigma_n^2, \varphi$ |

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
phantoms, section 8).

![The parts of the model](../examples/images/spectral_model.png)

**Figure 4.** The model fitted to figure 1's profile, part by part, with the
plateau's noise and texture fitted over 1.2 mm of lags: the mean, the gate,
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
its own (no regularisation), with the texture fitted over 1.2 mm of lags.

On figure 1's profile (a) both costs have their minimum near 2.2 mm, in the
dense subchondral bone. The spectral cost's shoulder over that bone, near
1.5 mm, is shallower, but not enough to move the minimum. Over the 400
profiles (b, c), each fitted alone, the two models' thicknesses are close:
plateau medians 0.86 mm (step) and 0.94 mm (spectral) against 0.97 mm
provided; wall 0.32 and 0.28 mm against 0.42 mm. A fifth of the plateau's
provided "cortex" is 3–4 mm thick, and both models find such thicknesses
too. A single profile says little about which edge is right; the
regularisation of the global methods adds the neighbours' evidence
(sections 7 and 8).

## 5. Evaluating the cost: the Kalman filter

Computed directly, the likelihood needs the inverse and determinant of an
$n \times n$ matrix per profile: $O(n^3)$ operations, for 100 000 profiles of
100–200 samples, at every iteration of the solver. A Kalman filter computes
exactly the same number in $O(n)$.

**State space.** An autoregression has a short memory. Everything the
past says about the future fluctuation is in a small *state*, here three
numbers:

```math
s_j = \left(\varepsilon_j,\ \varepsilon_{j-1},\ \nu_j\right)^\top, \qquad s_j = F s_{j-1} + q_j, \qquad F = \begin{pmatrix} a_1 & a_2 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & \varphi \end{pmatrix}
```

with $q_j$ the fresh kicks ($\eta_j$, 0, $\xi_j$). The residual is what we
observe of the state: $r_j = y_j - \hat f_j = h_j^\top s_j$ with
$h_j = (g_j, 0, 1)^\top$.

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

with $Q = \mathrm{diag}\left(s^2, 0, \sigma_n^2(1-\varphi^2)\right)$, and the
filter starts from the processes' stationary covariance. The likelihood
factors into one-step predictions (the *prediction error decomposition*):

$$
-\log p(y) = \sum_j \left[\frac{v_j^2}{2 S_j} + \tfrac12 \log S_j\right] + \mathrm{const}
$$

Each sample costs a few operations on 3×3 matrices. Samples without data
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
standardised innovations' is 0.47, and beyond two lags they are
uncorrelated. The model accounts for most of the fluctuation's structure.
What remains at lag one is the noise's shape, which an AR(1) does not
follow (section 9).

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
    A["profiles"] --> B["fit the step model<br/>(in refinement: the previous fit)"]
    B --> C["residuals of every node,<br/>split by its fitted edges"]
    C --> D["soft tissue<br/>(before p − 3σ)"]
    C --> E["cortex<br/>(p + 2σ to e − 2σ)"]
    C --> F["trabecular<br/>(beyond e + 3σ)"]
    D --> G["noise AR(1):<br/>σn² = γ0, φ = γ1/γ0"]
    F --> H["texture AR(2):<br/>Yule–Walker on γ0, γ1, γ2<br/>less the noise's"]
    E --> I["κ² = (cortical variance − σn²)<br/>/ texture variance"]
    G --> H
    H --> J{"a texture trabeculae<br/>could produce?"}
    J -->|yes| K["spectral fit, starting<br/>from the step solution"]
    J -->|no| L["texture off: correlated<br/>noise only"]
    L --> K
    G --> I
    H --> I
```

**Segments.** The residuals of a step-model fit are split into a soft-tissue
segment, a cortical segment and a trabecular segment, each clear of the
blurred edges. Each segment's mean is removed (the step's densities are only
approximate), and the lag-0, 1 and 2 products are summed over all nodes (per
scan) or over each node's neighbours (per node). Removing a mean lowers a
segment's autocovariance by about the variance of that mean, which is added
back from the current estimate over a few rounds.

The step fit matters. An earlier version estimated from the method's start,
one global thickness for all nodes. Where the cortex was thicker than that,
whole cortices landed in the "trabecular" segment, and the texture estimated
was that misfit (an SD of 420 against a noise of 20, a 16 mm period): large
and slow enough to explain any cortex away.

**Noise.** From the soft tissue: $\sigma_n^2 = \gamma_0$ and
$\varphi = \gamma_1/\gamma_0$.

**Texture.** The trabecular segment holds texture and noise. Their
autocovariances add, so the texture's are the trabecular ones less the
noise's, $\gamma^{\varepsilon}_k = \gamma_k - \sigma_n^2\varphi^k$. The AR(2)
follows by solving the Yule–Walker equations, which match its first three
autocovariances:

```math
\begin{pmatrix} \gamma_0 & \gamma_1 \\ \gamma_1 & \gamma_0 \end{pmatrix} \begin{pmatrix} a_1 \\ a_2 \end{pmatrix} = \begin{pmatrix} \gamma_1 \\ \gamma_2 \end{pmatrix}, \qquad s^2 = \gamma_0 - a_1\gamma_1 - a_2\gamma_2
```

**Cortex.** $\kappa^2 = (\gamma_0^{\mathrm{cortex}} - \sigma_n^2) / \gamma_0^{\varepsilon}$,
clamped to $[0, 1]$.

![Estimation on the scan](../examples/images/spectral_estimation.png)

**Figure 7.** The scan's autocovariances (left) and spectra (right), pooled
over 200 profiles per site, measured (dots) and fitted (lines). Dashed: the
library's AR(1) noise, from lags 0–1. Solid: the noise and texture fitted
over 1.2 mm of lags (the dotted line), each with a constant offset for the
mean removal. The grey band marks lags 0–2, all the library's texture
estimate uses.

The library's AR(1) (dashed), from lags 0 and 1, decays far too slowly: its
correlation is 0.79 on the plateau and 0.88 on the wall, while the measured
noise is uncorrelated beyond about 0.2 mm. Subtracted from the trabecular
autocovariances, that excess leaves lags 0–2 that no stationary AR(2) has
(the squares of figure 3), and the texture is switched off. Fitted over
1.2 mm, the noise (SD 128 and 103, correlation 0.59 and 0.67) and the
texture (SD 230 and 164) follow the measured autocovariances closely, but
not the spectra above about 4 cycles/mm, where the measured power keeps
falling and the AR(1)'s levels off.

**When the texture is off.** A texture is accepted only if it is something
trabecular bone could produce. Each rule below came from a failure on real
data:

1. **A stationary AR(2) with positive variance above the noise.** Otherwise
   there is no texture to find. This is the rule that switches the texture
   off on the HR-pQCT scan.
2. **Complex poles: a resonance.** On clinical CT (0.65 mm voxels)
   trabeculae are not resolved, and the trabecular residuals are a slow
   misfit of the plateau. An AR(2) fitted to them had real poles, an SD of
   190–570 HU and $\kappa = 1$. Gated into the cortex, it explained the
   cortex away: one tibia did not converge and left 11.6 cm³ of bone outside
   the surface. Figure 3 shows the weakness of this rule: the HR-pQCT
   texture fitted over 1.2 mm of lags is barely a resonance either. What
   separates the clinical drift from a trabecular texture is its
   correlation length and amplitude relative to the cortex, not whether its
   poles are complex (section 9).
3. **A variance of at most $(\rho_c - \rho_s)^2/4$.** Trabecular density is a
   mixture of marrow (about $\rho_s$) and bone (at most $\rho_c$). By the
   Bhatia–Davis inequality, a quantity between two bounds varies by at most
   a quarter of their squared range. Pooled over a few neighbours (the
   per-node option), the misfit of a dense subchondral plateau passed for
   "textures" with SDs of 500–11 600 HU, at a cortical density of 754 (a
   bound of about 377), and bone Dice fell to 0.63.

A fourth rule, at least two periods in a mean trabecular segment, was tried
and dropped: it switched off the phantoms' genuine texture (a 0.95 mm period
in segments of about 1.2 mm), and an estimate pooled over many segments
does not need each segment to hold whole periods.

With the texture off, the model is still not the step model: its noise is
correlated, which on HR-pQCT already matters a lot (section 8).

## 7. Fitting with regularisation

The global methods fit all nodes at once, adding to the data term a
smoothing penalty (neighbouring nodes should agree) and optionally a
curvature penalty. The spectral model replaces only the data term:

$$
L = \frac{S_\infty}{NM} \sum_i \left[-\log p(y_i) + \log p^{\circ}(y_i)\right] + \lambda L_{\mathrm{smooth}} + \mu L_{\mathrm{curvature}}, \qquad S_\infty = \sigma_n^2 \frac{1 + \varphi}{1 - \varphi}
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
  changes, by $(1-\varphi)/(1+\varphi)$ for a constant offset. Scaling by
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

**Refinement.** Each fit of a refinement re-estimates the noise and the
texture from the previous fit (a fit per node already), with no step
pre-fit. An earlier version re-ran the step fit from the previous spectral
solution; it crawled towards its own optimum, ran out of iterations, and
flagged every refinement as unconverged.

## 8. What it changes

On the [HR-pQCT proximal tibia](examples.md#hr-pqct-proximal-tibia),
refinement of the whole periarticular surface from our own segmentation,
compared with the provided masks in the analysis regions:

| | regularised, step | regularised, spectral |
|---|---:|---:|
| bone Dice | 0.981 | **0.991** |
| trabecular Dice | 0.898 | **0.982** |
| cortex Dice | 0.360 | **0.626** |
| Ct.Th (provided 0.80 mm) | 2.21 mm | 0.44 mm |
| run time (15 moves) | 15 min | 16 min |

The texture is off there (section 6, rule 1), so the gain is the correlated
noise alone: the step model no longer takes the dense subchondral bone as
cortex. The cortex is now too thin, about half the provided plate.

On the [phantoms](examples.md#phantoms), whose trabeculae are regular enough
to be a resonance, refinement from a hull, thickness RMSE against the truth:

| site | regularised, step | regularised, spectral | volumetric |
|---|---:|---:|---:|
| distal radius (texture: period 0.95 mm, $r$ 0.83, $\kappa$ 0.33) | 69 µm | **18 µm** | 27 µm |
| distal tibia (period 0.93 mm, $r$ 0.80, $\kappa$ 0.38) | 102 µm | **27 µm** | 35 µm |
| proximal femur (clinical resolution: texture off) | 167 µm | 192 µm | **138 µm** |
| run time, radius / tibia | 18 / 66 s | 29 / 62 s | 62 / 239 s |

The phantoms show what the texture can do when it is found: a quarter of the
step model's error, better than the volumetric model at a quarter of its
time. Their texture is more regular than the scan's (figure 3), so this is
an upper bound on what to expect from it on real bone. At clinical
resolution there is no texture to use, and the spectral model loses slightly
by dropping the step model's near-surface weights.

**Cost.** The filter's state has three numbers, so a profile's evaluation
is a few small matrix products per sample, still linear in its length. On
the [benchmark](benchmarks.md) cylinder (134 112 nodes, 500 neighbours) the
spectral fit takes about twice the time of the step model, at the same
memory: the smoothing operator dominates both.

## 9. Limitations and next steps

**The noise is not an AR(1).** An AR(1) has an exponential autocorrelation.
The scanner's reconstruction kernel makes the noise smoother than that: its
correlation is higher over the first voxel and then falls faster, and its
spectrum keeps falling at high frequency where an AR(1)'s levels off
(figure 7). Estimated from lags 0 and 1 alone, as the library does, the
AR(1)'s correlation comes out far too high.

![Noise autocorrelation](../examples/images/spectral_noise.png)

**Figure 8.** The scan's soft-tissue autocorrelation along the normals, at
the plateau and the wall, against the AR(1) through lag 1 (the library's
estimate) and the AR(1) fitted over 1.2 mm of lags.

Through lag 1 (the library's estimate) the AR(1) decays far too slowly
and overestimates every longer lag. Fitted over 1.2 mm it follows the
measured correlation from lag 2 on, but not lag 1: the measured correlation
is higher over the first voxel and then falls faster than an exponential,
the shape of a smoothing kernel. In the spectrum the same mismatch shows at
high frequencies (figure 7).

**The texture is not a resonance on this scan.** Along the normals the
trabecular fluctuation is smooth and broadband (figure 2). Fitted over
1.2 mm of lags it is an AR(2) with a small pole angle, closer to a smooth
correlated process than to an oscillation. Rule 2 of section 6 would then
reject even a correct estimate: it was written to exclude the clinical CT's
drift, and a better criterion is the correlation length and amplitude the
texture may have relative to the cortex.

**Yule–Walker sees only lags 0–2.** At one voxel per sample, three lags
span 0.12 mm. They capture the autocovariance's curvature near zero lag,
which the reconstruction and the point spread function smooth, and
Yule–Walker extrapolates from it a process that is not stationary (figure
3). A fit over about one period of lags, as in figures 3–8, or a Whittle fit
of the model's spectrum to the periodogram, is more robust.

**Next**, in order:

1. a noise model that follows the reconstruction kernel (an AR(2) or ARMA
   noise, or the kernel's shape measured per scan);
2. the texture estimated over about one period of lags;
3. the texture's acceptance rule by correlation length and amplitude, not
   by complex poles, re-checked on the clinical knee;
4. then the HR-pQCT examples again, to see what a texture adds over the
   correlated noise.

**Clinical CT.** Without resolved trabeculae the texture is off by design,
and the model is the step model with correlated noise and without the
near-surface weights.

**One profile is short.** A 3–4 mm trabecular segment holds a few
correlation lengths. A per-node texture needs pooling over neighbours, and
pooling over a dense plateau can mislead (rule 3 of section 6). Single
profiles fitted alone can also run away (figure 5): 2 of the 200 plateau profiles and 3 of the 200 wall
profiles end over 2.5 mm thick with the spectral model where the step model
does not. The
regularisation of the global methods is what keeps fits of real surfaces
stable.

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
| likelihood | the probability of the measured profile under the model, as a function of its parameters |
| innovation | the part of a sample the filter could not predict from the samples before it |
| Kalman filter | the recursion that computes the likelihood of a state-space model sample by sample |
| Yule–Walker | the AR's coefficients from its first autocovariances |

## Reproducing the figures

```bash
cd examples
python spectral_illustrations.py /path/to/TRIKNEE TRIKNEE_22_TR_1   # examples/images/spectral_*.png
```

The scan is not public. Figures 2 and 3 also show generic processes. The
figures come from a short NumPy re-implementation of the model (dense
likelihood, Kalman filter, estimation as the library does it and over
1.2 mm of lags), written for illustration; it fits each profile on its own.
The library's Rust implementation is tested to equal the dense likelihood.
The results of section 8 come from the library ([examples](examples.md),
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
