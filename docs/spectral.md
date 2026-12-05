# The spectral profile model

Cortical bone mapping fits a model to intensity profiles sampled along the
normals of a bone surface. The model has always been deterministic: a blurred
step from soft tissue through the cortex to a trabecular plateau, plus white
noise. At high resolution that is no longer what a profile looks like. Once
the trabeculae are resolved, the "plateau" swings between bone and marrow,
and the step model can explain those swings only by moving its edges.

The spectral profile model keeps the step as the profile's *mean* and adds a
statistical description of the swings: their typical period, how regular they
are and how strong. Fitting then asks a different question. Least squares asks
which edges make the profile closest to a step. The spectral model asks which
edges make the profile, including its oscillation, most probable.

This page explains how the model works, step by step, for readers who know
image processing but not time-series analysis. The [method
reference](method.md#spectral-profile-model) has the condensed version, and
[Choosing a method](guide/methods.md) has the option.

**In short**

- The profile is a step, plus a trabecular *texture* that switches on at the
  endosteal edge, plus correlated scanner *noise*. Each is described by its
  autocovariance (equivalently, its power spectrum) with two or three
  numbers.
- The texture is a second-order autoregression, AR(2): one resonance whose
  frequency is the trabecular period along the profile. The noise is a
  first-order autoregression, AR(1).
- The fit minimises the profile's negative log-likelihood, which a Kalman
  filter evaluates in time proportional to the profile's length. With white
  noise and no texture it is exactly the least squares of the step model.
- The noise and texture are estimated from each scan, from the residuals of a
  step-model fit; nothing is assumed about a population.
- The smoothing and curvature regularisation of the global methods works
  unchanged.

## 1. The problem

![A synthetic section and one of its profiles](../examples/images/spectral_problem.png)

*Figure 1. (a) A synthetic section: a cortex of varying thickness, with
pores, over a trabecular network (BV/TV 0.2), blurred by a 0.08 mm point
spread function, with correlated noise, at HR-pQCT resolution. (b) The
profile along the orange line, sampled every voxel (61 µm), with the
step-model fit by least squares and the spectral model's mean. (c) The
residuals of the step fit. This profile is the one of the section's 99 where
the two models' thickness errors differ most.*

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

In figure 1(b) a trabecula lies about 0.2 mm under the endosteal edge. To
least squares it looks like more cortex: extending the cortex towards it,
and blurring the edge, removes a large residual, which the trabecular
plateau, one constant, cannot. The step fit's cortex is 0.95 mm, against a
true 0.61 mm. Its residuals (c) are not
independent. They oscillate with a period of about 1 mm, the trabecular
spacing. That oscillation is information the step model throws away: a
bright spot that is part of a regular oscillation is probably a trabecula,
not cortex.

The same happens on real scans. On the proximal tibia of an HR-pQCT scan the
step model takes the dense subchondral trabecular bone as cortex: 2.2 mm
against a provided 0.8 mm (see the [examples](examples.md#hr-pqct-proximal-tibia),
and the [extension note](../extension_ideas/spectral_texture_profile.md) for
the scan's spectra).

## 2. Describing fluctuations

We need a way to describe "an oscillation of about 1 mm period" without
knowing where each trabecula is. The standard tools treat the fluctuation
$z_j$ (the residual at sample $j$) as a random process and describe it by
statistics that do not depend on position.

**Autocovariance.** How similar the fluctuation is to itself a lag of $k$
samples later:

$$
\gamma_k = \mathrm{E}\left[z_j\, z_{j+k}\right], \qquad \rho_k = \gamma_k / \gamma_0
$$

$\gamma_0$ is the variance, and $\rho_k$ the autocorrelation. A process
whose statistics do not change along the profile is *stationary*; its
$\gamma_k$ depends only on the lag.

**Power spectrum.** The same information by frequency: the Fourier transform
of $\gamma_k$, the variance carried by each spatial frequency (cycles/mm).
White noise has a flat spectrum. Smooth, correlated noise has most of its
power at low frequencies. A trabecular texture has a peak at one over its
period.

![Three processes](../examples/images/spectral_processes.png)

*Figure 2. Three random processes, sampled every 61 µm: a sample path (top),
its autocorrelation (middle) and its power spectrum (bottom). White noise is
uncorrelated beyond lag 0. AR(1) noise decays smoothly. An AR(2) resonance
oscillates, and its spectrum peaks at 1/period.*

**Autoregressions.** A convenient family of processes is the autoregression,
where each sample is a weighted sum of the previous ones plus a fresh random
kick. The first-order one, AR(1), is

$$
\nu_j = \varphi\,\nu_{j-1} + \xi_j, \qquad \xi_j \sim \mathcal{N}\left(0,\ \sigma_n^2(1 - \varphi^2)\right)
$$

with variance $\sigma_n^2$ and autocorrelation $\rho_k = \varphi^k$: a
smooth decay. It is our model of the scanner noise, which the reconstruction
and the interpolation of the profiles correlate over neighbouring samples.

The second-order one, AR(2), is

$$
\varepsilon_j = a_1\,\varepsilon_{j-1} + a_2\,\varepsilon_{j-2} + \eta_j, \qquad \eta_j \sim \mathcal{N}(0, s^2)
$$

It is the discrete form of a damped oscillator driven by noise: two past
samples are enough to "remember" a phase, so the process can oscillate. It
is our model of the trabecular texture.

**Poles: period and regularity.** The behaviour of an AR(2) is set by the
roots of $z^2 - a_1 z - a_2 = 0$, its *poles*. When they are complex,
$z = r e^{\pm i\omega_0}$, the process is a resonance:

- the period is $T = 2\pi h / \omega_0$ for samples $h$ apart, the
  trabecular spacing along the profile (about Tb.Th + Tb.Sp, longer where
  the profile crosses the trabeculae obliquely);
- the radius $r < 1$ is the *regularity*: near 1, a sharp spectral peak and
  a long, regular oscillation; smaller, a broad peak and an oscillation that
  loses its phase within a period or two;
- $s^2$ sets the contrast.

When the poles are real the process does not oscillate. It is a slow drift,
which matters later (section 6).

![Poles and spectra](../examples/images/spectral_poles.png)

*Figure 3. (a) The poles of four AR(2) resonances (crosses) and of a drift
(circles, real poles). (b) Their spectra. The angle $\omega_0$ places the
peak, the radius $r$ sets its sharpness; real poles give no peak at all.*

Two or three numbers per process are enough because the texture's spectrum
is, to a first approximation, a single broad peak. Richer models (higher
orders, a texture that changes with depth) are possible in the same
framework, but each extra number has to be estimated from the scan.

## 3. The observation model

The spectral model writes a profile as the sum of three parts:

$$
y(x) = \hat f(x;\, m, t, \sigma, \rho_s, \rho_b) + g(x)\,\varepsilon(x) + \nu(x)
$$

| part | what it is | parameters |
|---|---|---|
| $\hat f$ | the step model, now the profile's mean | per node: $m, t, \sigma, \rho_s, \rho_b$ (and $\rho_c$ per scan) |
| $\varepsilon$ | the trabecular texture, an AR(2) | per scan (or per node): $a_1, a_2, s^2$ |
| $g$ | the texture's amplitude along the profile | per scan: $\kappa$; per node: the edges $p, e$ |
| $\nu$ | the scanner noise, an AR(1) | per scan: $\sigma_n^2, \varphi$ |

The gate $g$ switches the texture on:

$$
g(x) = \kappa\,\Phi\left(\frac{x - p}{w}\right) + (1 - \kappa)\,\Phi\left(\frac{x - e}{w}\right)
$$

$\Phi$ is the standard normal cumulative distribution and $w$ the blur's
width, so $g$ is 0 in soft tissue, $\kappa$ in the cortex and 1 beyond the
endosteal edge, with transitions as smooth as the image's. $\kappa \in [0, 1]$
is the cortex's texture amplitude relative to the trabeculae's: cortical
pores make the cortex fluctuate too. Without it, a porous cortex costs
little to call trabecular, and the fit thins it (we saw this on the
phantoms, section 8).

![The parts of the model](../examples/images/spectral_model.png)

*Figure 4. The fitted model of figure 1's profile, part by part: the mean,
the gate, a random draw of the gated texture, a random draw of the noise,
and their sum next to the measured profile. The draw is not meant to match
the profile sample by sample, only to look like it: an oscillation of the
same period and contrast, starting at the endosteal edge.*

The edges $p$ and $e$ now appear twice: in the mean, where the density
steps, and in the gate, where the texture's amplitude changes. This is the
key to the model. Moving the endosteal edge deeper makes the region between
the old and new edge cortex, so the model then expects *less* fluctuation
there (amplitude $\kappa$ instead of 1). A trabecula in that region is
then a surprise. Leaving it as texture costs almost nothing, because
textures are expected to have bright spots.

## 4. From the model to a cost

With Gaussian processes, the profile is Gaussian with the step as its mean
and a covariance $\Sigma$ built from the texture's and the noise's
autocovariances:

$$
\Sigma_{jk} = g_j\, g_k\, \gamma^{\varepsilon}_{|j-k|} + \gamma^{\nu}_{|j-k|}
$$

The fit minimises the negative log-likelihood of the profile:

$$
-\log p(y) = \tfrac12 (y - \hat f)^\top \Sigma^{-1} (y - \hat f) + \tfrac12 \log\det\Sigma + \mathrm{const}
$$

- The first term is a *generalised* least squares. $\Sigma^{-1}$ discounts
  fluctuations the model expects (an oscillation of the right period in the
  trabecular zone) and weights unexpected ones (the same oscillation inside
  the cortex).
- The second term penalises claiming more variance than needed. Without it
  the fit could switch the texture on everywhere and explain everything.
- With white noise and no texture, $\Sigma = \sigma_n^2 I$, and the cost is
  the step model's least squares divided by $\sigma_n^2$. The spectral model
  contains the step model as a special case.

![The cost against thickness](../examples/images/spectral_edge.png)

*Figure 5. (a) The cost of figure 1's profile against the cortical
thickness (periosteal edge held, the other parameters at each model's fit).
Least squares has its minimum at 0.95 mm; the spectral cost, at 0.60 mm, the
true thickness. Its shoulder near 0.9–1.2 mm is the trabecula under the
endosteum: as cortex it costs, as texture it does not. (b) The thickness
errors of every profile of the section, each fitted on its own (no
regularisation).*

Figure 5(b) is a fair summary on single profiles: the spectral model trims
the tail of overestimates, but most of its gain on real surfaces comes from
combining it with the regularisation of the global methods (section 7).

## 5. Evaluating the cost: the Kalman filter

Computed directly, the likelihood needs the inverse and determinant of an
$n \times n$ matrix per profile: $O(n^3)$ operations, for 100 000 profiles of
100–200 samples, at every iteration of the solver. A Kalman filter computes
exactly the same number in $O(n)$.

**State space.** An autoregression has a short memory. Everything the
past says about the future fluctuation is in a small *state*, here three
numbers:

$$
s_j = \left(\varepsilon_j,\ \varepsilon_{j-1},\ \nu_j\right)^\top, \qquad s_j = F\, s_{j-1} + q_j, \qquad F = \begin{pmatrix} a_1 & a_2 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & \varphi \end{pmatrix}
$$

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
v_j = r_j - h_j^\top \hat s_{j|j-1}, \qquad S_j = h_j^\top P_{j|j-1}\, h_j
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

*Figure 6. (a) The residuals of figure 1's profile under the spectral fit
(grey), the filter's prediction of each from the samples before it (blue),
and the prediction's ±2 SD band. In soft tissue and the cortex the
prediction is the correlated noise's: it follows the previous sample a
little. Where the texture switches on, the band widens, and from then on
the prediction follows the oscillation. (b) The standardised innovations.
(c) The autocorrelation in the trabecular zones of all profiles: the
residuals oscillate (lag-one correlation 0.86); the innovations are closer
to white (0.55), though not white (see section 9).*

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
    H --> J{"a resonance trabeculae<br/>could produce?"}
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

$$
\begin{pmatrix} \gamma_0 & \gamma_1 \\ \gamma_1 & \gamma_0 \end{pmatrix} \begin{pmatrix} a_1 \\ a_2 \end{pmatrix} = \begin{pmatrix} \gamma_1 \\ \gamma_2 \end{pmatrix}, \qquad s^2 = \gamma_0 - a_1\gamma_1 - a_2\gamma_2
$$

**Cortex.** $\kappa^2 = (\gamma_0^{\mathrm{cortex}} - \sigma_n^2) / \gamma_0^{\varepsilon}$,
clamped to $[0, 1]$.

![Estimation on the synthetic section](../examples/images/spectral_estimation.png)

*Figure 7. (a) One profile's step-fit residuals by segment (this thin cortex
has no cortical segment clear of its edges). (b) The autocovariances pooled
over the section's profiles, measured (dots) and fitted (lines). The noise's
AR(1) matches. The texture's AR(2) matches its first three lags exactly, by
construction, but rings far longer than the measured texture, which loses
its phase within one period (section 9). (c) The same as spectra.*

**When the texture is off.** A texture is accepted only if it is something
trabecular bone could produce. Each rule below came from a failure on real
data, and each holds for any scan:

1. **A stationary AR(2) with positive variance above the noise.** Otherwise
   there is no texture to find.
2. **Complex poles: a resonance.** Real poles are a drift, not an
   oscillation. On clinical CT (0.65 mm voxels) trabeculae are not
   resolved, and the trabecular residuals are a slow misfit of the plateau.
   An AR(2) fitted to them had real poles, an SD of 190–570 HU and
   $\kappa = 1$. Gated into the cortex, it explained the cortex away: one
   tibia did not converge and left 11.6 cm³ of bone outside the surface.
3. **A variance of at most $(\rho_c - \rho_s)^2/4$.** Trabecular density is a
   mixture of marrow (about $\rho_s$) and bone (at most $\rho_c$). By the
   Bhatia–Davis inequality, a quantity between two bounds varies by at most
   a quarter of their squared range.
4. **At least two periods in a mean trabecular segment.** With fewer, an
   oscillation cannot be told from a drift. Pooled over a few neighbours
   (the per-node option), the misfit of a dense subchondral plateau passed
   for "textures" of 2–6.5 mm period and SDs up to 11 600 HU, at a cortical
   density of 754. Bone Dice fell to 0.63.

With the texture off, the model is still not the step model: its noise is
correlated, which on HR-pQCT already matters a lot (section 8).

## 7. Fitting with regularisation

The global methods fit all nodes at once, adding to the data term a
smoothing penalty (neighbouring nodes should agree) and optionally a
curvature penalty. The spectral model replaces only the data term:

$$
L = \frac{S_\infty}{NM} \sum_i \left[-\log p(y_i) + \log p^{\circ}(y_i)\right] + \lambda\, L_{\mathrm{smooth}} + \mu\, L_{\mathrm{curvature}}, \qquad S_\infty = \sigma_n^2\, \frac{1 + \varphi}{1 - \varphi}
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

On the [phantoms](examples.md#phantoms), refinement from a hull, thickness
RMSE against the truth:

| site | regularised, step | regularised, spectral | volumetric |
|---|---:|---:|---:|
| distal radius (texture: period 0.95 mm, $r$ 0.83, $\kappa$ 0.33) | 69 µm | **18 µm** | 27 µm |
| distal tibia (period 0.93 mm, $r$ 0.80, $\kappa$ 0.38) | 102 µm | **27 µm** | 35 µm |
| proximal femur (clinical resolution: texture off) | 167 µm | 192 µm | **138 µm** |
| run time, radius / tibia | 18 / 66 s | 29 / 62 s | 62 / 239 s |

At HR-pQCT resolution the spectral model has a quarter of the step model's
error, better than the volumetric model at a quarter of its time. At
clinical resolution there is no texture to use, and it loses slightly by
dropping the step model's near-surface weights.

On the [HR-pQCT proximal tibia](examples.md#hr-pqct-proximal-tibia)
(periarticular regions, against the provided masks):

| | regularised, step | regularised, spectral |
|---|---:|---:|
| bone Dice | 0.981 | **0.991** |
| trabecular Dice | 0.898 | **0.982** |
| cortex Dice | 0.360 | **0.626** |
| Ct.Th (provided 0.80 mm) | 2.21 mm | 0.44 mm |
| run time (15 moves) | 15 min | 16 min |

Here the texture is off (section 9), and the gain is the correlated noise
alone: the step model no longer takes the dense subchondral bone as cortex.
The cortex is now too thin, about half the provided plate.

**Cost.** The filter's state has three numbers, so a profile's evaluation
is a few small matrix products per sample, still linear in its length. On
the [benchmark](benchmarks.md) cylinder (134 112 nodes, 500 neighbours) the
spectral fit takes about twice the time of the step model, at the same
memory: the smoothing operator dominates both.

## 9. Limitations and next steps

**The noise is not always an AR(1).** An AR(1) has an exponential
autocorrelation. A scanner's reconstruction kernel can make it closer to a
Gaussian, which an AR(1) through lag 1 overestimates at every longer lag.
The excess is then subtracted from the trabecular autocovariances, which
leaves no valid texture. This is what happens on the HR-pQCT scan: the
fitted correlation saturates at 0.95 and the texture is off at every node.

![Noise autocorrelation](../examples/images/spectral_noise.png)

*Figure 8. The noise of the synthetic section along the normals, with an
exponential correlation (a) and through a Gaussian reconstruction kernel
(b), against the AR(1) that matches lag 1. With (b), the texture estimated
from the same section is not stationary and is switched off.*

Next: a noise model that can follow a kernel (an AR(2) or ARMA noise, or the
kernel's shape measured per scan).

**Yule–Walker sees only lags 0–2.** At one voxel per sample, three lags
span 0.12 mm of a texture with a 1 mm period. They capture the
autocovariance's curvature near zero lag, which the point spread function
smooths. From that, Yule–Walker extrapolates an oscillation that is nearly
undamped (figure 7(b), $r = 0.996$), and for smoother textures it crosses
the stationarity bound and the texture is lost. The phantoms' sharper
trabeculae give $r \approx 0.8$, as did Yule–Walker on the HR-pQCT scan's
trabecular segments with its noise measured separately (0.75–0.80, in the
[extension note](../extension_ideas/spectral_texture_profile.md)). A fit over about one period of lags, for example a Whittle fit of
the model's spectrum to the periodogram, or a texture modelled through the
point spread function, would be more robust. This is also why the
innovations in figure 6(c) are not fully white.

**Clinical CT.** Without resolved trabeculae the texture is off by design,
and the model is the step model with correlated noise and without the
near-surface weights.

**One profile is short.** A 3–4 mm trabecular segment holds three or four
periods. A per-node texture needs pooling over neighbours, and pooling
over a dense plateau can mislead (rule 4 of section 6). Fitting the
texture's parameters as smooth fields, like the step's, is the natural next
step.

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
python spectral_illustrations.py       # examples/images/spectral_*.png
```

The figures of sections 1–7 and 9 come from a short NumPy re-implementation
of the model (dense likelihood, Kalman filter, estimation), written for
illustration on a synthetic section. The library's Rust implementation is
tested to equal the dense likelihood. The results of section 8 come from the
library ([examples](examples.md), [benchmarks](benchmarks.md)).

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
- G. E. P. Box, G. M. Jenkins, G. C. Reinsel, G. M. Ljung, *Time Series
  Analysis: Forecasting and Control*, 5th ed., Wiley, 2015 (autoregressions,
  their spectra and Yule–Walker).
- J. Durbin, S. J. Koopman, *Time Series Analysis by State Space Methods*,
  2nd ed., Oxford University Press, 2012 (the Kalman filter's likelihood).
- R. Bhatia, C. Davis, *A better bound on the variance*, The American
  Mathematical Monthly 107(4):353–357, 2000.
- R. Dahlhaus, *Fitting time series models to nonstationary processes*,
  The Annals of Statistics 25(1):1–37, 1997.
