---
orphan: true
---

# HR-pQCT: progress and decisions

A working log while the method is made to work on HR-pQCT: TRIKNEE (the
right proximal tibia of participant 22, scans TR_1–3) and, since
2026-12-07, XtremeCT II scans of one participant's distal radius and tibia
at the standard sites, all used with the participants' permission. Newest
first. Each entry says what was found, what was decided, and why; older
entries are kept as written, so later ones may supersede them.

## Where things stand (2026-12-09)

- **Refinement converges on the phantoms, the clinical knee and the
  standard sites.** Every phantom, every global fit on the knee (8 of 8
  bones, `ct_knee` preset), and all nine standard-site refinements (19–36
  moves, `radius_tibia` preset). Convergence is judged by the direction of
  each vertex's last 8 moves, not their size.
- **Settings by site.** `Options.preset` and `RefineOptions.preset`
  (`radius_tibia`, `knee`, `ct_knee`) hold what works per site and scanner;
  the library's defaults stay the paper's. Which image faces may cut bone
  is `RefineOptions.cut_faces` (by default the first and last slices).
- **Standard sites.** Periosteal surface within 0.03–0.07 mm on average of
  the provided masks; the refined cortex 0.06–0.27 mm thinner, mostly at
  the endosteal surface.
- **Open: TRIKNEE TR_1 does not converge** with the knee preset (60 moves;
  the spectral model stalls or thins its plate to a line). Documented as a
  known limitation; to be fixed in a new branch.
- **Open, otherwise:** the cortex is thinner than the provided masks; the
  tibia's full fits are slow (up to 270 Gauss–Newton iterations); accuracy
  against expert-corrected masks and precision over repeat scans are the
  next evaluation.

## Site presets and cut faces (2026-12-09)

### Smoothing operator memory

The benchmark rerun showed the regularised and spectral fits with 500
neighbours at 1.41 GB peak on 134 000 nodes, against 0.79 GB before.
Building the operator from every node within the cut-off (for the presets)
had changed its construction to append rows block by block, and the
storage grew by doubling, holding up to three times the operator while it
copied. Fixed: the storage is sized once (`n k` for the k nearest, else
from the first block's mean row), and a block is at most a sixteenth of
the rows. The peak is back to 47, 195 and 789 MB at the three sizes; the
operator is unchanged.

### Presets instead of global defaults

Making the standard sites' settings the library's defaults (`reg_absolute`
0.3, no freezing) broke the clinical knee: with them the regularised and
spectral fits hit 60 moves on 5–6 of the 8 bones, where the old defaults
had converged on all 8 in 9–21 moves. What works depends on the site and
scanner, so it goes in presets, not defaults. The defaults are back to the
paper's penalty with freezing; `Options.preset` and `RefineOptions.preset`
give `radius_tibia` and `knee` (HR-pQCT: `reg_absolute` 0.3, no freezing,
profiles 5 mm in, the surface on every 4th voxel, `reg_sigma` 25 voxels)
and `ct_knee` (the clinical knee's settings). The paper's parameters stay
available as `Options.table1`.

### A tibia clipped at the side

After the cut-end fix (2026-12-08) the spectral fit of the tibia at time
point 0 stalled after 42 moves, with 118 vertices creeping and the surface
up to 2.1 mm (periosteal) and 4.1 mm (endosteal) from the provided masks,
where it had converged in 31 moves within 0.5 and 1.1 mm. Holding
everything else at the earlier run's settings (500 smoothing neighbours,
the stall test at 5) did not bring it back; putting back the old padding
rule did (29 moves, 0.44 and 1.09 mm).

The field of view clips the tibia along one side, on both time points: the
bone meets the last face of axis 2 over a strip about 20 voxels wide down
all 168 slices (3 376 voxels, 3.5 % of its largest section), and its
section hardly changes inwards (3 752 voxels 9 voxels in). The old, global
test padded that face; the local test called it a cut end, so the surface
opened there and crept into the bone. By the section alone a side the
field of view clips looks like a cut end.

Decision (user): which faces may cut bone is set by the scanning protocol,
not inferred. `RefineOptions.cut_faces`, per array axis (first face, last
face), by default only the first and last slices, where scans cut bone
off. A listed face is still a cut end only where the bone crosses it (the
local test); every other face is padded. All nine standard-site
refinements then converge, in 16–38 moves, with the earlier accuracy
(tibia spectral: periosteal maximum 0.47–0.56 mm, endosteal 1.14–1.34 mm).
TRIKNEE's slab is padded at its sides either way (only its first slices
are cut), so its behaviour does not change.

### TRIKNEE with the knee preset

With 60 moves instead of 15, the regularised fit still does not converge:
the vertices still moving one way fall steadily (180 000 after 3 moves,
19 000 after 36, 6 500 after 60), but bone Dice falls with them (0.981
after 15 moves, 0.974 after 60), the mean thickness grows (0.70 to
0.78 mm) and the run takes 52 min. The slow creep is the open problem of
2026-12-05 (refinement where the profiles barely fix the edge), not a
regression.

The spectral model does worse with the longer run. With the texture per
scan it reaches 60 moves with about 43 000 vertices still moving one way
(it was near 90 000 for most of the run); per node it stalls after 46
moves (no progress in 8 fits, 42 000 moving). Its plate thins move by move
to a line one or two voxels thick (mean thickness 0.15 to 0.08 mm): cortex
Dice 0.11 and 0.14 (0.55 and 0.52 after 15 frozen moves), Ct.Th 0.17 mm,
bone Dice 0.970 and 0.977 (0.993).

Decision (user): note this as a known limitation in the examples, finish
and merge the spectral branch, and fix the periarticular creep in a new
branch.

## Convergence and the standard sites (2026-12-08)

### Refinement's convergence

On the radius and tibia, no refinement converged: a few vertices kept being
called still moving. The user asked to see every vertex that keeps drifting
inwards, and to have either an extrapolated limit or an oscillation declared
converged, never a stall. Found and changed:

- **Chance runs of one sign.** With 5 moves, a still vertex whose moves are
  noise has the same sign in all of them one time in 16, so every fit
  flagged a few. The window is now 8 moves ($2^{-7} = 1/128$ by chance), and
  the floor a quarter voxel over the window: the fits' scatter left patches
  of a few vertices wandering at 0.01–0.05 voxel per move, in a different
  place every run, while a drift into a dent (0.04 voxel per move, 0.3 over
  the window) is still caught. A drift below the floor would take more than
  30 moves to change the mask by a voxel.
- **Decays.** A one-signed run whose moves shrink is not moving if what is
  left of it, $d_n r / (1 - r)$ with $r$ the median ratio of consecutive
  moves, is within the floor. The median, because a jump after a few near
  zero moves made the first-to-last ratio meaningless.
- **Stalls.** Patience is at least the window: a vertex can't be shown
  settled in fewer moves than it takes to fill one.
- **Frozen regions** (`freeze`) count as settled, and the tibia showed why
  freezing is off in the example: frozen regions sat up to a voxel from
  where the verifying full fit put them, so it kept unfreezing them. With
  freezing off the tibia took no longer.
- **Drift at notches.** The remaining drifts were at narrow notches in the
  periosteal surface, where the relative smoothing ($\lVert\omega m\rVert^2$)
  pulls a vertex along with its neighbours' moves at every fit. Absolute
  smoothing (`reg_absolute`, $\beta$) smooths a fraction of the surface's
  shape instead ([method](../method.md)). The user judged every $\beta > 0$
  good on the periosteal surface; $\beta$ = 1 over-smooths, and 0.1 left the
  tibia stalled with 14 vertices, so the example uses 0.3.
- **Not a solver problem.** A node with "data weight 3.37e-5 of 8.76e-1" in
  the log looked like a penalty-dominated node; the second number is the
  total, not the node's. Two solver changes made on that reading were
  reverted.

### Cortical density

The cortex then came out thin (endosteal surface too far out, as the user
saw). With the calibrated intensities, a fixed $\rho_c$ is an option:
estimated 1090 (tibia) and 1144 (radius) mg HA/cm³, 1200 worse, 1000 best on
both, still 0.15–0.25 mm thinner than the provided masks. The example fixes
1000. The tibia's full fits need up to about 270 Gauss–Newton iterations
(the radius 39–66), so the example allows 300.

### Results at the standard sites

The example, all three scans, step, spectral and spectral with pores: all nine refinements converge, in 19–33 moves (before: none, 31–60
moves). Cortex Dice 0.945–0.960 (step) and 0.924–0.947 (spectral), against
0.90–0.94 before; Ct.Th 0.06–0.27 mm thinner than provided (before
0.15–0.4). Tibia time points 0 and 1 agree to 0.02 mm in Ct.Th.

### Cut ends taken for caps

With the stricter test, the other examples
took 2–4 times more moves, and some stopped converging: the proximal femur
phantom lost accuracy with every move (volumetric Ct.Th RMSE 0.14 to
0.30 mm), and the knee correction stalled with about 400 vertices moving
inwards at 0.15–0.25 voxel per move for 23 moves. All of them were at the
image's last slices, where the femoral shaft leaves the image: the surface
there had closed over the shaft and was eating into it. Refinement pads the
image faces a bone is not cut by, and a face counted as cut only if the
mask met it over half the bone's largest section parallel to it. A knee's
shafts meet their faces over 18–27% of the section through the condyles or
plateau, so every shaft end in the knee was padded, capped and fitted as
bone surface. The old size-based convergence stopped before it showed. The
test is now local: half the largest section within the padding margin of
the face. Every real cut end measured (knee, radius, tibia, TRIKNEE) has a
face section 0.97–1.02 times the one 4 voxels in; a rounded bone grazing a
face, about a third. The knee correction then converges in 16 moves with
the shaft open to the last slice.

After the fix: every phantom refinement converges in 8–10 moves, the femur
back to its accuracy (volumetric Ct.Th RMSE 0.139 mm, cortex Dice 0.953,
from 0.941). On the knee the regularised, spectral and volumetric fits
converge on all eight bones in 9–21 moves (the volumetric left tibia and
femur had stalled), with bone outside within 0.5 cm³ of before. The
TRIKNEE slab is unchanged (its faces were already cut). The cost is the
window: no refinement settles in fewer than eight moves, against 2–7
before.

### Open

Freezing is still on by default in the library; the cortex is still
thinner than the provided one; the tibia's full fits are slow; whether a
fixed $\rho_c$ holds over other scanners and sites is for the evaluation on
more data (accuracy against expert-corrected masks, RMS%CV over repeats).

## Open issues after the spectral model (2026-12-05)

The user looked at the HR-pQCT example's sections and found the spectral
refinement often better than the provided masks: under the plateau the
provided cortex includes a band of dense subchondral trabecular bone (and,
in one row, a detached island of it), and the spectral fit keeps only the
plate. So the cortex Dice against the provided masks (0.63) measures
agreement, not accuracy.

### Evaluation

- The provided masks are not ground truth under articular surfaces. We need
  measures that don't depend on them: the section figures reviewed by eye,
  precision over TR_1–3 (registered), and a standard site (distal radius or
  tibia), where the reference masks can be trusted. Otherwise we tune to
  TR_1.

### The texture model on HR-pQCT

On TR_1 the texture is off at every move, so the gain comes from the
correlated noise alone. In order:

1. **The noise model.** The AR(1) noise sits at its bound
   ($\varphi = 0.95$), a sign that the model is wrong, not just poorly fitted. The
   reconstruction kernel's noise is more correlated at one voxel than an
   exponential and then falls faster; an AR(1) can't follow that, and it
   takes the low frequencies (where the texture's power is) as noise.
   Fix: an AR(2) noise (a Matérn-like correlation, smooth at the origin),
   or the measured kernel.
2. **Where the noise is measured.** Next to a joint, the soft-tissue segment
   holds cartilage and the other bone (excluded voxels help, but not
   entirely).
3. **The lags.** Yule–Walker on lags 0–2 sees only the shape at the origin;
   real profiles needed about a period of lags.
4. **The acceptance rule.** The TR_1 texture along the normals is broadband
   (no negative lobe, no spectral peak), so "complex poles" rejects it. What
   separates it from the clinical CT's drift is its correlation length
   (whether it can be told from the segment's mean, $\rho_b$) and amplitude
   (Bhatia–Davis).
5. **Dense subchondral bone.** The trabecular density just under the plate
   is higher than deeper down. A single $\rho_b$ can't fit it, and the step
   model takes it as cortex. A texture with real poles (a slow component) is
   a stationary model of exactly that: a density that wanders above and
   below $\rho_b$ over a millimetre or two. With complex poles the same
   model is the marrow–trabecular oscillation, and with two real poles a
   fast and a slow component together.
6. **Spatial variation.** The plateau's and the wall's textures differ (a
   4.5 mm "period" against 1.19 mm on real profiles); per scan is coarse,
   and per node over a few neighbours made fakes. Something in between
   (per region, or per node over a wide neighbourhood, within the bounds).

### Refinement's convergence

None of the methods converged on TR_1 (15 of 15 moves, the step model
too); the phantom converges in 6 moves and the clinical knee 8/8. So this
is refinement on HR-pQCT, not the spectral model. Converged means a full,
converged fit that moves the surface by less than 0.1 voxel RMS (6 µm) and
0.2 voxel in every region.

1. **The inner fit rarely converges.** Its max-based stopping tests are held
   up by a few low-contrast nodes ($\rho_s \approx \rho_b$) whose diagonal
   is mostly penalty. Needed: a robust test, or nodes weighted by their data
   share, still free of scale and size.
2. **The surface moves slowly.** Loop gain about 0.05 (plant gain about
   0.1), RMS move falling by ×0.95 per move. Suspected cause: the penalties
   anchor the fit to the current surface (curvature relative to it,
   smoothing toward slow neighbours). Fixes, from the root cause:
   penalise absolute geometry; a per-node secant gain; momentum with
   anti-windup at the move cap. Measure first.
3. **The tolerance is finer than a mask can show** (6 µm). Converge when the
   masks stop changing, and report the last fit's sub-voxel positions.
4. **The spectral objective changes between moves** (the noise and texture
   are re-estimated at every fit). Freeze them once they stop changing, like
   the scanner re-fit (`scanner_tolerance`).
5. **Each move is expensive** (about 61 s for the level set). Re-binarising
   with fold cleanup is the alternative, and it matches item 3.
6. **No per-move record in the example's results**: only a summary, so we
   can't tell a slow convergence from an oscillation.

**Status (2026-12-07).** Items 3, 4 and 6 are done. The rest is replaced by
the following changes (the window and floor were changed again on
2026-12-08, to 8 moves and a quarter voxel):

- **Convergence by direction.** A vertex is still moving while its last 5
  moves (as the surface made them, not as the fits asked) share a sign and
  add up to more than 0.05 voxel. Converged means a full fit leaves no
  region mostly still moving. Size thresholds are gone, so a slow drift is
  never taken for convergence.
- **Floor.** It was planned at 0.01 voxel and is 0.05: the measured moves
  of a still surface jitter by a few thousandths of a voxel per move.
- **Extrapolation.** Steadily decaying moves are extrapolated to their
  limit (Aitken), averaged over each region.
- **Stalls.** Fewer vertices still moving counts as progress, and a full
  fit restarts the count.
- **Cut ends.** The level set measures distance to the bone's own surface
  only, and copies the image's face layers from their neighbours (an open
  boundary). Before, the caps pinned the rim, and the cut ends were off by
  up to 3.7 mm.

Results:
- Shell phantoms: converged in 8 moves, against 20 before.
- Tibia cutout (40 slices from the full-scan start): converged in 52 moves
  (101 s). The bridged hollow closes, and the largest periosteal distance
  to the provided mask is 1.05 mm.

### Decided

The user asked for the write-up, the per-move record, and a spectral model
that fits either the trabecular oscillation or the dense subchondral
pattern, and to keep iterating while away; the specifics below (and in
"Found while building it") are Claude's, for the user to review.

- **Order:** the per-move record first (6, with the mask change of item 3
  measured), then the spectral model made to work on HR-pQCT (texture items
  1, 3, 4 and 5), then the convergence items.
- **Per-move record:** every fit's displacement statistics, the inner fit's
  iterations, the spectral estimates, the elapsed time, and the move's
  voxels flipped and their mean depth (voxels flipped × voxel volume over
  the surface's area, in voxels: free of size and units), saved by the
  example.
- **The spectral model, generalised** (the user: it must fit either the
  marrow–trabecular oscillation or the pattern of dense subchondral bone):
  - the noise an AR(2), estimated over a window of lags (least-squares
    Yule–Walker), so it can follow a reconstruction kernel; AR(1) and white
    noise are special cases;
  - the texture an AR(2) with real or complex poles, over the same window;
  - the resonance rule replaced by identifiability: at most a quarter of the
    texture's variance may be indistinguishable from the trabecular
    segment's mean (the long-run variance over the segment,
    $S_\infty / L \le \gamma_0 / 4$), which a drift fails and a texture of
    either kind passes; the Bhatia–Davis bound stays.
  - the cortex's texture amplitude $\kappa$ from the cortical variogram over
    4 lags, not the variance less the segment mean's correction: the
    cortex's segments are a few samples long, where the $S/L$ correction is
    about twice the true one (synthetic: $\kappa$ 0.40 against 0.30).

### Found while building it

- **Per site, on real profiles** (`spectral_illustrations.py`'s 200 TR_1
  profiles per site, each fitted alone): the AR(2) noise follows the
  measured autocorrelation closely (correlation lengths 0.10 and 0.14 mm),
  and the texture is on at both sites: real poles on the medial plateau
  (0.78 and 0.61, length 0.36 mm, SD 244, $\kappa$ 0.76: a slowly wandering
  density) and a resonance on the anterior wall (period 1.22 mm, SD 162).
- **The library's first estimate on TR_1 was not that**: noise SD 88 with
  lag-one correlation 0.97 and length 0.40 mm, and the first fit's mean
  thickness 2.22 mm (50 034 of 187 854 nodes untrusted; 0.28 mm before).
  The cause: the knee preset smooths every profile (`profile_smoothing` 3
  samples, 0.18 mm) before fitting. That turns the noise into a Gaussian
  kernel, smears the trabeculae, and lets a slow misfit pass for noise.
  It also explains the earlier "AR(1) noise saturates at 0.95" on TR_1.
  **Decided:** the spectral model skips profile smoothing (like
  `residual_boost`): its covariance models the noise's correlation, and
  smoothing only distorts the spectrum it estimates.
- **$\rho_c$ then rose** from 754 to 866: the estimate starts from the
  maxima of unsmoothed (noisier) profiles, and its two rounds did not
  settle (1027, 930, 866; smoothed: 768, 759, 754). **Decided:** $\rho_c$ is
  measured on the profiles as the options sample them (smoothed), whatever
  the profile model; the spectral fit uses them unsmoothed.
- **First full run (15 moves):** convergence much faster than before (RMS
  move ×0.5 per move for the first moves, mask change 0.79 → 0.002 voxel
  by move 14, inner fits of 1–15 iterations), but the verifying full fit
  moved the surface again and refinement ended unconverged. The cause: the
  inexact fits between full ones re-estimated the noise and texture from
  the nodes still moving, a biased few, and drifted (period 1.45 → 1.8 →
  2.9 mm, noise SD 131 → 147), so they moved the surface toward something
  the full fit disagreed with (open issue 4 above). **Decided:** refinement
  holds the spectral model through a pass, as it holds $\rho_c$ and the
  blur, and re-estimates it in the re-fit between passes (per-node
  textures, whose nodes change with the surface, are re-estimated with the
  held noise and gate).
- **With the model held (15 moves):** cortex Dice 0.553, Ct.Th 0.38 mm
  (0.51 and 0.34 without holding), still unconverged: from move 6 about
  14 000 of 185 000 nodes keep moving about 0.01 mm a fit (RMS 0.010, max
  0.016 mm), while the mask changes by about 0.002 voxel a move.
  - **Where** (every surface kept, surfaces 10 → 15): one contiguous patch
    of the tibia's side (6% of the vertices, the full height of the slab),
    93% of it moving outward, a median 1.1 voxel over the 5 moves; fitted
    $t$ 0.06 mm and $\sigma$ 0.24 mm there (0.13 and 0.13 elsewhere). The
    image shows almost no cortical shell there (trabeculae reach the soft
    tissue), and the surface has moved 0.3–0.5 mm out, into soft tissue.
  - **Not the spectral likelihood:** synthetic profiles without a cortex
    (the TR_1 texture and noise) give the same periosteal edge with either
    model (step +0.09, spectral +0.11 mm, IQR 0.5 mm), and with a 0.2 mm
    cortex both are unbiased (IQR 0.07–0.08 mm). Without a cortex the
    profile barely fixes the edge, and the penalties anchored to the
    current surface carry it (open issue 2, loop gain): the next
    convergence item.
- **Clinical knee, first rerun:** one bone's soft-tissue segments (a few
  samples each at 0.65 mm) had too few lag-2 products for the half-count
  window, and the noise fell back to white noise of the trabecular
  variance. **Decided:** the window always holds lags 0–2 when there are
  lag-2 products (as before), and extends past them by the half-count rule.
  HR-pQCT and the phantoms are unchanged (their windows were longer).
- **The example with the final code** (15 moves; texture per scan / per
  node): cortex Dice 0.553 / 0.520, Ct.Th 0.38 / 0.34 mm, trabecular Dice
  0.977 / 0.976, 18 / 24 min; step model 0.360, 2.21 mm, 15 min. None
  converges. The spectral masks change by under 0.01 voxel a move by the
  end (step 0.04); per node the full fits move the surface 0.002 mm RMS
  (tolerance 0.006), and only the largest regional RMS (0.012–0.015 mm,
  tolerance 0.012) keeps it from converging: the no-cortex patch.
- **Clinical knee with the final code:** spectral converges on all eight
  bones (4–14 moves, 19 min in all; regularised 10, volumetric 12) and
  leaves 0.3–4.6 cm³ of bone outside (regularised 0.4–4.8, volumetric
  0.2–3.5). The texture is off on seven bones; the left tibia, which the
  old real-pole drift broke (11.6 cm³ outside), converges with 4.6 cm³. On
  the right tibia a weak, slow resonance passes (period 5.4 mm, regularity
  0.97, SD 44 against a noise of 35): the plateau's misfit, let through by
  the identifiability rule because its lobes cancel. Harmless there (5
  moves, 2.4 cm³ outside against 3.3 for the step model), but a rule on the
  period relative to the trabecular segment, or the amplitude relative to
  the noise, would keep it out. Not acted on (one bone, no harm; to decide
  with the user).
- **Benchmarks with the final code:** spectral per scan 12.0 s against
  5.5 s for the regularised step fit at 134 112 nodes (same memory); per
  node 33 s (22 s before), 21 s of it in the estimate: every node pools a
  window of up to 33 lags over its 500 neighbours. A cheaper pooling (through the smoothing
  operator, or fewer stored lags) is a to-do.
- **Phantoms with the final code:** spectral thickness RMSE 14 µm (radius,
  18 before) and 31 µm (tibia, 27 before), texture periods 1.01 and
  0.82 mm, both converged; femur unchanged (texture off).
- **Explainer (`spectral_illustrations.py`), with the new estimate per
  site:** the filter equals the dense likelihood; the standardised
  innovations' lag-one autocorrelation is 0.31 (0.47 before); plateau
  thickness medians step 0.86, spectral 0.92 mm against 0.97 provided; wall
  0.32 and 0.28 against 0.42; 2 of 200 spectral fits per site run away
  (5 of 400 before). The plateau's trabecular autocovariance keeps a slow
  tail (about 10–15% of its variance at 0.5–1.8 mm) that one AR(2) with
  real poles 0.78 and 0.61 does not follow: a texture of a resonance plus
  a slow component would (next model item).

## The spectral profile model (2026-12-04, branch `nathan/spectral-method`)

- **Decided** (with the user):
  - a profile-model option of the global 1D methods
    (`profile_model="spectral"`; regularised and multigrid), with the
    smoothing and curvature penalties unchanged;
  - texture per scan by default, per node by option;
  - the near-surface residual weights dropped in spectral mode.
- **Built:** the Kalman-filter likelihood (state: AR(2) texture, AR(1)
  noise), its exact gradient and a generalised Gauss–Newton block;
  estimation from the start's residuals.
  - Tests: the filter equals the dense Gaussian likelihood (to $10^{-8}$,
    with gaps), reduces exactly to least squares without texture and with
    white noise, has the finite-difference gradient, and the estimation
    recovers synthetic noise and texture.
- **Found, scaling.** With the data term scaled by $\sigma_n^2$ the curvature
  penalty over-smoothed on a phantom (thickness RMSE 30 µm against under
  20 µm): with correlated noise (from the sampling's interpolation), a
  generalised least-squares term carries less information on slow
  variations, by $(1-\varphi)/(1+\varphi)$ for a constant offset.
  **Decided:** scale by the long-run variance
  $\sigma_n^2(1+\varphi)/(1-\varphi)$; with white noise this is unchanged
  (exactly least squares), and the penalties keep their weights.
- **Found, estimation.** Removing each segment's mean (needed: the start's
  densities are approximate) biased the noise variance 12% low on synthetic
  profiles. **Decided:** correct by the variance of the mean, $S/L$ (long-run
  variance over the segment's length), iterated from the estimate.
- **Found, phantoms with trabeculae.** On the distal radius and tibia site
  phantoms the first version thinned the cortex badly (tibia: thickness bias
  −1.06 mm, cortex Dice 0.31, against 0.97 for the step model). Two causes:
  - **The residuals the texture was estimated from.** It came from the
    method's start, one global thickness for all nodes. Where the cortex is
    thicker, whole cortices fell into the "trabecular" segment, and the
    texture estimated was that misfit (SD 420 against a noise of 20, a 16 mm
    period).
    **Decided:** fit the step model first, and estimate from its residuals.
    The spectral fit then starts from the step solution.
  - **A cortex without texture.** Even with a sound texture (period
    0.85 mm, SD 180) the fit thinned a porous cortex: its pores cost much as
    cortex but nothing once inside the textured zone. Real cortices are
    porous too.
    **Decided:** the cortex gets the texture at a relative amplitude
    $\kappa \in [0, 1]$, estimated from the step fit's cortical residuals
    (inner cortex, clear of the blurred edges). The endosteal edge is where
    the amplitude rises from $\kappa$ to 1.
  - **Result:** distal tibia phantom (one fit on the true mask), thickness
    RMSE 27 µm against the step model's 119 µm, texture per scan or per node
    alike.
- **Found, refinement.** The spectral refinement of the distal tibia
  phantom never declared convergence (50 moves, 22 min), although the
  surface had stopped moving (RMS move 0.0014 mm from the 6th move on,
  tolerance 0.006) and the estimates were stable from fit to fit.
  - The cause was the step-model pre-fit, warm-started from the previous
    spectral solution: it crawled towards its own optimum, ran out of its 100
    iterations, and its exhausted budget flagged every full fit as
    unconverged.
  - **Decided:** with a warm start (refinement), the noise and texture are
    estimated from the warm start's residuals (already a fit per node), with
    no step pre-fit. The pre-fit, when there is one, does not count in the
    fit's solver status (only its time).
  - **Result:** converged in 6 moves and 66 s; thickness RMSE 27 µm.
- **Found, clinical knee CT.** The first full run of the knee example fitted
  a "texture" on five of the eight bones with real poles (no period,
  largest pole 0.97–0.99, SD 190–570 HU) and $\kappa = 1$ on both tibiae.
  Trabeculae are not resolved at clinical resolution, so this was a slow
  drift of the plateau's misfit, not an oscillation. With it the left tibia
  did not converge (19 moves) and left 11.6 cm³ of bone outside, against
  4.8 cm³ for the step model. The texture also halved thicknesses
  (tibia median 0.59 mm against 1.01 mm).
  - **Decided:** a texture must be a resonance (complex poles,
    $a_1^2 + 4a_2 < 0$), or it is off. That is the model's definition of a
    texture, and does not depend on the scan. The phantoms' and TR_1's
    textures (periods 0.9–1 mm) are unchanged.
- **Found, HR-pQCT (TR_1).** The texture is off on every move of the
  periarticular refinement: the soft tissue's AR(1) noise saturates at
  $\varphi = 0.95$ (SD 118), and the trabecular autocovariance less that
  noise's is not a stationary AR(2). The spectral fit there is the step
  model with correlated noise. The extension note's spectra show why: the
  reconstruction's noise falls by about 2.5 decades from 1 to 8 cycles/mm,
  a shape an AR(1) cannot follow. It takes the low frequencies, where the
  texture's power is, as noise. The soft-tissue segment near a joint also
  holds cartilage and the other bone.
  - With the texture per node, the first run collapsed: bone Dice 0.63,
    Ct.Th 4.8 mm. Pooled over a few neighbours, the plateau's misfit gave
    "textures" on 4–26% of nodes with periods of 2–6.5 mm and SDs of
    500–11 600 HU (at $\rho_c = 754$). They explained the bone away, and the
    noise estimate grew from move to move (SD 113 → 187).
    **Decided:** two bounds that hold for any trabecular bone. The texture's
    variance is at most $(\rho_c - \rho_s)^2/4$ (Bhatia–Davis, for a mixture
    of marrow and bone), and a mean trabecular segment holds at least two of
    its periods (otherwise it cannot be told from a drift).
  - **Dropped the two-periods rule** (with the user, same day): the rerun
    switched off the phantoms' genuine texture (0.95 mm period, trabecular
    segments of about 1.2 mm with profiles 2.5 mm inside), spectral RMSE
    18/27 → 32/48 µm (radius/tibia). The per-node fakes' SDs already exceed
    the Bhatia–Davis bound (about 377 at $\rho_c = 754$), and a pooled
    estimate does not need whole periods per segment.
  - **Next:** a noise model that can follow a reconstruction kernel (an AR(2)
    or ARMA noise, or the kernel's shape measured per scan); then check that
    the texture's resonance is found on HR-pQCT. This is accuracy work, after
    the numerics.
- **Found, writing the explanation (`docs/spectral.md`,
  `examples/spectral_illustrations.py`, 200 TR_1 profiles each on the medial
  plateau and the anterior wall, step-fitted per profile).** First tried on a
  synthetic section: Yule–Walker on lags 0–2 gave a near-undamped resonance
  ($r$ 0.993–0.996). The user asked for real data, which showed more:
  - **The trabecular texture along the normals is not a resonance on TR_1.**
    Its autocorrelation decays without a negative lobe and its spectrum has
    no peak: 3–5 times the noise's power at the lowest frequencies, about
    the noise's by 4 cycles/mm. Fitted over 1.2 mm of lags (an AR(1) noise
    and an AR(2) texture, each with an offset for the mean removal): wall
    period 1.19 mm, $r$ 0.69; plateau a 4.5 mm "period", $r$ 0.66. The
    extension note's 0.79 mm resonance came from lags 0–2.
  - **The noise is kernel-shaped**: its correlation is higher at one voxel
    than an exponential's and then falls faster, and its spectrum falls 2+
    decades from 1 to 8 cycles/mm. The
    library's AR(1) from lags 0–1 gives $\varphi$ 0.79–0.88 (fitted over
    1.2 mm: 0.59–0.67), the excess subtracted from the trabecular lags leaves
    poles at $|z|$ 1.10–1.13, and the texture is off (rule 1). So on TR_1 the
    library's gain (cortex Dice 0.36 → 0.63) is the correlated noise alone.
  - **The resonance rule (complex poles) is the wrong criterion**: a correct
    HR-pQCT texture is barely a resonance either. What separates the
    clinical CT's drift is correlation length and amplitude relative to the
    cortex.
  - Per profile, unregularised, the spectral and step thicknesses are close
    (plateau medians 0.94 and 0.86 mm against 0.97 provided; wall 0.28 and
    0.32 against 0.42), and 5 of 400 spectral fits run away past 2.5 mm.
    Single profiles cannot tell dense subchondral bone from the plate.
  - **Next** (accuracy work, in order): a kernel-shaped noise model (AR(2) or
    ARMA, or the measured kernel); the texture estimated over about one
    period of lags; the acceptance rule by correlation length and amplitude,
    re-checked on the clinical knee; then the HR-pQCT examples again.
- **Benchmark cylinders** (134 112 nodes, white noise and no trabecular
  texture; before the two changes above): 11.8 s and 789 MB against 5.3 s and 789 MB for the regularised
  fit with 500 neighbours; thickness RMSE 8.4 µm against 14.3 µm (on this
  phantom, from modelling the sampling-correlated noise). Per-node texture:
  24.8 s, 8.9 µm.

## Where things stand (2026-11-27, before merging)

- **Example for users:** `examples/hrpqct_periarticular.py`, the
  "HR-pQCT proximal tibia" section of the examples page. 1D regularised
  refinement from our own start, compared with the provided masks in the
  periarticular regions:
  - 15 moves (not converged), 15 min;
  - bone Dice 0.981, trabecular 0.898, cortex 0.360;
  - Ct.Th 2.21 mm against 0.80 mm: the dense subchondral trabecular bone is
    taken as cortex.
  The local method diverges there; the volumetric method is left out until
  its refinement is tuned.
- **Done since the entry below:**
  - the compact band (9 bytes per voxel), validated;
  - the band built without a second copy;
  - the narrow-band level set (initialisation 404 → 57 s, ~61 s per move
    against ~110 s);
  - the active-contour idea recorded in `extension_ideas/`.
- **Next** (also in the user's to-do list): refinement's surface motion
  (re-binarising with fold cleanup, a smoothing option between fits,
  step sizes from control theory, convergence on "the masks stop
  changing"); the regularisation's strength and the subchondral cortex;
  then the volumetric method on HR-pQCT.

## Where things stood (end of 2026-11-26)

Test case throughout: the tall slab of TR_1 (256 slices, ±128 around the
mask's mid-height), `grid_step` 4 (139 820 nodes), $\sigma_{reg}$ 25 voxels
(1.52 mm, neighbours reaching 3σ_reg), inside 5 mm, `vol_init_from_local`,
the fibula excluded, curvature penalty on.

**Done this session** (all tests, clippy and rustfmt pass; uncommitted):

- The field fit's stall with the curvature penalty on: degenerate rows of
  the Gaussian Laplacian, now without a curvature residual (below).
- A line search along accepted steps with gain ratio $\rho > 1$, for the
  linear convergence of Gauss–Newton on large (misfit) residuals: the same
  solution (5 µm at most per node after 100 iterations), the cost reached by
  iteration 61 instead of 100, the 99th percentile step measure about 3×
  smaller at a given iteration.
- A `cg_forcing` solver option (the forcing term's cap; default 0.1, as
  before). Tighter linear solves did not help, so the default stays.
- Solver diagnostics in the debug log: each step's gain ratio; where the
  step and gradient measures are largest (variable, the node's values on
  every channel, `*` on a bound, its data weight) and their median and 99th
  percentile; the number of variables on a bound; at trace level, a rejected
  step's slope and curvature against central differences, by term and by
  block of variables.
- The band: an exact bounded nearest-vertex search along rows (closest
  points 197 → 141 s on the slab); 20 bytes per voxel instead of 36 (the
  weight computed from the depth, the grid indices only for the reliability
  outputs); built slice by slice into arrays in grid order and reordered by
  face one array at a time, so the build no longer holds a second copy of
  every voxel. Benchmarks: `benches/closest.rs` (new), `benches/volumetric.rs`.
- Intermediate fits' per-node residuals from one residual pass instead of
  the reliability's node moments.

**Not yet measured:** the last change (the band built without a second
copy) passed the tests but has not been run on the slab or benchmarked;
the slab's peak memory before it was 18.25 GB (whether at the band build or
in the diagnostic script's full-size arrays is not known; the script now
records the peak after loading and after the fit).

**Next, in order:**

1. Benchmark the band build (`cargo bench --features bench --bench
   volumetric -- band`) and run the slab once (`hr_diag3.py`, as above) to
   confirm the band time and the peak memory after the fit.
2. Regularisation strength (asked by the user): the penalties end at about
   3 % of the cost (data 9.99·10⁴, smoothing 2.5·10³, curvature 5.8·10²).
   The nodes that converge slowly have little contrast ($\rho_s$ close to
   $\rho_b$), so the data barely fix their position and the penalties are too
   weak to. Run the slab with `reliability=True` for the per-node data share
   (how many nodes the data alone decide), then with `vol_edge_lambda` and
   `vol_lambda` at 10× to see whether the slow tail converges and how much
   the thickness moves. The choice of λ is the user's.
3. Stopping tests: they are maxima over the variables, held up by those
   few weakly determined nodes, so fits run to `max_iterations`. Decide,
   after 2, whether stronger regularisation removes the tail or the tests
   need a robust form (still free of units and size); the measures are
   also not meaningful at nodes with almost no data, whose Gauss–Newton
   diagonal is mostly penalty.
4. The band's size: 1 600 voxels per node at 61 µm (outside and inside
   5 mm) drives the build (149 s), the memory (about 4.5 GB for the slab's
   band, 1.8× that for the whole TR_1 tibia) and every cost evaluation
   (about 3 s). Whether the model needs every voxel (`vol_voxel_stride`; the
   PSF is about 2 voxels and the noise correlated at 0.69 between
   neighbours) and 5 mm outside is the user's call; measure what stride 2
   changes.
5. Compact band storage (discussed with the user): 16 of the band's 20
   bytes per voxel are geometry fixed for a fit, and none of its fields
   needs more than 16 bits; the computation stays in f64, only storage
   changes. Proposed: intensity as u16 over the band's own range (rounding
   SD ≈ 0.01 against a noise SD of about 100: lossless in effect, and exactly
   the precision of int16 AIMs and integer HU), depth as u16 over
   $[-\mathrm{outside}, \mathrm{inside}]$ (0.15 µm steps; not 8 bits, 39 µm, coarser than the
   changes we want to see), the two barycentric coordinates as u16 each,
   the axial normal component² as u8 (it only mixes $\sigma_{xy}$ and $\sigma_z$, nearly
   equal on HR-pQCT): 9 bytes instead of 20 (slab 4.5 → 2 GB, whole tibia
   about 8 → 3.6 GB). Quantised inside the library at the band's build, so
   it does not depend on what type users pass: users cannot be expected to
   keep their images in int16 from import onwards. Validate as for a
   replacement: the same results within tolerance on the benchmark slab and
   the TR_1 slab (thickness and positions per node well below 1 µm, masks'
   Dice ≈ 1); check whether an evaluation (about 3 s on the slab, probably
   bound by erf/exp, not memory) gets faster at all.
   Other memory and efficiency to look at, measured before changing:
   - the band build's other full-box arrays: the distance to the
     rasterised boundary (f32 over the whole padded box, 1.9 GB on the slab)
     and the rasterised inside mask; both could be built and used per slab
     of slices, since the closest points already run slice by slice;
   - the smoothing operator (1.4 GB on the slab: 1 263 weights per node);
   - the example scripts: read AIMs without full-size float copies, crop
     before converting, and free the provided masks once cropped;
   - the per-node standard errors (reliability) at the HR-pQCT noise
     correlation, still the slowest output when it is wanted.
6. Then: the whole TR_1 tibia once; the plateau blocks; and later the
   accuracy and precision work (inside depth 7/10/12 mm, $\rho_c$, TR_1–3 with
   SimpleITK registration, the clinical CT's right knee).
7. Before committing: rerun the example scripts (knee, phantoms,
   benchmarks) whose results and provenance changed.

## 2026-11-26

### Refinement's level set (2026-11-27)

- **Found.** On the periarticular slab (468 × 1267 × 1573) the level set
  took 404 s to initialise and about 82 s per move, against 3–14 s per 1D
  fit: its band was the largest move allowed (half the sampling range plus
  3 voxels, 2.68 mm) while the moves were 0.01–0.5 mm, and the
  initialisation searched the closest point for every voxel of the box.
- **Decided** (exact): the band follows the moves, $\max|s|$ plus
  $\sqrt3 \cdot$ `grid_step` $+ 1$ voxels (the extraction reads $\varphi$ at the corners of
  the cells the surface crosses); widened with exact distances only on the
  voxels it newly covers (found by a distance transform of the sign),
  narrowed by clamping; the level set tracks how far the surface moved since
  the clamped voxels were refreshed. Test: the same surfaces as a band wide
  enough for every move, over a sequence of varying moves in and out.
  Initialisation on the periarticular slab: 404 → 57 s.
- **Why the level set at all** (the user's question): moving the same
  vertices tangled the mesh over the knee's intercondylar notch from a hull
  start (`refinement_experiments.md`, removed in the docs cleanup; git
  `d40bf70`); it bought validity of the mesh, not accuracy. Next (user):
  re-binarising the moved mesh (with fold cleanup and winding-number
  rasterisation) as a cheaper remesh, a smoothing option between fits, and
  control-theory step sizes; never keeping the same nodes while they move.
- **Local method on HR-pQCT diverges.** From our start on the periarticular
  slab, every move was larger than the last (RMS 0.30 → 0.52 mm over 12
  moves, largest 2.5 mm), the untrusted fits grew from 510 to 24 500 and
  the re-extracted surface from 188 000 to 1.05 million nodes: unregularised
  per-node fits on HR-pQCT noise roughen the surface, which then gets
  rougher. Expected; the example shows the regularised method only.

### Compact band storage (2026-11-27)

- **Done.** The band stores 9 bytes per voxel: the intensity and the depth as
  16-bit codes (over the image's range in the band's box, and over the
  band's depth range), the two barycentric coordinates as 16 bits each, the
  axial normal component² as 8 bits (`fit/volumetric/quantise.rs`); the
  computation reads them back as f64. The build appends a group of 8
  slices at a time (rows in parallel) and reorders by face one array at a
  time.
- **Validated** on the tall slab against the f32 band (same settings, 100
  iterations each): thickness per node differs by a median of 0.002 µm, at
  most 0.05 µm; cortex Dice between the two 0.99999; Ct.Th, correlation and
  Dice against the reference identical. The band build on the benchmark:
  5.62 s (5.68 s before the build changes). Run time unchanged (575 against
  586 s: evaluations are not memory-bound).
- **Memory** of the diagnostic run: peak 13.6 GB (18.25 GB with the f32
  band and its double copy), of which 9.4 GB is the script's loading (the
  full-size AIM, its float crop, the provided masks) before any fit: the
  example scripts are now the larger part.
- **Not done:** the per-node data share run was stopped in the standard
  errors (correlated noise 0.73–0.77 per axis; the process at 18.5 GB): the
  data share needs a route that does not compute the standard errors.

### Priority (from the user)

- Robust convergence, free of scale and size, and run times feasible on
  normal hardware come first; matching the reference cortical mask, and
  tuning parameters for accuracy and precision, come later.

### The band's cost

- **Found.** On the tall slab (256 slices) the band holds 223 million voxels
  (1 600 per node at 61 µm, outside and inside 5 mm). Building it took 209 s,
  197 s of it the closest points: one 4-nearest-vertex search per voxel,
  measured (criterion, `benches/closest.rs`) at 4.4 µs per band voxel in
  the k-d tree itself, 91 % of a query. Inside a concave bone, at a few mm
  depth, many surface vertices are nearly equidistant, so any exact search
  must visit many of them. The whole TR_1 tibia is about 1.8 times the
  slab's height.
- **Decided** (exact, no change of results):
  - along a row of voxels, the previous voxel's 4th-nearest distance plus
    the step bounds the next one's search (−14 % per query);
  - the band stores 20 bytes per voxel instead of 36: the residual weight
    is computed from the depth and the face's reach where it is used (no
    measurable cost: linearise 130.7 ms against 131.8 ms), and the grid
    indices and the soft-tissue list are kept only for the reliability
    outputs;
  - the band is generated slice by slice (rows in parallel) into arrays in
    grid order, then reordered by face one array at a time (a stable
    counting sort), instead of sorting a copy of every voxel: at most 16
    bytes per voxel more than the band during the build (it was 36 more);
  - the per-node residuals of an intermediate fit come from one pass of
    residuals, not from the reliability's node moments (which also built
    each node's Gauss–Newton block and noise covariance, then dropped them).
- **Open.** The band's size itself (voxels per node) drives the build, the
  memory and every evaluation of the cost (3 s each on the slab). How finely
  the band must sample (the voxel stride, the outside depth) is a question
  of the model's information, for the user.

### Why the field fit stalled with the curvature penalty on

- **Found.** On the tall slab, every step after the second was rejected
  although the solver predicted a decrease. Comparing each rejected step's
  slope $g^\top s$ with central differences of the cost, block by block, put the
  whole predicted decrease on $m$ and $t$ at two nodes with gradients near
  10¹⁵, where the steps (≈ 6·10⁻¹⁷ mm) are below the floating-point
  resolution of the values themselves ($x + s = x$): no representable step
  can follow such a gradient. The gradients came from the curvature
  penalty's Gaussian Laplacian: its rows are normalised by their second
  moment $M_2$, and 24 of 139 820 rows (nodes of tiny fragments of the coarse
  surface, a few nearly coincident nodes with nothing else within 3σ) had
  $M_2$ down to 10⁻¹⁶ of $2\sigma^2$, so entries of order 10¹⁶.
- **Decided.** A row whose second moment is below ¼ of $2\sigma^2$ (its
  neighbourhood samples less than half the scale) has no curvature residual,
  like the boundary rows of a cotangent Laplacian. A sound row has about 1,
  and an open edge or corner of a flat surface also about 1 (the second
  moment of a half or quarter disc about its centre is that of the whole
  disc). Tested on a grid with a far fragment.
- **Why.** Such a row measures curvature at a far finer scale than asked
  for, on nodes whose geometry is meaningless at that scale; dropping its
  residual changes nothing elsewhere.
- **Result.** With the curvature penalty on, the field fit now progresses
  (cost −17 %): per-node correlation with the reference's local thickness
  0.771, Ct.Th of the cortical mask 0.592 mm (reference 0.614), cortex Dice
  0.509, bone Dice 0.989. The best agreement yet, but it still ran to its
  100 iterations (632 s).

### Why the field fit crawls

- **Found.** The solver now logs, per trial step, where the step and
  gradient measures are largest and their median and 99th percentile. By
  iteration 27 the median step was 2·10⁻⁵ of the noise, the 99th percentile
  4·10⁻³, and the largest 8·10⁻², always on a position $m$, at a different
  node each time, and shrinking by only about 10 % per iteration. Each
  linear solve stopped at a relative residual of 0.1 after about 4 CG
  iterations, because the forcing term $\min(0.1, \sqrt{g_{max}})$ follows the
  largest gradient, which stays above 10⁻². The slow modes are the ones the
  block-Jacobi preconditioner does not see: positions coupled over many
  nodes by the smoothing and curvature penalties. An outer iteration costs
  about 3 s of evaluation and a CG iteration about 0.25 s, so solving each
  step more accurately should be far cheaper than taking many more steps.
- **Decided.** A solver option, `cg_forcing` (the forcing term's cap,
  default 0.1 as before), to test tighter linear solves before touching the
  stopping tests.
- **Result.** With `cg_forcing = 0.01` each step took about twice the CG
  iterations, but the cost and the measures' percentiles followed the same
  path per outer iteration (iteration 16: cost 1.03006·10⁵, 99th
  percentile step 1.3·10⁻²; default, iteration 17: 1.03005·10⁵, 1.4·10⁻²).
  So the crawl is the Gauss–Newton iteration itself converging linearly on
  a few weakly determined positions, not inexact linear solves; the default
  stays 0.1.
- **Result.** Near-exact linear solves (relative residual 10⁻⁵, about 25 CG
  iterations each, so the preconditioned system is well conditioned)
  followed the same path too (iteration 10: 99th percentile step 3.5·10⁻²,
  against 3.2·10⁻² at iteration 11 by default): the slow convergence is the
  Gauss–Newton iteration's, not the linear solves'.
- **What the tail changes.** A fit stopped at 25 iterations against the one
  run to 100: bone Dice between them 0.99992, cortex 0.9936; thickness per
  node differs by a median of 0.25 µm, but by more than 10 µm at 4 % of the
  nodes (99th percentile 39 µm, largest 0.22 mm); Ct.Th 0.5949 against
  0.5917 mm. At the precision we want, that tail matters: the slow positions
  must converge faster, not be ignored by a looser stopping test.
- **Found, the cause.** The solver now logs every step's gain ratio ρ
  (actual over predicted decrease). It stayed above 1 throughout, rising
  from 1.46 to about 2. On a quadratic, a step from a curvature overestimated
  by a factor $c$ gives $\rho = (2c - 1)/c$ and shrinks the error by only
  $1 - 1/c$ per iteration. The Gauss–Newton product itself is right (it
  equals the Hessian on exact data, `gauss_newton_product_is_the_hessian_on_exact_data`).
  But Gauss–Newton neglects the residuals' second derivatives, and here
  the residuals are mostly model misfit (trabecular texture), not noise, so
  $J^\top J$ overestimates the curvature along the steps and every step falls
  short by a similar factor. The phantom's global stage (one profile for a
  whole bone, also a large misfit) showed the same: ρ = 1.365 at every step,
  its gradient shrinking by exactly $1 - 1/c$ = 0.36 per iteration.
- **Decided.** A line search along accepted steps with $\rho > 1$: the minimum
  of the parabola through the cost at $x$, its slope $g^\top s$ and the cost at
  the trial, at $\alpha^* = -g^\top s / \kappa$, $\kappa = 2(L(x') - L(x) - g^\top s)$ (from 1.25 to 10
  times the step), taken if it lowers the cost further. It costs one more
  evaluation only when $\rho > 1$, and is dimensionless and free of the
  problem's size. On the phantom's global stage: 12 → 9 iterations, the
  gradient falling 5–10× per iteration instead of 3×; the field stage
  (ρ ≈ 1) is unchanged.
- **Also found.** Early on, the largest step and gradient measures sat at
  nodes with almost no data (data weight 2000× below the mean): their
  measure divides by the node's data weight while the Gauss–Newton diagonal
  includes the penalties. Later the slowest nodes had ordinary weights, so
  this does not explain the crawl, but the measures are not meaningful at
  nodes the penalties alone determine. To revisit with the stopping tests.

### The volumetric start

- **Found.** On a 256-slice slab of TR_1 (15.5 mm, step 4), the volumetric
  field fit never leaves its start: the cost is unchanged over every step,
  with the PSF estimated (0.54 mm) or held at a sane value (0.107 / 0.147
  mm), and with or without the fibula excluded. Its start is one model
  fitted to all band voxels, whose thickness collapses to the lower bound
  (0.061 mm) when the band reaches deep into trabecular bone and the cortex
  varies a lot over the bone. On thin slabs (32 slices) the band holds only
  about 1 mm of bone and the fit progressed.
- **Decided.** A new option, `vol_init_from_local` (off by default until
  validated): every node starts from its own 1D local fit (trusted fits
  only, the rest from the 1D global model), and the PSF from the local fits'
  blur on thick-cortex nodes ($t > 3\sigma$, Treece & Gee 2015), less the profile
  smoothing in quadrature. The profiles are sampled once, for the density
  estimate and the start.
- **Why.** It keeps the volumetric model unchanged and replaces only the
  start; the 1D local fits see each node's own cortex.

- **Found next.** Started from the raw local fits, the field fit began at a
  cost of 4.7·10³¹, almost all of it the curvature penalty: single local fits
  are noisy from node to node, the fitted surfaces of such a start are very
  rough, and the curvature penalty (relative to the input surface) punishes
  that by many orders of magnitude more than the data. The PSF from the local
  fits was sane (0.139 / 0.126 mm; 127 000 of 140 000 fits trusted).
- **Decided.** Every node starts from the parameter-wise median of the
  trusted local fits within $\sigma_{reg}$ of it (robust to outlier fits; untrusted
  nodes take their neighbours' median).
- **Result.** The best agreement with the reference so far on the tall slab:
  CBM $t$ against the reference's local thickness per node correlates at
  0.69 (1D regularised: 0.41), median $t$ 0.386 mm (reference 0.42), Ct.Th
  of the cortical mask 0.76 mm (0.61), cortex Dice 0.54; 262 s at step 4.
  But the field fit still stops after two accepted steps: every further step
  raises the cost even at strong damping, which a consistent Gauss–Newton
  linearisation cannot do near a reasonable start. Suspects: the curvature
  penalty's linearisation, or a preconditioner block that is not positive
  definite (which would also explain a conjugate-gradient step of zero).
  Testing with the curvature penalty off.
- **Result, curvature penalty off.** The field fit progresses (cost −18 %),
  and the agreement is the best yet: per-node correlation 0.76, Ct.Th of the
  cortical mask 0.59 mm against the reference's 0.61 mm, cortex Dice 0.51,
  PSF 0.114 / 0.115 mm. So the curvature penalty's linearisation fails at
  such a state: **next**, check its gradient and Gauss–Newton product against
  finite differences there.
- **Found.** Without the curvature penalty the solve crawled to its 100
  iterations (342 s) with negligible changes of the cost: the gate of the
  step test (gradient ≤ √gtol, a maximum over 560 000 variables) is held up
  by a few awkward nodes. **Next**: a robust form of the gate (still free of
  units and of the problem's size), re-validated on the benchmarks.

### Control: the 1D regularised method

- The 1D regularised method on the same slab converges out of the box (70
  iterations, 1881 CG, 270 s at step 4), so the trouble is specific to the
  volumetric start.
- Its median thickness at the nodes, 0.418 mm, matches the reference's
  local thickness at the same nodes (0.403 mm); per node they correlate at
  0.41. But 12.5 % of nodes fit $t > 2$ mm (up to 4.2 mm), where the model
  probably takes dense trabecular or subchondral bone for cortex; Ct.Th of
  the resulting cortical mask is therefore 2.04 mm (reference 0.61) and its
  Dice 0.28. To check on the plateau blocks, where the reference is
  trustworthy.

### Plateau blocks

- Blocks of 20 × 20 mm in-plane and 15.5 mm tall (10 mm below the plateau
  surface, 5.5 mm above for the outside sampling), centred on each plateau:
  located from the tibia mask's top-surface height map, split at the spines,
  each block at the middle of its half's upper half (leaving out a 10 mm band
  around the spines). The fibula lies at low x in TR_1, so the low-x block is
  the lateral plateau, the high-x block the medial one.

### Solver stopping tests

- **Found.** The global solver's tests were relative to the whole problem
  (gradient to the total residual, step to the norm of all variables, cost
  decrease to the total cost): they pass trivially at scale, and the step
  test depends on where the intensity units put their zero.
- **Decided** (with the user): per-variable, dimensionless tests. Variables
  are scaled by their Jacobian, residuals by the noise (the weighted RMS
  residual); the gradient test is the cosine between a variable's Jacobian
  column and its own residuals, the step test the largest change a step
  makes in any node's predictions in units of the noise, tested on accepted
  steps near a stationary point (gradient $\le \sqrt{\mathrm{gtol}}$). Conjugate gradients
  stop in the preconditioned norm. Defaults `gtol = 1e-8`, `xtol = 1e-3`.
- **Validated.** Same accuracy on every method and size of the benchmark
  slabs (RMSE identical to 0.001 µm), run time −2 % overall; tests that the
  same problem in other length units (×1024) or with an intensity offset
  (+1000) takes the same iterations to the same solution.

### Penalty weights

- **Decided** (with the user): the regularised and volumetric penalties are
  weighted by the squared contrast $(\rho_c - \rho_s)^2$ ($\rho_s$ from the global model),
  not by $\rho_c^2$ as in our 2025 paper, which depends on the intensities' zero.

### Units

- **Decided** (with the user): compile-time units for the physical
  computations, own types (`typenum` exponents): a generic
  `Quantity<Length, IntensityContrast>` and two affine types, `Intensity`
  (absolute) and `Position`. Done so far: the profile model and its
  gradient, and the penalty weights.

### Speed

- Standard errors: computed only for the returned result (refinement's
  intermediate fits use residuals only), and 21.6 → 2.3 s on the benchmark
  slab with correlated noise.
- Node count: `grid_step` extracts the surface on a coarser grid (step 4: 18×
  fewer nodes); the field fit on a 32-slice slab went from 158 s to 6.6 s.
- Starts (`bone_hulls`): each bone on its own padded box, 11 min → 2 min on
  TR_1, identical results.
- Refinement builds its level set at the first move (a refinement that ends
  after its first fit never needs it; it was 46 % of a diagnostic run).

### Test geometry

- Thin axial slabs are cut by caps where the image ends; voxels whose
  nearest surface is a cap are dropped, so a 32-slice slab holds only about
  1 mm of bone and cannot test band depth. Use tall slabs, or blocks
  centred on the plateaus (where the reference mask is trustworthy).
