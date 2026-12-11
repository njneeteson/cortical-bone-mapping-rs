# Examples

Refinement of an automatic segmentation:

- every method, on phantoms with exact ground truth and on a clinical CT of
  both knees;
- the regularised method with the step and the spectral profile model, on
  HR-pQCT scans of a proximal tibia and of the distal radius and tibia,
  against the masks that came with them;
- refinement again after a correction by hand, on the knee.

Within an example, all methods start from the same segmentation and use
the same options apart from the method.

| method | in the figures |
|---|---|
| local | one fit per profile, no regularisation (Treece et al. 2010) |
| multigrid | control points, coarse to fine (Neeteson & Boyd 2025) |
| regularised | spatially regularised fit (Neeteson & Boyd 2025) |
| spectral | the regularised fit with the spectral profile model: trabecular texture and correlated noise as the profile's covariance |
| volumetric | volumetric model, the voxels of a band around the surface |

## Phantoms

Phantoms from `cbm.site_phantom`, with parameters from the literature:

| phantom | scanner | voxels (mm) | PSF σ (mm) | noise σ | cortex (mm) | start |
|---|---|---|---|---:|---|---|
| distal radius | HR-pQCT | 0.061 | 0.08 | 40 | 0.85 mean, 0.2 min, porous; ulna 3 mm away | `hull_segmentation` |
| distal tibia | HR-pQCT | 0.061 | 0.08 | 40 | 1.3 mean, 0.2 min, porous; fibula 3 mm away | `hull_segmentation` |
| proximal femur | clinical CT | 0.75 × 0.75 × 1.0 | 0.5–0.6 | 30 | 0.3–3.5; acetabulum next to the head | `bone_hulls`, 4 mm closing |

Errors are measured along each node's sampling line against the exact
crossings of the true surfaces. The end slices of the shafts (where the
image cuts the bone) are left out.

### Distal radius

![Distal radius sections](../examples/images/phantom_distal_radius_sections.png)

*Distal radius phantom, middle axial slice. Each column is one method.
Green dashed: true periosteal and endosteal surfaces. Yellow dotted: the
starting segmentation (convex hull). Red: refined periosteal surface. Blue:
fitted endosteal surface. Bottom row: the 4 mm white box, enlarged, placed
where the local fit's endosteum is farthest from the truth.*

![Distal radius thickness maps](../examples/images/phantom_distal_radius_maps.png)

*Distal radius phantom, the whole surface unrolled: angle around the shaft
(horizontal) by height (vertical), in 2° bins. Top: fitted cortical
thickness. Bottom: thickness error, fitted minus true (red: too thick,
blue: too thin).*

| method | moves | converged | time (s) | Ct.Th bias (µm) | Ct.Th RMSE (µm) | periosteum RMSE (µm) | cortex Dice |
|---|---:|---|---:|---:|---:|---:|---:|
| local | 9 | yes | 9 | +47 | 154 | 9 | 0.948 |
| multigrid | 9 | yes | 15 | +9 | 41 | 5 | 0.981 |
| regularised | 9 | yes | 21 | +13 | 69 | 10 | 0.966 |
| spectral | 8 | yes | 32 | −6 | 14 | 5 | 0.992 |
| volumetric | 10 | yes | 89 | +5 | 25 | 5 | 0.987 |

### Distal tibia

![Distal tibia sections](../examples/images/phantom_distal_tibia_sections.png)

*Distal tibia phantom, middle axial slice; colours and zoom as for the
radius.*

![Distal tibia thickness maps](../examples/images/phantom_distal_tibia_maps.png)

*Distal tibia phantom, unrolled as for the radius. Top: fitted thickness.
Bottom: error, fitted minus true.*

| method | moves | converged | time (s) | Ct.Th bias (µm) | Ct.Th RMSE (µm) | periosteum RMSE (µm) | cortex Dice |
|---|---:|---|---:|---:|---:|---:|---:|
| local | 9 | yes | 17 | +48 | 191 | 14 | 0.957 |
| multigrid | 9 | yes | 29 | −6 | 43 | 7 | 0.985 |
| regularised | 9 | yes | 57 | +15 | 102 | 14 | 0.969 |
| spectral | 9 | yes | 75 | −24 | 31 | 7 | 0.989 |
| volumetric | 10 | yes | 263 | −6 | 29 | 7 | 0.989 |

### Proximal femur

![Proximal femur sections](../examples/images/phantom_proximal_femur_sections.png)

*Proximal femur phantom at clinical resolution, middle coronal slice
(femoral head, neck and shaft; the acetabulum curves around the head). Colours as
for the radius. Bottom row: the 24 mm white box, enlarged, placed where the local fit's
endosteum is farthest from the truth.*

![Proximal femur thickness maps](../examples/images/phantom_proximal_femur_maps.png)

*Proximal femur phantom, the refined surface seen from the front. Top:
fitted cortical thickness. Bottom: error, fitted minus true. The thin dark
red line where the neck meets the shaft, in every method, is a concave
crease, where the cortex is not locally flat as the model assumes.*

| method | moves | converged | time (s) | Ct.Th bias (µm) | Ct.Th RMSE (µm) | periosteum RMSE (µm) | cortex Dice |
|---|---:|---|---:|---:|---:|---:|---:|
| local | 9 | yes | 3 | +171 | 227 | 59 | 0.938 |
| multigrid | 9 | yes | 6 | +166 | 198 | 42 | 0.940 |
| regularised | 9 | yes | 5 | +150 | 168 | 45 | 0.943 |
| spectral | 9 | yes | 7 | +179 | 192 | 50 | 0.933 |
| volumetric | 9 | yes | 12 | +127 | 139 | 37 | 0.953 |

### Takeaways

- At HR-pQCT resolution the spectral profile model and the volumetric model
  have the lowest thickness errors: 14 µm on the radius and 31 µm on the
  tibia for the spectral model, against 25 and 29 µm for the volumetric model and
  69 and 102 µm for the same regularised fit with the step
  model. The step model takes the trabeculae and pores next to the
  endosteum as cortex, or follows them with a bumpy endosteum; the spectral
  model explains them as texture.
  - It estimated, from each phantom's own profiles, a texture period of
    1.01 and 0.82 mm along the profiles (the
    phantoms' trabecular wavelength is 1 mm);
  - and a cortical texture 0.40 and 0.43 times the
    trabeculae's (the phantoms' cortices are porous).
- Its refinements converge (distal radius in 8 moves, 31 s; distal tibia in 9 moves, 70 s), in 1.5 and
  1.3 times the regularised step fit's time. Every refinement here takes 8–10
  moves: a vertex is shown to have settled over a window of eight moves.
- The volumetric model is the most accurate of the step-model methods:
  25–29 µm at HR-pQCT resolution, about 6 times less than the local
  fit. Multigrid is next (41–43 µm); the regularised fit
  (69–102 µm) smooths over only its 500 nearest nodes, about
  0.8 mm at this node spacing.
- At clinical resolution trabeculae are not resolved: the spectral model
  finds no texture above the noise on the femur, where it is unweighted
  least squares, against the regularised step model with its near-surface
  weights: 192 against 168 µm. Every method
  overestimates the femur's cortex by 0.13–0.18 mm, where the cortex is
  mostly thinner than the blur.
- The periosteum is placed within 5–14 µm (a quarter of a voxel) at
  HR-pQCT resolution and 37–59 µm at clinical resolution.

## Clinical knee CT

A clinical CT of both knees (GE Revolution GSI, 0.65 × 0.65 mm pixels,
0.625 mm slices, not density-calibrated), used with the subject's
permission; the image is not in the repository. The left knee had an injury
in which bone broke off the femur and the patella; the right knee is
uninjured. There is no ground truth.

| step | call | here |
|---|---|---|
| threshold | `otsu_thresholds(image, floor=-500)` | 271 HU |
| bones | `separate_bones` with a landmark in each bone | 8 bones |
| thin cortex | `grow_bones` above `soft_tissue_threshold` | 152 HU |
| start | `bone_hulls(closing_radius=4.0)` | one closed surface per bone |
| refinement | `refine_bones`, every other bone excluded | per method, below |

Shared by every method: profiles 4 mm out and 8 mm in at 0.25 mm,
per-node densities (`global_params=()`), $\rho_c$ estimated once for all eight
bones (1488 HU), `reg_sigma` 3 mm over 500 neighbours (regularised,
volumetric), multigrid spacings 16, 8, 4 and 2 mm, at most 150 moves. The
volumetric model's PSF, fitted to all eight bones: 0.67 mm in-plane, 0.74 mm
along the scanner axis.

### Refinement

![Volumetric refinement of both knees](../examples/images/knee_refinement.gif)

*Volumetric refinement of all eight bones, one frame per move. Each row is
one knee: coronal, sagittal and axial sections, and a 3D view from the
lateral side: the whole sagittal section of the image, the translucent
surface of each bone, and each bone's section drawn on the image. Yellow
dashed: the starting segmentation. Solid: the refined
periosteal surface, coloured by bone. Soft tissue more than 10 mm from the
start is blanked in the sections (display only). The surfaces move about
1 mm in median over the whole refinement, most of it in the first two moves.*

### Final surfaces

![Right knee, every method](../examples/images/knee_right_sections.png)

*Right (uninjured) knee, the final surfaces of each method (rows).
Sections through the femur and patella, and axial through the femoral
condyles. Yellow dashed: start. Solid, coloured by bone: refined periosteal
surface. Magenta dotted: fitted endosteal surface (the inner edge of the
cortex).*

![Left knee, every method](../examples/images/knee_left_sections.png)

*Left (injured) knee, as above.*

![Thickness maps](../examples/images/knee_thickness.png)

*Fitted cortical thickness on the refined surfaces of each method (rows),
each knee from the front and the back, on one colour scale (0–3 mm).*

### Results

Moves until convergence; **not converged** means the refinement stopped
because it made no progress for eight fits.

| bone | local | multigrid | regularised | spectral | volumetric |
|---|---|---|---|---|---|
| right patella | 17 **not converged** | 19 | 11 | 9 | 16 |
| left patella | 16 **not converged** | 24 | 12 | 9 | 9 |
| right fibula | 17 **not converged** | 9 | 15 | 9 | 9 |
| left fibula | 17 **not converged** | 9 | 9 | 9 | 9 |
| right tibia | 16 **not converged** | 16 **not converged** | 17 | 13 | 20 |
| left tibia | 16 **not converged** | 16 **not converged** | 18 | 20 | 11 |
| left femur | 17 **not converged** | 20 **not converged** | 19 | 20 | 21 |
| right femur | 17 **not converged** | 20 **not converged** | 16 | 9 | 9 |
| run time, all bones | 2.0 min | 10.2 min | 10.8 min | 20.0 min | 13.5 min |

Bone outside the refined surface (cm³): the voxels of each bone's
thresholded and grown region more than 1 mm outside its refined periosteal
surface. Part of it is the blurred edge itself.

| bone | local | multigrid | regularised | spectral | volumetric |
|---|---:|---:|---:|---:|---:|
| right patella | 4.6 | 1.2 | 1.6 | 1.6 | 1.1 |
| left patella | 8.3 | 1.3 | 1.5 | 1.8 | 0.9 |
| right fibula | 2.8 | 0.5 | 0.6 | 0.5 | 0.4 |
| left fibula | 2.5 | 0.8 | 0.9 | 1.0 | 0.7 |
| right tibia | 18.9 | 22.1 | 3.8 | 3.0 | 2.6 |
| left tibia | 18.0 | 28.7 | 5.0 | 4.7 | 3.5 |
| left femur | 12.8 | 10.8 | 3.5 | 2.8 | 2.7 |
| right femur | 10.0 | 10.7 | 2.3 | 1.9 | 1.8 |

Median fitted cortical thickness, mm (5th–95th percentile):

| bone | local | multigrid | regularised | spectral | volumetric |
|---|---|---|---|---|---|
| right patella | 0.88 (0.05–3.55) | 0.92 (0.08–3.48) | 1.10 (0.30–3.14) | 1.05 (0.42–2.85) | 0.85 (0.11–2.82) |
| left patella | 1.19 (0.05–3.77) | 0.85 (0.11–3.43) | 1.06 (0.25–2.95) | 1.17 (0.42–2.59) | 0.78 (0.10–2.46) |
| right fibula | 0.79 (0.05–2.82) | 0.96 (0.24–2.86) | 0.87 (0.32–2.75) | 0.85 (0.37–2.58) | 0.79 (0.26–2.74) |
| left fibula | 0.81 (0.05–2.93) | 1.02 (0.21–3.06) | 0.95 (0.29–3.05) | 0.95 (0.38–2.97) | 0.87 (0.23–2.88) |
| right tibia | 0.66 (0.05–3.24) | 0.73 (0.05–3.23) | 0.91 (0.16–3.18) | 0.87 (0.20–3.21) | 0.75 (0.13–3.15) |
| left tibia | 0.71 (0.05–3.25) | 0.74 (0.05–3.19) | 1.01 (0.16–3.22) | 0.95 (0.18–3.30) | 0.79 (0.16–3.17) |
| left femur | 0.51 (0.05–2.26) | 0.59 (0.09–2.29) | 0.61 (0.20–2.31) | 0.53 (0.21–2.25) | 0.54 (0.17–2.30) |
| right femur | 0.49 (0.05–2.48) | 0.54 (0.09–2.48) | 0.55 (0.22–2.61) | 0.48 (0.23–2.53) | 0.51 (0.19–2.60) |

### Takeaways

- The regularised, spectral and volumetric fits refine clinical CT: they
  converge on all eight bones, the local fit on none and multigrid on four
  (the patellae and fibulae), in 9–21 moves.
- With the local fit the surface drifts into the bone where profiles have no
  clear edge, leaving up to 19 cm³ of bone outside a tibia; multigrid drifts
  the same way on the tibiae and femurs.
- The volumetric model leaves the least bone outside on every bone,
  0.4–3.5 cm³ against 0.6–5.0 cm³ for the regularised fit. The spectral
  model leaves 0.5–4.7 cm³: less than the regularised fit on the tibiae
  and femurs, within 0.1 cm³ of the volumetric model on the femurs,
  0.4–1.2 cm³ more on the tibiae; 20 min for all eight against 14 min.
- At 0.65 mm the trabeculae are not resolved, and the spectral model finds
  no texture on seven of the eight bones: there it is the regularised fit
  with correlated noise (an AR(2), SD 25–60 HU), without the near-surface
  weights and without profile smoothing. On the right tibia it finds a
  weak, slow resonance (a 5.4 mm period, SD 43 HU, about the noise's): the
  plateau's misfit, not trabeculae, but too weak to thin the cortex (that
  tibia leaves the least bone outside of the 1D fits). Its cortices are
  thinner than the regularised step model's (tibia medians 0.87–0.95 mm,
  against 0.91–1.01 mm; volumetric 0.75–0.79 mm).
- The injured left knee leaves more bone outside than the right with every
  method (over its four bones), and its femur needs 1.2–2.3 times the moves
  of the right one.
- The thickness pattern is the same for every method: thin (≲ 0.5 mm)
  subchondral shells, a thick anterior patella and diaphyseal cortices of
  2–3.5 mm.
- At the posteromedial corner of the left femoral condyle a thin cortex
  fades to 50–110 HU over about 10 mm, barely above soft tissue
  (57 ± 22 HU). The automatic start cannot grow into it, and the surface
  follows the brighter condyle about 3 mm inside it; a quick correction by
  hand fixes it (below).

## HR-pQCT proximal tibia

An XtremeCT II scan of a right proximal tibia (60.7 µm voxels; TRIKNEE,
participant 22, scan 1), used with the participant's permission; the image
is not in the repository. It comes with cortical and trabecular masks and
the periarticular analysis regions below the medial and lateral contact
surfaces. We compare in those regions, each column of them extended up
through the articular surface to 1 mm above the bone, where the reference
cortex is the subchondral plate.

| step | call | here |
|---|---|---|
| slab | the regions' slices, 6 mm below, 6 mm above the bone | 468 × 1267 × 1573 voxels |
| bones | `label_bones(image, 320)` (mg HA/cm³), the tibia by overlap with the provided mask | |
| start | `bone_hulls(closing_radius=4.0)` | bone Dice 0.987 in the region |
| refinement | `refine_bones` on the tibia, the other bones excluded, `RefineOptions.preset("knee")` (at most 60 moves) | 1D regularised, with the step and the spectral profile model |

Settings: `Options.preset("knee")` at 60.7 µm, with profiles 5 mm out and 5 mm
in, $\rho_c$ estimated (756 mg HA/cm³), unconstrained normals, the surface on
every 4th voxel (`grid_step=4`, about 175 000 nodes), `reg_sigma` 25 voxels
(1.52 mm) with neighbours reaching 3 σ, `reg_absolute` 0.3, and the
refinement with `freeze=False`: the settings that make the radius and tibia
converge (below). The spectral model is run with its
texture per scan (the default) and per node; it fits the profiles
unsmoothed (the preset smooths them by 3 samples for the step model).

![Sections where the masks disagree most: step model](../examples/images/hrpqct_periarticular_regularized.png)

**The step model.** The six sections (three coronal, three sagittal, 10 mm
windows) where the refined labels disagree most with the provided ones.
Left: the provided masks; middle: the refined masks; right: where the labels
(cortex green, trabecular blue, background) differ, in the region.

![Sections where the masks disagree most: spectral model](../examples/images/hrpqct_periarticular_spectral.png)

**The spectral model** (texture per scan), the same way.

![The refined surface with the sections](../examples/images/hrpqct_periarticular_context.png)

The refined periosteal surface over the region, translucent, with the six
sections in place.

| | 1D regularised, step | spectral, texture per scan | spectral, texture per node |
|---|---:|---:|---:|
| moves | 60, **not converged** | 60, **not converged** | 46, **stalled** |
| run time | 52 min | 71 min | 61 min |
| bone Dice (start 0.987) | 0.974 | 0.970 | **0.977** |
| trabecular Dice | 0.877 | 0.935 | **0.943** |
| cortex Dice | **0.320** | 0.109 | 0.137 |
| Ct.Th in the region (provided: 0.80 mm) | 2.31 mm | 0.17 mm | 0.18 mm |
| noise: SD, lag-one correlation, length | | 130, 0.81, 0.17 mm | the same |
| texture: SD, period, length | | 174, 1.11 mm, 0.17 mm | on at 97% of nodes; medians 191, 1.09 mm, 0.18 mm |

**A known limitation: this refinement does not converge.** None of the
three fits converges, and the masks get worse the longer they run. The
vertices still moving one way fall from 188 000 to about 6 500 with the step
model, but stay near 90 000 with the spectral model until it stalls or runs
out of moves. In an earlier run limited to 15 moves (and with the surface
frozen where it had settled) the masks were better: bone Dice 0.981 with the
step model and 0.993 with the spectral one, cortex Dice 0.36 and 0.55. The
surface creeps where its profiles barely fix the edge: under the articular
surface, where the subchondral plate is thin and the bone beneath it is
dense. On the spectral model the plate also thins move by move (mean
thickness 0.15 mm at the start, 0.08 mm at the end). This is open, to be
fixed in later work; until then, treat refined masks at the periarticular
knee as unconverged.

![Convergence, fit by fit](../examples/images/hrpqct_periarticular_convergence.png)

**Convergence.** Per method and fit: the vertices in regions still moving
one way (refinement has converged when a full fit leaves none); the mask's
change in the move that followed (voxels that changed side, as a mean depth
over the surface); and the fit's iterations.

- With the step model the periosteal surface is placed fairly well (bone Dice
  0.97), but the cortex is not: it reaches about three times deeper than
  the provided subchondral plate. Under the plate lies dense subchondral
  trabecular bone, and the three-level model, with one trabecular density
  per node, takes it as cortex: a band of nearly even thickness wherever
  the provided cortex is thin (sections 2 and 5).
- The spectral model's plate thins to a line, a voxel or two thick, along
  the top of the bone (every section), so its cortex Dice is the lowest and
  its trabecular Dice the highest. In the 15-move run it fitted a plate
  along the bright subchondral line (0.38 mm); the extra moves thin it
  further without converging. Its texture is on: per scan an oscillation
  with a period of 1.1 mm and an SD of 174 mg HA/cm³; the noise is
  kernel-shaped (lag-one correlation 0.81, length 0.17 mm).
- Much of the disagreement in all three is where the provided cortex
  reaches 1–3 mm into the dense subchondral bone, or includes islands of it
  detached from the plate (sections 1, 3, 4 and 6). The provided masks are
  a reference, not ground truth, under articular surfaces.
- The per-node spectral run stops itself after 46 moves: the refinement
  reports a stall (no progress in 8 fits, 42 000 vertices still moving one
  way) and suggests longer outside profiles, since 0.2% of its profiles put
  the edge at their outer end.
- The local method (no regularisation) diverges here: every move is larger
  than the last, the untrusted fits grow from 510 to 24 500 in 12 moves and
  the surface roughens from 188 000 to over a million nodes. The volumetric
  method is not shown yet: its refinement on HR-pQCT still needs work (each
  move rebuilds a band of about 345 million voxels on this slab).

## HR-pQCT radius and tibia

Three XtremeCT II scans at the standard ultradistal sites (60.7 µm voxels,
168 slices): one participant's left radius at time point 0 and left tibia at
time points 0 and 1. The images are not in the repository. They come with
the standard analysis' compartment masks (periosteal, cortical and
trabecular), which we compare with. We leave out 0.5 mm at each end of the
stack, where the image cuts the bone.

| step | call | here |
|---|---|---|
| bones | `label_bones(image, 320)` (mg HA/cm³), the radius or tibia the largest | |
| start | `bone_hulls(closing_radius=4.0)` | |
| refinement | `refine_bones` on the radius or tibia, the ulna or fibula excluded, at most 60 moves | 1D regularised, with the step and the spectral profile model |

Settings: `Options.preset("radius_tibia")` and
`RefineOptions.preset("radius_tibia")` as they are ([Presets](guide/scanners.md)):
normals in the slice plane, profiles 5 mm in, $\rho_c$ fixed at 1000 mg
HA/cm³, the surface on every 4th voxel, `reg_sigma` 25 voxels with
neighbours reaching 3 σ, absolute smoothing `reg_absolute` 0.3, at most 300
iterations per fit, and no freezing. The images are calibrated, so $\rho_c$ can be
fixed: the estimates were 1090 (tibia) and 1144 (radius), and of 1000, 1200
and the estimate, 1000 gave a cortex closest to the provided one on both.

![Refined and provided compartments](../examples/images/hrpqct_standard_sites.png)

*Two axial slices per scan, a third and two thirds up the stack, step
model. Left: the refined cortex (green) and trabecular region (blue);
middle: the provided ones; right: where they differ.*

| | radius t0, step | radius t0, spectral | tibia t0, step | tibia t0, spectral | tibia t1, step | tibia t1, spectral |
|---|---:|---:|---:|---:|---:|---:|
| moves | 27, converged | 19, converged | 25, converged | 36, converged | 22, converged | 28, converged |
| run time | 1.6 min | 3.6 min | 2.4 min | 6.0 min | 2.4 min | 6.4 min |
| bone Dice | 0.997 | 0.997 | 0.996 | 0.998 | 0.996 | 0.998 |
| cortex Dice | 0.960 | 0.947 | 0.945 | 0.931 | 0.945 | 0.927 |
| trabecular Dice | 0.993 | 0.989 | 0.994 | 0.989 | 0.994 | 0.989 |
| periosteal distance, mean / 95th pct. / max (mm) | 0.03 / 0.09 / 0.73 | 0.03 / 0.06 / 0.39 | 0.07 / 0.23 / 1.07 | 0.04 / 0.12 / 0.47 | 0.07 / 0.24 / 1.06 | 0.04 / 0.12 / 0.52 |
| endosteal distance, mean / 95th pct. / max (mm) | 0.05 / 0.14 / 0.79 | 0.08 / 0.23 / 0.81 | 0.09 / 0.26 / 1.36 | 0.16 / 0.48 / 1.14 | 0.09 / 0.27 / 1.33 | 0.16 / 0.52 / 1.30 |
| Ct.Th, refined (provided) | 1.24 (1.30) mm | 1.14 (1.30) mm | 1.54 (1.73) mm | 1.47 (1.73) mm | 1.53 (1.72) mm | 1.45 (1.72) mm |

- Every refinement converges, in 19–36 moves (the spectral model with
  pores, in the results file, in 16–38).
- The periosteal surface agrees with the provided one to about a voxel on
  average (0.03–0.07 mm), and best with the spectral model, whose largest
  distance is 0.4–0.5 mm.
- The field of view clips the tibia along one side. Only the first and last
  slices are taken as cutting the bone (`cut_faces`), so the surface stays
  closed along that side, as the provided masks are.
- The refined cortex is thinner than the provided one, by 0.06–0.27 mm:
  most of the differences are along the endosteal surface (magenta), which
  the refinement places farther out, more so with the spectral model. Which
  of the two is closer to the image is still open.
- The two tibia scans (time points 0 and 1) give Ct.Th within 0.02 mm of
  each other with either model.

## Correcting a segmentation

Where the automatic segmentation misses bone, the mask can be corrected
roughly by hand in any segmentation editor and refined again. The library
takes and returns arrays; reading and writing files is left to the user (the
scripts use `nibabel`).

| step | here |
|---|---|
| 1. export | the volumetric result as a NIfTI label map on the CT's grid, one label per bone (`knee.py --export`) |
| 2. correct | in ITK-SNAP: paint roughly *outside* the missed cortex; here 1.9 cm³ added to the left femur over 31 mm (50 slices) |
| 3. refine again | the corrected labels as the start of `refine_bones` for the edited bone only, with the scan's $\rho_c$ and PSF held and the other bones excluded |

```python
labels = ...                                     # the corrected label map, as an array on the image grid
results = cbm.refine_bones(image, labels, spacing, bones=[left_femur], options=options,
                           names=names, shared=False)   # options: the scan's rho_c and PSF fixed
```

![Correction of the left femur](../examples/images/knee_correction_left_femur.png)

*The posteromedial corner of the left femoral condyle, two axial sections
and a sagittal section through the edit. Top: the automatic result (blue).
Middle: the mask corrected by hand (yellow dashed), the painted voxels in
red. Bottom: the surface refined from the correction (blue), with the
corrected mask (yellow dashed) and the automatic result (white dotted).*

![Refinement from the correction](../examples/images/knee_correction_left_femur.gif)

*Refinement of the left femur from the hand-corrected mask, one frame per
move, in the same sections.*

| | left femur |
|---|---:|
| painted by hand | 1.90 cm³ |
| moves to converge | 16 |
| run time | 2.1 min |
| painted voxels kept inside the refined surface | 0.76 cm³ |

Distance from the automatic surface to the refined one, by distance from
the painted voxels:

| from the edit | nodes | median | 95th percentile | max |
|---|---:|---:|---:|---:|
| within 1 mm | 2 935 | 0.43 mm | 3.63 mm | 4.29 mm |
| 1–5 mm | 1 926 | 0.11 mm | 0.37 mm | 0.62 mm |
| more than 5 mm | 74 956 | 0.02 mm | 0.11 mm | 0.47 mm |

- The rough painting only has to contain the missed cortex: refinement
  pulls the surface in onto the faint cortex, keeping 0.76 of the 1.90 cm³
  painted, up to 4.3 mm outside the automatic surface.
- Away from the edit the surface stays where it was (0.02 mm median more
  than 5 mm away); the corrected bone converges in 16 moves, under three
  minutes.

## Reproducing

```bash
pip install ./python[docs]
cd examples
python phantoms.py                     # examples/results/phantoms.json, examples/images/phantom_*
python knee.py /path/to/DICOM          # examples/results/knee.json, examples/images/knee_* (the CT is not public)
python knee.py /path/to/DICOM --redraw --export OUT_DIR          # the volumetric labels as NIfTI, to correct
python knee_correction.py /path/to/DICOM AUTOMATIC.nii.gz CORRECTED.nii.gz   # examples/images/knee_correction_*
python hrpqct_periarticular.py /path/to/TRIKNEE TRIKNEE_22_TR_1      # examples/results/hrpqct_periarticular.json, examples/images/hrpqct_periarticular_* (not public)
python hrpqct_standard_sites.py /path/to/scans OUT_DIR    # examples/results/hrpqct_standard_sites.json, examples/images/hrpqct_standard_sites.png; the full review figures in OUT_DIR
```

Each results file records the hash of the code and inputs that produced it;
`--redraw` redraws the figures from the last run only if that hash still
matches.
