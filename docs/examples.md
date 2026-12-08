# Examples

Every method refining an automatic segmentation, on phantoms with exact
ground truth and on a clinical CT of both knees, and the regularised method
on an HR-pQCT proximal tibia against its provided masks. All methods start
from the same segmentation and use the same options apart from the method.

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
| local | 5 | yes | 6 | +47 | 154 | 9 | 0.948 |
| multigrid | 5 | yes | 10 | +11 | 43 | 7 | 0.980 |
| regularised | 5 | yes | 18 | +14 | 69 | 10 | 0.966 |
| spectral | 5 | yes | 30 | −6 | 14 | 4 | 0.991 |
| volumetric | 4 | yes | 61 | +2 | 27 | 6 | 0.985 |

### Distal tibia

![Distal tibia sections](../examples/images/phantom_distal_tibia_sections.png)

*Distal tibia phantom, middle axial slice; colours and zoom as for the
radius.*

![Distal tibia thickness maps](../examples/images/phantom_distal_tibia_maps.png)

*Distal tibia phantom, unrolled as for the radius. Top: fitted thickness.
Bottom: error, fitted minus true.*

| method | moves | converged | time (s) | Ct.Th bias (µm) | Ct.Th RMSE (µm) | periosteum RMSE (µm) | cortex Dice |
|---|---:|---|---:|---:|---:|---:|---:|
| local | 6 | yes | 13 | +48 | 190 | 14 | 0.957 |
| multigrid | 5 | yes | 20 | −4 | 47 | 8 | 0.984 |
| regularised | 7 | yes | 69 | +16 | 102 | 13 | 0.969 |
| spectral | 6 | yes | 68 | −24 | 31 | 7 | 0.989 |
| volumetric | 6 | yes | 250 | −5 | 35 | 7 | 0.987 |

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
| local | 2 | yes | 1 | +168 | 224 | 58 | 0.931 |
| multigrid | 2 | yes | 3 | +164 | 196 | 45 | 0.931 |
| regularised | 2 | yes | 2 | +150 | 167 | 47 | 0.935 |
| spectral | 2 | yes | 4 | +179 | 192 | 57 | 0.925 |
| volumetric | 2 | yes | 8 | +126 | 138 | 40 | 0.941 |

### Takeaways

- At HR-pQCT resolution the spectral profile model has the lowest thickness
  error of every method: 14 µm on the radius and 31 µm on the
  tibia, against 27 and 35 µm for the volumetric model and
  69 and 102 µm for the same regularised fit with the step
  model. The step model takes the trabeculae and pores next to the
  endosteum as cortex, or follows them with a bumpy endosteum; the spectral
  model explains them as texture.
  - It estimated, from each phantom's own profiles, a texture period of
    1.01 and 0.82 mm along the profiles (the
    phantoms' trabecular wavelength is 1 mm);
  - and a cortical texture 0.40 and 0.43 times the
    trabeculae's (the phantoms' cortices are porous).
- Its refinements converge (distal radius in 5 moves, 30 s; distal tibia in 6 moves, 68 s), in 1.6 and
  1.0 times the regularised step fit's time.
- The volumetric model is the most accurate of the step-model methods:
  27–35 µm at HR-pQCT resolution, about 6 times less than the local
  fit. Multigrid is next (43–47 µm); the regularised fit
  (69–102 µm) smooths over only its 500 nearest nodes, about
  0.8 mm at this node spacing.
- At clinical resolution trabeculae are not resolved: the spectral model
  finds no texture above the noise on the femur, where it is unweighted
  least squares, against the regularised step model with its near-surface
  weights: 192 against 167 µm. Every method
  overestimates the femur's cortex by 0.13–0.18 mm, where the cortex is
  mostly thinner than the blur.
- The periosteum is placed within 4–14 µm (a quarter of a voxel) at
  HR-pQCT resolution and 40–58 µm at clinical resolution.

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
because it made no progress for five fits.

| bone | local | multigrid | regularised | spectral | volumetric |
|---|---|---|---|---|---|
| right patella | 14 **not converged** | 13 | 5 | 5 | 5 |
| left patella | 13 **not converged** | 26 | 5 | 5 | 5 |
| right fibula | 13 **not converged** | 16 | 5 | 4 | 4 |
| left fibula | 13 **not converged** | 8 | 4 | 4 | 4 |
| right tibia | 13 **not converged** | 11 **not converged** | 6 | 5 | 7 |
| left tibia | 13 **not converged** | 11 **not converged** | 11 | 14 | 9 |
| left femur | 14 **not converged** | 16 **not converged** | 11 | 6 | 9 |
| right femur | 14 **not converged** | 17 **not converged** | 5 | 5 | 5 |
| run time, all bones | 1.6 min | 8.9 min | 9.6 min | 18.8 min | 12.1 min |

Bone outside the refined surface (cm³): the voxels of each bone's
thresholded and grown region more than 1 mm outside its refined periosteal
surface. Part of it is the blurred edge itself.

| bone | local | multigrid | regularised | spectral | volumetric |
|---|---:|---:|---:|---:|---:|
| right patella | 2.6 | 1.2 | 1.4 | 1.4 | 1.0 |
| left patella | 5.4 | 1.3 | 1.2 | 1.5 | 0.8 |
| right fibula | 1.7 | 0.6 | 0.4 | 0.3 | 0.2 |
| left fibula | 1.8 | 0.8 | 0.7 | 0.7 | 0.5 |
| right tibia | 12.0 | 11.4 | 3.3 | 2.4 | 2.5 |
| left tibia | 13.3 | 14.4 | 4.8 | 4.6 | 3.5 |
| left femur | 8.8 | 6.8 | 3.4 | 2.5 | 2.6 |
| right femur | 6.7 | 5.6 | 1.9 | 1.6 | 1.6 |

Median fitted cortical thickness, mm (5th–95th percentile):

| bone | local | multigrid | regularised | spectral | volumetric |
|---|---|---|---|---|---|
| right patella | 0.86 (0.05–3.46) | 0.93 (0.09–3.46) | 1.07 (0.29–3.13) | 1.04 (0.41–2.84) | 0.84 (0.12–2.82) |
| left patella | 0.86 (0.05–3.55) | 0.85 (0.10–3.43) | 1.04 (0.23–2.94) | 1.16 (0.39–2.57) | 0.78 (0.10–2.47) |
| right fibula | 0.84 (0.05–2.86) | 0.97 (0.25–2.85) | 0.87 (0.31–2.75) | 0.84 (0.36–2.59) | 0.79 (0.26–2.74) |
| left fibula | 0.84 (0.07–2.96) | 1.02 (0.21–3.05) | 0.95 (0.29–3.06) | 0.95 (0.38–2.98) | 0.87 (0.24–2.88) |
| right tibia | 0.67 (0.05–3.31) | 0.85 (0.07–3.42) | 0.91 (0.15–3.19) | 0.84 (0.19–3.21) | 0.74 (0.13–3.15) |
| left tibia | 0.72 (0.05–3.29) | 0.86 (0.09–3.30) | 1.01 (0.16–3.22) | 0.94 (0.18–3.30) | 0.80 (0.16–3.17) |
| left femur | 0.53 (0.05–2.29) | 0.61 (0.10–2.32) | 0.61 (0.20–2.32) | 0.52 (0.20–2.26) | 0.54 (0.17–2.30) |
| right femur | 0.51 (0.05–2.51) | 0.56 (0.10–2.53) | 0.55 (0.22–2.61) | 0.48 (0.23–2.55) | 0.51 (0.19–2.60) |

### Takeaways

- The regularised, spectral and volumetric fits refine clinical CT: they
  converge on all eight bones, the local fit on none and multigrid on four
  (the patellae and fibulae).
- With the local fit the surface drifts into the bone where profiles have no
  clear edge, leaving up to 13 cm³ of bone outside a tibia.
- The volumetric model leaves the least bone outside on almost every bone,
  0.2–3.5 cm³ against 0.4–4.8 cm³ for the regularised fit. The spectral
  model leaves 0.3–4.6 cm³: less than the regularised fit on the tibiae
  and femurs, within 0.1 cm³ of the volumetric model on the femurs and the
  right tibia, about 1 cm³ more on the left tibia; 19 min for all eight
  against 12 min.
- At 0.65 mm the trabeculae are not resolved, and the spectral model finds
  no texture on seven of the eight bones: there it is the regularised fit
  with correlated noise (an AR(2), SD 25–60 HU), without the near-surface
  weights and without profile smoothing. On the right tibia it finds a
  weak, slow resonance (a 5.4 mm period, SD 44 HU, about the noise's): the
  plateau's misfit, not trabeculae, but too weak to thin the cortex (that
  tibia converges in 5 moves and leaves the least bone outside of the 1D
  fits). Its cortices are thinner than the regularised step model's
  (tibia medians 0.84–0.94 mm, against 0.91–1.01 mm; volumetric
  0.74–0.80 mm).
- The injured left knee leaves more bone outside than the right with every
  method, and its femur and tibia need 1.5–2 times the moves.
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
| refinement | `refine_bones` on the tibia, the other bones excluded, at most 15 moves | 1D regularised, with the step and the spectral profile model |

Settings: the knee preset at 60.7 µm with profiles 5 mm out and 5 mm in,
$\rho_c$ estimated (754 mg HA/cm³), unconstrained normals, the surface on every
4th voxel (`grid_step=4`, about 180 000 nodes), `reg_sigma` 25 voxels
(1.52 mm) with neighbours reaching 3 σ. The spectral model is run with its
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
| moves | 15, **not converged** | 15, **not converged** | 15, **not converged** |
| run time | 15 min | 18 min | 24 min |
| bone Dice (start 0.987) | 0.981 | **0.993** | **0.993** |
| trabecular Dice | 0.898 | **0.977** | **0.976** |
| cortex Dice | 0.360 | **0.553** | 0.520 |
| Ct.Th in the region (provided: 0.80 mm) | 2.21 mm | 0.38 mm | 0.34 mm |
| noise: SD, lag-one correlation, length | | 131, 0.81, 0.17 mm | the same |
| texture: SD, period, length | | 174, 1.10 mm, 0.17 mm | on at 98% of nodes; medians 189, 1.09 mm, 0.19 mm |

![Convergence, fit by fit](../examples/images/hrpqct_periarticular_convergence.png)

**Convergence.** Per method and fit: the displacement the fit implies (RMS,
and the largest RMS over any region of 5 voxels' radius) against the
tolerances; the mask's change in the move that followed (voxels that changed
side, as a mean depth over the surface); and the fit's iterations.

- With the step model the periosteal surface is placed well (bone Dice
  0.98), but the cortex is not: it reaches two to three times deeper than
  the provided subchondral plate. Under the plate lies dense subchondral
  trabecular bone, and the three-level model, with one trabecular density
  per node, takes it as cortex. Its refined surface also folds into the bone
  where the plateau turns at its margin (section 5).
- The spectral model fits a thin plate along the bright subchondral line,
  and its trabecular and bone labels agree far better with the provided ones
  (Dice 0.98 and 0.99). Its texture is on: per scan an
  oscillation with a period of 1.1 mm and an SD of 174 mg HA/cm³; the
  noise is kernel-shaped (lag-one correlation 0.81, length 0.17 mm).
- Its cortex is thinner than the provided one (0.38 mm against 0.80 mm), and
  most of the disagreement left is where the provided cortex reaches 1–3 mm
  into the dense subchondral bone, or includes islands of it detached from
  the plate (sections 1–4 and 6). There the refined masks look closer to the
  image than the provided ones: the provided masks are a reference, not
  ground truth, under articular surfaces.
- No refinement converges in 15 moves, but the spectral ones come close:
  their masks change by under 0.01 voxel a move by the end, against 0.04
  for the step model, whose moves shrink by only about 5% each. With the
  texture per node the full fits move the surface by 0.002 mm RMS (the
  tolerance is 0.006 mm), and only the largest regional move stays just
  above its tolerance. What keeps moving is a patch of the tibia's side
  with almost no cortical shell, where a profile barely fixes the edge
  ([the spectral profile model](spectral.md), section 9).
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

Settings: the radius/tibia preset (normals in the slice plane) with
profiles 5 mm in, $\rho_c$ estimated, the surface on every 4th voxel,
`reg_sigma` 25 voxels with neighbours reaching 3 σ.

![Refined and provided compartments](../examples/images/hrpqct_standard_sites.png)

*Two axial slices per scan, a third and two thirds up the stack, step
model. Left: the refined cortex (green) and trabecular region (blue);
middle: the provided ones; right: where they differ.*

| | radius t0, step | radius t0, spectral | tibia t0, step | tibia t0, spectral | tibia t1, step | tibia t1, spectral |
|---|---:|---:|---:|---:|---:|---:|
| moves | 31, stalled | 39, stalled | 40, stalled | 60, out of moves | 39, stalled | 60, out of moves |
| run time | 1.6 min | 3.2 min | 3.4 min | 5.9 min | 3.4 min | 6.0 min |
| bone Dice | 0.994 | 0.996 | 0.995 | 0.997 | 0.994 | 0.997 |
| cortex Dice | 0.935 | 0.933 | 0.927 | 0.902 | 0.924 | 0.901 |
| trabecular Dice | 0.989 | 0.987 | 0.992 | 0.985 | 0.991 | 0.985 |
| periosteal distance, mean / 95th pct. / max (mm) | 0.05 / 0.14 / 0.86 | 0.04 / 0.09 / 0.39 | 0.09 / 0.30 / 1.13 | 0.06 / 0.14 / 0.63 | 0.09 / 0.31 / 2.74 | 0.06 / 0.14 / 0.63 |
| Ct.Th, refined (provided) | 1.14 (1.30) mm | 1.11 (1.30) mm | 1.45 (1.73) mm | 1.36 (1.73) mm | 1.44 (1.73) mm | 1.35 (1.73) mm |

- The periosteal surface agrees with the provided one to about a voxel on
  average (0.04–0.09 mm), and best with the spectral model, whose largest
  distance is 0.4–0.6 mm.
- The refined cortex is thinner than the provided one, by 0.15–0.4 mm:
  most of the differences are along the endosteal surface (magenta), which
  the refinement places farther out. Which of the two is closer to the
  image is still open.
- No refinement converges. At the distal end of the stack the cortical
  shell is all but absent in places, and there the fits keep moving the
  surface inwards by about half a voxel a move; refinement reports this as
  not converged rather than stopping on small moves.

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
| moves to converge | 6 |
| run time | 1.9 min |
| painted voxels kept inside the refined surface | 0.87 cm³ |

Distance from the automatic surface to the refined one, by distance from
the painted voxels:

| from the edit | nodes | median | 95th percentile | max |
|---|---:|---:|---:|---:|
| within 1 mm | 3 011 | 0.68 mm | 3.77 mm | 4.58 mm |
| 1–5 mm | 1 922 | 0.12 mm | 0.37 mm | 0.63 mm |
| more than 5 mm | 74 911 | 0.02 mm | 0.11 mm | 0.74 mm |

- The rough painting only has to contain the missed cortex: refinement
  pulls the surface in onto the faint cortex, keeping 0.87 of the 1.90 cm³
  painted, up to 4.6 mm outside the automatic surface.
- Away from the edit the surface stays where it was (0.02 mm median more
  than 5 mm away); the corrected bone converges in 6 moves, under two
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
