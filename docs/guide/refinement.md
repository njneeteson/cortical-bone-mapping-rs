# Automatic segmentation

CBM needs a segmentation of the bone's outer surface, but it does not need
an exact one. Refinement starts from a rough segmentation that contains the
bone, fits, moves the surface onto the fitted periosteum, and repeats until
the surface stops moving. The endosteum comes from the fitted thickness.

```python
start = cbm.hull_segmentation(image)                     # threshold 320 + per-slice convex hull
options = cbm.Options.preset("radius_tibia", rho_c="estimate")
rr = cbm.refine_segmentation(image, start, options=options, method="volumetric")
```

## Starting segmentations

The start should contain the bone and should not leak into the marrow or a
neighbouring bone.

{func}`~cortical_bone_mapping_rs.hull_segmentation`
: Threshold, binary median to remove speckle, the largest 3D component, then
  the convex hull of every slice along axis 0. A hull cannot leak through a
  porous cortex into the marrow; its errors are bulges over concave parts of
  the periosteum, which refinement removes. For one bone, such as a distal
  radius or tibia; the largest component drops the ulna or fibula.

{func}`~cortical_bone_mapping_rs.bone_hulls`
: Per-bone starts for several bones, kept apart. With `closing_radius`
  (e.g. 4 mm) each bone's hull is replaced by a "local convex hull" that
  keeps wide concavities such as the femoral notch. See
  [several bones](several_bones.md).

Your own segmentation
: Any mask works as a start, e.g. one from a threshold or a manual contour.

{func}`~cortical_bone_mapping_rs.buie_segmentation` implements the
dual-threshold method of Buie et al. (2007) for comparison. It returns
periosteal, cortical and trabecular masks.

## Which fit to refine with

`refine_segmentation` takes every option of the fit. In the
[examples](../examples.md):

- on the HR-pQCT phantoms every method converges from a convex hull, and the
  volumetric model is the most accurate (thickness RMSE 26–34 µm);
- on the clinical knee CT only the regularised and volumetric fits converge
  on every bone; use one of them.

The regularised fit is the cheaper of the two:

```python
rr = cbm.refine_segmentation(image, start, options=options, method="regularized")
```

Accuracy on real HR-pQCT scans is still to be measured.

## Refinement options

Refinement options go in a {class}`~cortical_bone_mapping_rs.RefineOptions`
or as keywords:

```python
refine = cbm.RefineOptions(refine_iterations=50, relaxation=0.5)
rr = cbm.refine_segmentation(image, start, options=options, refine=refine)
```

| option | default | |
|---|---|---|
| `refine_iterations` | 20 | maximum number of moves |
| `relaxation` | 0.5 | fraction of the fitted displacement applied per move |
| `extrapolate` | on | jump steadily decaying moves to where they lead |
| `level_set` | on | carry the surface as a level set and remesh every move, so it cannot fold |
| `freeze` | on | stop refitting regions that have converged |
| `keep_history` | off | keep every intermediate surface (`rr.surfaces`) |
| `verbose` | on | one line per move on stderr |

Level-set remeshing and freezing are on by default because they made
refinement converge on the clinical knee CT.

The scanner's parameters (an estimated $\rho_c$, the volumetric PSF) are held
fixed during a pass and re-estimated on the refined surface between passes
(`scanner_passes`, default up to 3).

## Convergence

```python
rr.converged          # a full fit left no region still moving one way
rr.stalled            # it stopped making progress
rr.message            # why it stopped, with a diagnosis if it stalled
rr.history            # one dict per fit: displacement, thickness, vertices still moving
```

Refinement judges convergence by the direction of the moves, not their
size. A vertex whose last five moves all point the same way is still moving,
however slowly, because a slow drift is not convergence. A vertex whose moves
change sign is settling about its position. Refinement has converged when a
full fit leaves no region (5 voxels across, `region_radius`) mostly still
moving. Where the moves shrink steadily, refinement jumps to where they lead
(Aitken extrapolation) instead of taking dozens of ever smaller moves; turn
this off with `extrapolate=False`. If it hits `refine_iterations` first, the
masks are still the last surface; check `rr.message`.

Where the image cuts the bone (the first and last slices of a scan), the
cut end follows the bone's surface next to it. Images cropped close to the
bone in the other directions are padded internally, so the surface can lie
against the image's edge.

## Excluding other structures

`exclude` marks voxels that belong to something else, such as another bone.
Profile samples there get no weight, and the surface never moves into them:

```python
rr = cbm.refine_segmentation(image, start, options=options, exclude=other_bones)
```

{func}`~cortical_bone_mapping_rs.refine_bones` does this for you, bone by bone.

## Correcting by hand

Where the automatic result misses bone (a cortex too faint to grow into, for
example), correct the mask roughly in a segmentation editor such as
ITK-SNAP, MITK or 3D Slicer and refine again from it:

1. Save `rr.periosteal_mask` (or one label per bone) in a format your
   editor reads, on the image's grid.
2. Paint roughly *outside* the missed bone; the start only has to contain
   it. Refinement pulls the surface in onto the edge.
3. Read the corrected mask back as an array and use it as the start:
   `cbm.refine_segmentation(image, corrected, options=options)`, or
   `cbm.refine_bones(..., bones=[edited])` for one bone of several. Hold the
   scan's $\rho_c$ and PSF at their earlier values (pass them in `options`) so
   that the edit does not change them.

The library takes and returns arrays; reading and writing files is up to
you. The [examples](../examples.md#correcting-a-segmentation) show the whole
loop on the clinical knee: a 1.9 cm³ correction refined in under two
minutes, with the rest of the surface unchanged.
