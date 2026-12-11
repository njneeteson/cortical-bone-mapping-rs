# Automatic segmentation

CBM needs a segmentation of the bone's outer surface, but it does not need
an exact one. Refinement starts from a rough segmentation that contains the
bone, fits, moves the surface onto the fitted periosteum, and repeats until
the surface stops moving. The endosteum comes from the fitted thickness.

```python
start = cbm.hull_segmentation(image)                     # threshold 320 + per-slice convex hull
options = cbm.Options.preset("radius_tibia")
refine = cbm.RefineOptions.preset("radius_tibia")
rr = cbm.refine_segmentation(image, start, options=options, refine=refine, method="volumetric")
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
  spectral and volumetric models are the most accurate (thickness RMSE
  14–31 and 25–29 µm);
- on the clinical knee CT the regularised, spectral and volumetric fits
  converge on every bone; use one of them.

The regularised fit is the cheapest of the three:

```python
rr = cbm.refine_segmentation(image, start, options=options, refine=refine, method="regularized")
```

On HR-pQCT scans of the distal radius and tibia, refinement with the
regularised fit converges in 22–27 moves and agrees with the standard
analysis' masks to within 0.03–0.07 mm on average at the periosteal
surface ([examples](../examples.md#hr-pqct-radius-and-tibia)). Accuracy
against expert-corrected masks is still to be measured.

## Refinement options

Refinement options go in a {class}`~cortical_bone_mapping_rs.RefineOptions`
or as keywords. {meth}`RefineOptions.preset <cortical_bone_mapping_rs.RefineOptions.preset>`
gives the settings for a site and scanner
([presets](scanners.md#presets)), and keywords override them:

```python
refine = cbm.RefineOptions.preset("knee", refine_iterations=100)
rr = cbm.refine_segmentation(image, start, options=options, refine=refine)
```

| option | default | |
|---|---|---|
| `refine_iterations` | 60 | maximum number of moves (real scans converge in about 10–35) |
| `relaxation` | 0.5 | fraction of the fitted displacement applied per move |
| `extrapolate` | on | jump steadily decaying moves to where they lead |
| `level_set` | on | carry the surface as a level set and remesh every move, so it cannot fold |
| `freeze` | on (off in the HR-pQCT presets) | stop refitting regions that have converged |
| `cut_faces` | the first and last slices | the image faces that may cut the bone ([Cut ends](#cut-ends)) |
| `keep_history` | off | keep every intermediate surface (`rr.surfaces`) |
| `verbose` | on | one line per move on stderr |

Level-set remeshing is on by default: it made refinement converge on the
clinical knee CT. Freezing is on by default and off in the HR-pQCT presets
(below).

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
size:

- A vertex whose last eight moves all point the same way, and add up to
  more than a quarter of a voxel, is still moving: a slow drift is not
  convergence.
- A vertex whose moves change sign is settling about its position (the
  fits' scatter).
- A vertex whose moves keep their sign but shrink steadily has converged
  once the rest of its way, extrapolated, is under a quarter of a voxel.

Refinement has converged when a full fit leaves no region (5 voxels across,
`region_radius`) mostly still moving; vertices in frozen regions count as
settled. Where the moves of a whole region shrink steadily, refinement jumps
to where they lead (Aitken extrapolation) instead of taking dozens of ever
smaller moves; turn this off with `extrapolate=False`. It stops as stalled
when, for `stall_iterations` fits (at least eight), nothing improves. If it
hits `refine_iterations` first, the masks are still the last surface; check
`rr.message`.

### Two settings for convergence on HR-pQCT

The HR-pQCT presets change two settings, without which refinement on the
standard sites stalled:

- `reg_absolute=0.3` (regularised method): the paper's smoothing (0)
  penalises how the fit's offset from the current surface varies, so a
  narrow notch the data pull the surface into is free in the next move, and
  the surface keeps creeping into it. Absolute smoothing also penalises the
  current surface's own dents and bumps narrower than `reg_sigma`, which
  gives refinement something to settle on
  ([Method: absolute smoothing](../method.md#absolute-smoothing)).
- `freeze=False`: on the HR-pQCT tibia, frozen regions sat up to a voxel
  from where the verifying full fit put them, which set a thousand vertices
  moving again after every full fit. Without freezing every move refits
  every node, which there cost no more time.

They are not the plain defaults because on the clinical knee CT they kept
most bones from converging within 60 moves, where the paper's smoothing
with freezing converged on every bone.

### Cut ends

Where the image cuts the bone, the cut end follows the bone's surface next
to it. Which faces of the image may cut bone depends on the scanning
protocol, and is set with `cut_faces`, per array axis (first face, last
face). The default is the first and last slices:

```python
refine = cbm.RefineOptions(cut_faces=((True, True), (False, False), (False, False)))
```

A listed face counts as cut only where the bone crosses it, meeting it over
about as large a section as just inside it; one the bone only grazes is
padded. Every other face is padded internally, so the surface can lie
against the image's edge without opening there. That includes a side where
the field of view clips the bone: at the standard sites the tibia often
runs into the side of the image, and opening it there let the surface creep
up to 4 mm into the bone.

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
loop on the clinical knee: a 1.9 cm³ correction refined in under three
minutes, with the rest of the surface unchanged.
