# Scanners and parameters

## Presets

The settings that work differ between sites and scanners, so the library
keeps them as presets, one per site and scanner, for the fit
({meth}`Options.preset <cortical_bone_mapping_rs.Options.preset>`) and for
refinement
({meth}`RefineOptions.preset <cortical_bone_mapping_rs.RefineOptions.preset>`):

```python
options = cbm.Options.preset("radius_tibia")              # HR-pQCT, 60.7 µm voxels by default
refine = cbm.RefineOptions.preset("radius_tibia")
masks = cbm.refine_segmentation(image, start, options=options, refine=refine)

options = cbm.Options.preset("knee", voxel=0.0607)        # HR-pQCT of the knee
options = cbm.Options.preset("ct_knee", spacing=spacing)  # clinical CT of the knee
```

Any field can be overridden, e.g. `Options.preset("radius_tibia",
method="volumetric")`. When something is found to work better at one site,
it goes into that site's preset; the plain defaults are the settings that
work on clinical CT and on the phantoms.

| | `"radius_tibia"` | `"knee"` | `"ct_knee"` |
|---|---|---|---|
| scanner | HR-pQCT | HR-pQCT | clinical CT |
| Taubin smoothing | 100 iterations, pass-band 0.1 | 100, pass-band 0.01 | 50, pass-band 0.1 |
| surface nodes | every 4th voxel | every 4th voxel | every voxel |
| sampling | 5 mm out, 5 mm in, every voxel | same | 4 mm out, 8 mm in, every 0.25 mm |
| profile smoothing | $\sigma$ = 3 samples | same | none |
| normals | in the plane of the slices | free | free |
| $\rho_c$ | 1000 mg HA/cm³, fixed | estimated | estimated |
| densities $\rho_s$, $\rho_b$ | global | global | per node |
| regularisation | $\sigma_{reg}$ = 25 voxels, every node within $3\sigma_{reg}$ | same | $\sigma_{reg}$ = 3 mm, 500 neighbours |
| absolute smoothing | `reg_absolute=0.3` | 0.3 | 0 |
| freezing (refinement) | off | off | on |
| solver iterations | 300 | 100 | 100 |

Why these values:

- **HR-pQCT sampling.** Profiles 5 mm inside reach the cortex and enough
  trabecular bone. The paper's 15 mm reaches through the radius, and the
  far side's cortex then pulls the fit.
- **Every node within $3\sigma_{reg}$** (`reg_neighbours=None`). A fixed
  neighbour count covers a smaller area as the node spacing gets finer, so
  then the count, not $\sigma_{reg}$, sets how far the smoothing reaches.
- **Absolute smoothing 0.3 and no freezing on HR-pQCT.** Without them,
  refinement on the standard sites crept into narrow notches of the surface
  and stalled
  ([refinement](refinement.md#two-settings-for-convergence-on-hr-pqct)). On
  the clinical knee CT the same two settings kept most bones from
  converging within 60 moves, so `"ct_knee"` and the plain defaults keep the
  paper's penalty and freezing.
- **$\rho_c$.** The standard-site scanner is density-calibrated, and its
  estimate (1090–1144 mg HA/cm³) was further from the provided cortex than
  1000. The knee scans' $\rho_c$ is estimated.
- **Free normals at the knee.** The whole periarticular surface is mapped,
  not only the subchondral plate that Table 1's axial normals were chosen
  for.
- **Clinical CT.** The voxels are about ten times larger, the densities are
  in Hounsfield units, and there is no density calibration. The soft-tissue
  and trabecular densities are fitted per node, because over a large field
  of view the trabecular density varies (dense epiphyses, fatty marrow in
  the shaft). The bounds on $\rho_s$ and $\rho_b$ are wide enough for
  Hounsfield units, and the lower bound on $m$ matches `outside`. The
  cortex is often thinner than the blur, so treat thicknesses below about
  one voxel with care.

Lengths are in the units of `spacing` (mm throughout this documentation),
and densities in the image's units. The model's initial values and bounds
(`init`, `lower`, `upper`, in the order $m$, $t$, $\sigma$, $\rho_s$,
$\rho_b$) are in the same units, so for another scanner they need to suit
it.

## The paper's parameters

{meth}`Options.table1 <cortical_bone_mapping_rs.Options.table1>` gives the
parameter sets of Table 1 of our 2025 paper as published, for reproducing
it:

| | `"radius_tibia"` | `"knee"` |
|---|---|---|
| Taubin smoothing | 100 iterations, pass-band 0.1 | 100 iterations, pass-band 0.01 |
| sampling | 5 mm outside, 15 mm inside, every voxel | same |
| profile smoothing | $\sigma$ = 3 samples | same |
| normals | in the plane of the slices | along the scanner axis |
| method | regularised, $\lambda = 1$, $\sigma_{reg} = 1.942$ mm, 500 neighbours | 1000 neighbours |
| multigrid spacings | 128 to 16 voxels | 256 to 16 voxels |

The cortical density is 1000 mg HA/cm³, as in Table 1; `rho_c="estimate"`
measures it from the image instead (see
[choosing a method](methods.md#cortical-density)).

## Anisotropic voxels

`spacing` takes one value per array axis, e.g. `(0.625, 0.65, 0.65)` for
0.625 mm slices of 0.65 mm pixels. Profiles are sampled every `resolution`
(default: the smallest spacing). For PSF-based blur, `psf_model="axial"`
(default) has one blur in the plane of the slices and one along `psf_axis`.

## Physical position

`origin` places voxel `(0, 0, 0)`; set it when the image is a crop of a
larger one so that results are in the full image's coordinates.

## Image types

Images may be `float32`, `float64`, `int8/16/32` or `uint8/16/32` and are
read in place without copying. Masks are any integer or boolean array;
non-zero is inside.
