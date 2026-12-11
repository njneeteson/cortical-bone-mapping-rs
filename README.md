# cortical-bone-mapping-rs

Cortical bone mapping (CBM) in Rust, with Python bindings: model-based
measurement of cortical thickness, and automatic segmentation of the
periosteal and endosteal surfaces, from CT and HR-pQCT images.

**Documentation: [njneeteson.github.io/cortical-bone-mapping-rs](https://njneeteson.github.io/cortical-bone-mapping-rs/)**

![Volumetric refinement of both knees of a clinical CT](examples/images/knee_refinement.gif)

*Refinement of all eight bones of a clinical CT of both knees, from a rough
automatic segmentation (yellow dashed) to the fitted periosteal surfaces,
one frame per move.*

At every vertex of the bone's outer surface, CBM samples a density profile
along the inward normal and fits a blurred three-level step model (soft
tissue, cortex, trabecular bone). This package implements

* the original method of Treece et al. (2010), one fit per profile;
* the global **multigrid** and spatially **regularised** fits of our 2025
  paper (Neeteson & Boyd), with a much faster solver;
* a **volumetric model** that fits every voxel of a band around the surface
  with one PSF for the scan, a **spectral profile model** that fits the
  trabecular texture and the scanner's correlated noise as the profile's
  covariance (for the multigrid and regularised fits), a **curvature penalty** on the fitted
  surfaces, and **segmentation refinement**, which moves a rough
  segmentation onto the fitted periosteum (extensions).

## Install

```bash
pip install ./python          # builds the Rust extension (needs a Rust toolchain)
```

## Usage

```python
import cortical_bone_mapping_rs as cbm

# from the image alone: a convex-hull start, refined
start = cbm.hull_segmentation(image)
options = cbm.Options.preset("radius_tibia")                # HR-pQCT radius or tibia
refine = cbm.RefineOptions.preset("radius_tibia")
rr = cbm.refine_segmentation(image, start, options=options, refine=refine, method="volumetric")
rr.periosteal_mask, rr.endosteal_mask, rr.cortical_mask
rr.result.thickness                       # mm, per surface node

# or thickness on a given segmentation
res = cbm.cortical_bone_mapping(image, mask, spacing=(0.0607,) * 3, method="regularized")
res.save_vtk("thickness.vtk")
```

The [user guide](https://njneeteson.github.io/cortical-bone-mapping-rs/) covers
choosing a method, parameters for HR-pQCT and clinical CT, scans with several
bones, and the Rust API.

## Results at a glance

From the [examples](docs/examples.md) and [benchmarks](docs/benchmarks.md):

* On phantoms of the distal radius and tibia at HR-pQCT resolution, every
  method refines an automatic start. The spectral profile model (14–31 µm)
  and the volumetric model (25–29 µm) have the lowest thickness errors,
  about 6 times less than the local fit.
* On a clinical CT of both knees, the regularised, spectral and volumetric
  fits refine all eight bones to convergence; the local fit converges on
  none.
* On an HR-pQCT proximal tibia (the whole periarticular surface),
  refinement does not yet converge: in 60 moves the surface keeps creeping
  under the articular surface, the step model takes the dense trabecular
  bone under the plate as cortex (2.3 mm), and the spectral model thins the
  plate to a line. This is a known limitation, still open
  ([details](docs/examples.md#hr-pqct-proximal-tibia)).
* On HR-pQCT scans of the ultradistal radius and tibia, refinement of a
  thresholded start converges in 19–36 moves (2–7 min) with either profile
  model. The periosteal surface lies within 0.03–0.07 mm on average of the
  standard analysis' masks (bone Dice 0.996–0.998, cortex 0.93–0.96), and
  the refined cortex is 0.06–0.27 mm thinner.
* Against the original Python implementation (Bonelab) on the same
  profiles: 212–462 times faster for the local fit, 8–30 times for
  multigrid, 4–9 times for the regularised fit, with lower error for every
  global method. At 134 000 nodes the 1D methods take 2–12 s (33 s
  for the spectral model with a texture per node) and 0.1–0.8 GB.

## References

> N. J. Neeteson, S. K. Boyd, *Advancing Cortical Bone Mapping with global
> optimization*, Computers in Biology and Medicine, 2025,
> [doi:10.1016/j.compbiomed.2025.110636](https://doi.org/10.1016/j.compbiomed.2025.110636)

> G. M. Treece, A. H. Gee, P. M. Mayhew, K. E. S. Poole, *High resolution
> cortical bone thickness measurement from clinical CT data*, Medical Image
> Analysis 14(3):276–290, 2010.

> G. M. Treece, A. H. Gee, *Cortical Bone Mapping: Measurement and
> Statistical Analysis of Localised Skeletal Changes*, Curr. Osteoporos.
> Rep. 16:617–625, 2018,
> [doi:10.1007/s11914-018-0475-3](https://doi.org/10.1007/s11914-018-0475-3)

## Development

```bash
cargo test --workspace && cargo clippy --all-targets -- -D warnings
cd python && maturin develop --release && pytest tests
nox -s docs                                    # the documentation site, docs/_build/html
```

The example and benchmark scripts are in `examples/`; how to run each is in
[the examples' Reproducing section](docs/examples.md#reproducing).

## License

MIT. If you use this software, please cite the papers above and this
implementation (see [CITATION.cff](CITATION.cff)).
