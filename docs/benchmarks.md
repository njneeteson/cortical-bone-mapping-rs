# Benchmarks

Run time and memory of every method, and the same problems solved by the
original Python implementation (Bonelab) and by SciPy.

| | |
|---|---|
| machine | AMD Ryzen 7 9700X, 8 cores / 16 threads, 62 GB, Windows 11 |
| build | release, all threads |
| phantom | cylinder at HR-pQCT resolution: 60.7 µm voxels, outer radius 8 mm, cortex 1.2 ± 0.5 mm, PSF 0.1 mm, noise σ = 60 |
| sizes | 8, 32 and 128 slices: 7 392, 32 736 and 134 112 surface nodes |
| profiles | 1 mm outside to 3 mm inside, 67 samples, normals in the slice plane |
| Bonelab | commit `e0cf8e4` of [Bonelab](https://github.com/Bonelab/Bonelab) |

## Scaling

Time of the whole pipeline (surface, sampling, initial and final fits) and
peak heap memory above the input image and mask, counted by the allocator.

![Run time and memory against size](../examples/images/benchmark_scaling.png)

*Run time (left) and peak memory (right) against the number of surface
nodes, both on log scales, for every method. "64" and "500" are the
regularised fit's neighbours (`reg_neighbours`); the spectral profile model
runs with the regularised fit and 500 neighbours.*

Run time:

| method | 7 392 nodes | 32 736 nodes | 134 112 nodes |
|---|---:|---:|---:|
| local | 0.28 s | 0.51 s | 1.62 s |
| multigrid | 0.94 s | 1.38 s | 4.69 s |
| regularised, 64 neighbours | 0.48 s | 0.86 s | 3.04 s |
| regularised, 500 neighbours | 0.77 s | 1.59 s | 5.50 s |
| regularised + curvature, 64 neighbours | 1.18 s | 2.24 s | 12.39 s |
| volumetric | 14.14 s | 8.70 s | 39.65 s |
| spectral, 500 neighbours | 1.38 s | 3.01 s | 12.20 s |
| spectral, texture per node, 500 neighbours | 1.44 s | 4.07 s | 33.22 s |

Peak memory:

| method | 7 392 nodes | 32 736 nodes | 134 112 nodes |
|---|---:|---:|---:|
| local | 19 MB | 34 MB | 103 MB |
| multigrid | 19 MB | 43 MB | 140 MB |
| regularised, 64 neighbours | 21 MB | 81 MB | 321 MB |
| regularised, 500 neighbours | 47 MB | 195 MB | 789 MB |
| regularised + curvature, 64 neighbours | 27 MB | 108 MB | 432 MB |
| volumetric | 90 MB | 385 MB | 1913 MB |
| spectral, 500 neighbours | 47 MB | 196 MB | 794 MB |
| spectral, texture per node, 500 neighbours | 47 MB | 197 MB | 798 MB |

Thickness RMSE against the phantom's truth:

| method | 7 392 nodes | 32 736 nodes | 134 112 nodes |
|---|---:|---:|---:|
| local | 19.8 µm | 19.3 µm | 19.1 µm |
| multigrid | 8.9 µm | 11.8 µm | 12.6 µm |
| regularised, 64 neighbours | 15.3 µm | 15.5 µm | 15.4 µm |
| regularised, 500 neighbours | 14.1 µm | 14.4 µm | 14.3 µm |
| regularised + curvature, 64 neighbours | 7.8 µm | 7.9 µm | 7.7 µm |
| volumetric | 30.6 µm | 8.1 µm | 6.7 µm |
| spectral, 500 neighbours | 8.1 µm | 9.5 µm | 9.4 µm |
| spectral, texture per node, 500 neighbours | 8.1 µm | 9.4 µm | 9.3 µm |

- The 1D methods scale close to linearly: 2–12 s and 0.1–0.8 GB at 134 000
  nodes. The spectral fit with a texture per node scales worse (4 s at
  33 000 nodes, 33 s at 134 000): the per-node estimate pools a window of
  lags over every node's neighbours.
- Memory of the regularised fit is mostly the smoothing operator, 8 bytes
  per neighbour: 64 neighbours need 40% of the memory of 500 for nearly the
  same error.
- On the 32- and 128-slice slabs the volumetric model takes 5–7 times the
  time and 2–2.5 times the memory of the regularised fit with 500
  neighbours, and is the most accurate on the longest (6.7 µm).
- The [spectral profile model](spectral.md) takes about twice the time of
  the regularised step fit with the same neighbours (12 s against 5.5 s at
  134 000 nodes), at the same memory: the smoothing operator dominates
  both. This phantom has no trabeculae, so it finds no texture; its lower
  error (9.4 against 14.3 µm) comes from modelling the noise, which the
  profiles' interpolation correlates between neighbouring samples. With the
  texture estimated per node it takes 33 s, for the same result here, 21 s
  of it in the estimate: each node pools its neighbours' autocovariances
  over a window of up to 33 lags.
- On the 8-slice slab (0.5 mm long) the volumetric model is slow and
  inaccurate: most of its band voxels are closest to the cut ends, where the
  model does not hold. Real scans are far longer (168 slices for a standard
  HR-pQCT stack).

## Against Bonelab and SciPy

All three fit the same profiles, sampled once by this package. Times are
for the fit only.

- **Bonelab**: its `LocalTreeceMinimization`,
  `GlobalControlPointTreeceMinimization` and
  `GlobalRegularizationTreeceMinimization` classes with the parameters of
  Table 1 of our 2025 paper. Its local fit is timed on 400 nodes and scaled
  to all of them.
- **SciPy**: the same objective written with NumPy and solved with
  `scipy.optimize.least_squares` (local; timed on 1000 nodes and scaled) and
  L-BFGS-B with an analytic gradient run to convergence (regularised).

![Fit time against Bonelab and SciPy](../examples/images/benchmark_reference.png)

*Fit time of the same 32 736 profiles by Bonelab, SciPy and this package
(log scale). SciPy has no multigrid implementation here.*

| method | nodes | Bonelab | this package | speed-up | Bonelab RMSE | this package RMSE |
|---|---:|---:|---:|---:|---:|---:|
| local | 7 392 | 48.6 s | 0.23 s | 212× | 20.1 µm | 19.8 µm |
| multigrid | 7 392 | 12.6 s | 1.50 s | 8× | 14.1 µm | 8.9 µm |
| regularised, 64 | 7 392 | 4.5 s | 0.62 s | 7× | 18.6 µm | 15.3 µm |
| regularised, 500 | 7 392 | 4.6 s | 1.27 s | 4× | 17.7 µm | 14.1 µm |
| local | 32 736 | 197.1 s | 0.43 s | 462× | 18.5 µm | 19.3 µm |
| multigrid | 32 736 | 63.3 s | 2.14 s | 30× | 16.1 µm | 11.8 µm |
| regularised, 64 | 32 736 | 10.7 s | 1.24 s | 9× | 18.7 µm | 15.5 µm |

| method | nodes | SciPy | this package | speed-up | final cost, SciPy / this package |
|---|---:|---:|---:|---:|---|
| local | 7 392 | 6.6 s | 0.28 s | 23× |  |
| regularised, 64 | 7 392 | 10.2 s | 0.47 s | 22× | 2915.66997 / 2915.66996 |
| local | 32 736 | 29.3 s | 0.52 s | 56× |  |
| regularised, 64 | 32 736 | 75.0 s | 0.91 s | 82× | 2838.21456 / 2838.21452 |

- Against Bonelab: 212–462 times faster for the local fit, 8–30 times for
  multigrid and 4–9 times for the regularised fit, with lower thickness
  error for every global method.
- Bonelab's regularised fit is fast because its L-BFGS-B stops early
  (18.7 µm); run to convergence in SciPy, the same problem takes 75 s and
  reaches the same cost as this package to seven digits, 22–82 times more
  slowly.
- The SciPy problem weights the penalties by the cortex's squared contrast
  against soft tissue, $(\rho_c - \rho_s)^2$, as this package does. Our
  2025 paper and Bonelab use $\rho_c^2$, which depends on where the image's
  units put zero.

## On real data

Refinement of all eight bones of the [clinical CT of both
knees](examples.md#clinical-knee-ct) (0.65 mm voxels, 13 000–107 000 nodes
per bone), from the automatic start:

| | local | multigrid | regularised | spectral | volumetric |
|---|---:|---:|---:|---:|---:|
| run time, all bones | 2.0 min | 10.2 min | 10.8 min | 20.0 min | 13.5 min |
| bones converged | 0 of 8 | 4 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |

## Reproducing

```bash
pip install ./python[docs]
git clone https://github.com/Bonelab/Bonelab /path/to/Bonelab && pip install tqdm
cd examples
python benchmarks.py /path/to/Bonelab     # examples/results/benchmarks.json, examples/images/benchmark_*
```

Run on an otherwise idle machine; times vary with the processor.
