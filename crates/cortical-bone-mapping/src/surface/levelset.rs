//! Level-set embedding of a closed surface, for refinement with remeshing
//! (extension).
//!
//! The surface is the zero level of a signed distance `φ` (negative inside)
//! on a box of the image grid, clamped to `±band` (a narrow band: only values
//! near the surface matter; Osher & Sethian 1988). Moving the surface by a
//! displacement `s` along its inward normal is
//!
//! ```text
//! φ ← φ + s_ext
//! ```
//!
//! where `s_ext` extends the per-vertex displacements to the grid. For a
//! signed distance (`|∇φ| = 1`) and `s_ext` constant along the normals, this
//! moves the zero level by exactly `s`: a point `y` at distance `s` inside the
//! surface has `φ(y) = −s`, and after the update `φ(y) = 0`. The surface is then
//! extracted again from `φ` ([`super::nets`]), which keeps the node spacing at
//! the grid spacing however much the surface stretches, and cannot fold or
//! self-intersect, unlike moving mesh vertices.
//!
//! **Extension** (ours). The standard construction solves `∇s_ext · ∇φ = 0`
//! from the surface outwards (Adalsteinsson & Sethian 1999). Here each grid
//! point instead takes the Gaussian-weighted mean of the displacements of its
//! `k` nearest vertices (width about the mean edge length, weights relative to
//! the nearest vertex so they never underflow). Within the band this is
//! nearly constant along the normals, as required, and it also smooths the
//! displacements over about one edge length, which the noisy per-node fits
//! need anyway.
//!
//! **Re-distancing**. After a move `φ` is no longer a distance where the
//! displacement varied; it is reset to the exact distance to the new mesh
//! (the closest point over the faces around the 4 nearest vertices;
//! Ericson 2005) on the voxels that changed, keeping its sign. Exact distances
//! avoid the slow drift of PDE-based re-initialisation, at the cost of a
//! nearest-vertex search per voxel, which only the changed band pays.
//!
//! **Cut ends** (ours). Where the image cuts the bone, the mesh is closed by
//! a cap on the image's face, which is not a surface of the bone: the bone
//! goes on beyond the image. `φ` is the distance to the bone's own surface
//! (the cap vertices and their faces left out), and on the grid layers on
//! the image's faces it is copied from the layer next to them (`∂φ/∂n = 0`,
//! an open boundary: the bone runs straight on across the cut). A cut end
//! then moves with the bone's surface next to it, and the cap, which is
//! extracted again on the image's face after every move, is never moved.
//!
//! **The band follows the moves** ([`LevelSet::set_band`]). A move by `s`
//! can only change the sign of `φ`, and so the surface, where `|φ| ≤ max|s|`
//! (the extension is a weighted mean of the displacements, never larger), and
//! the extracted surface depends only on `φ` next to its zero level. So each
//! move needs `φ` exact only within `max|s|` plus a margin of grid steps:
//! the band is set to that before the move, widened (exact distances computed
//! on the newly covered voxels only, found by a distance transform of the
//! sign, which bounds the distance to the surface from below to within a
//! voxel diagonal) or narrowed (values beyond it clamped). Beyond the band
//! only the sign is kept, from rasterising the mesh at the start. The work
//! of a move is then proportional to how far it moves the surface, not to
//! the largest move allowed.
//!
//! # References
//!
//! * S. Osher, J. A. Sethian, *Fronts propagating with curvature-dependent
//!   speed: algorithms based on Hamilton–Jacobi formulations*, Journal of
//!   Computational Physics 79(1):12–49, 1988.
//! * D. Adalsteinsson, J. A. Sethian, *The fast construction of extension
//!   velocities in level set methods*, Journal of Computational Physics
//!   148(1):2–22, 1999.
//! * C. Ericson, *Real-Time Collision Detection*, Morgan Kaufmann, 2005,
//!   §5.1.5.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array3, ArrayView3, Zip};
use rayon::prelude::*;

use crate::kdtree::KdTree;
use crate::surface::closest::MeshPoints;
use crate::surface::mesh::Mesh;
use crate::surface::nets::{extract_level_set_coarse, Extracted};
use crate::surface::voxelize::index_box;
use crate::util::V3;
use crate::volume::Geometry;

pub struct LevelSet {
    /// Signed distance (physical units, negative inside), clamped to ±band.
    pub phi: Array3<f32>,
    /// Image index of `phi[[0, 0, 0]]`.
    pub lo: [usize; 3],
    /// Shape of the image.
    pub dims: [usize; 3],
    pub band: f64,
    /// How far the surface may have moved since the voxels beyond the band
    /// (clamped to `±band`) were last refreshed: their true distance may be
    /// as small as `band − moved`.
    pub moved: f64,
    pub geom: Geometry,
    /// The surface is extracted on every `step`-th voxel
    /// ([`SurfaceOptions::grid_step`](crate::options::SurfaceOptions::grid_step)).
    pub step: usize,
}

impl LevelSet {
    /// The signed distance to a closed mesh on the image voxels within `margin`
    /// (physical units) of its bounding box: the sign from rasterising the mesh
    /// (even–odd rule), the magnitude from the exact distance to the mesh
    /// without its `cap` vertices (module documentation; may be empty),
    /// clamped to `band`.
    pub fn from_mesh(
        mesh: &Mesh,
        cap: &[bool],
        dims: [usize; 3],
        geom: &Geometry,
        margin: f64,
        band: f64,
        step: usize,
    ) -> LevelSet {
        let (lo, hi) = index_box(mesh, dims, geom, margin);
        let shape = (hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1);
        log::debug!(
            "level set: grid {shape:?} at {lo:?} of an image {dims:?} ({} voxels), band {band:.3}",
            shape.0 * shape.1 * shape.2
        );
        let sub_geom = Geometry {
            spacing: geom.spacing,
            origin: geom.to_physical(lo.map(|v| v as f64)),
        };
        let inside = mesh.voxelize(shape, &sub_geom);
        // the sign everywhere, then exact distances within the band
        let mut ls = LevelSet {
            phi: inside.mapv(|b| if b { -0.0f32 } else { 0.0 }),
            lo,
            dims,
            band: 0.0,
            moved: 0.0,
            geom: *geom,
            step,
        };
        drop(inside);
        ls.set_band(mesh, cap, band);
        ls
    }

    /// Set the band to `width` before a move, with `φ` exact (to `mesh`,
    /// the current zero level) within it: the voxels beyond the old band
    /// (clamped) that may now lie within `width` of the surface (the surface
    /// has moved by up to `moved` since they were refreshed) get their exact
    /// distances; the rest beyond `width` are clamped to `±width` (module
    /// documentation). `cap` as in [`Self::from_mesh`].
    pub fn set_band(&mut self, mesh: &Mesh, cap: &[bool], width: f64) {
        let old = self.band;
        let (w, oldf) = (width as f32, old as f32);
        if width <= old - self.moved {
            // every voxel within the new band is still exact
            if width < old {
                self.phi.par_mapv_inplace(|p| p.clamp(-w, w));
            }
            self.band = width;
            return;
        }
        // the clamped voxels within reach of the new band: the boundary of
        // the sign is within a voxel diagonal of the surface
        let h = self.geom.spacing.iter().cloned().fold(0.0, f64::max);
        let inside = self.phi.mapv(|p| p.is_sign_negative());
        let near = super::voxelize::boundary_distance2(&inside, self.geom.spacing, false);
        drop(inside);
        let reach2 = ((width + 2.0 * h) * (width + 2.0 * h)) as f32;
        let only = Zip::from(&near)
            .and(&self.phi)
            .par_map_collect(|&d2, &p| d2 <= reach2 && p.abs() >= oldf);
        drop(near);
        // the others: the clamped ones at the new clamp, the exact ones
        // clamped to it
        Zip::from(&mut self.phi).and(&only).par_for_each(|p, &o| {
            if !o {
                *p = if p.abs() >= oldf {
                    if p.is_sign_negative() {
                        -w
                    } else {
                        w
                    }
                } else {
                    p.clamp(-w, w)
                };
            }
        });
        self.band = width;
        self.moved = 0.0;
        let n = only.iter().filter(|&&o| o).count();
        log::debug!("level set: band {old:.3} -> {width:.3}, exact distances on {n} voxels");
        self.redistance(mesh, cap, Some(&only));
    }

    /// Physical position of grid voxel `(i, j, k)`.
    #[inline]
    fn position(&self, i: usize, j: usize, k: usize) -> V3 {
        self.geom.to_physical([
            (self.lo[0] + i) as f64,
            (self.lo[1] + j) as f64,
            (self.lo[2] + k) as f64,
        ])
    }

    /// `φ` at the physical point `p` (trilinear; clamped to `±band` beyond
    /// the band, and to the grid's edge beyond the grid): how far `p` lies
    /// outside the surface.
    pub fn at(&self, p: V3) -> f64 {
        let idx = self.geom.to_index(p);
        let local = [
            idx[0] - self.lo[0] as f64,
            idx[1] - self.lo[1] as f64,
            idx[2] - self.lo[2] as f64,
        ];
        crate::volume::trilinear(&self.phi.view(), local)
    }

    /// The zero level as a mesh.
    pub fn extract(&self) -> Extracted {
        extract_level_set_coarse(&self.phi.view(), self.lo, self.dims, &self.geom, self.step)
    }

    /// Move the surface: `s[v]` is the displacement of mesh vertex `v` along the
    /// inward normal (physical units; negative = outwards). It is extended to the
    /// grid by Gaussian-weighted averaging over the `neighbours` nearest vertices
    /// (width `width`; module documentation) and added to `φ` within the band,
    /// `φ ← clamp(φ + s_ext, ±band)`. Returns the voxels that changed, and how
    /// many of them changed side (inside to outside or back).
    pub fn advance(&mut self, points: &[V3], s: &[f64], width: f64, neighbours: usize) -> (Array3<bool>, usize) {
        let tree = KdTree::new(points);
        // the extension is a weighted mean of the displacements: none moves
        // the surface further than the largest
        self.moved += s.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let band = self.band as f32;
        let inv = 1.0 / (2.0 * width * width);
        let lo = self.lo;
        let geom = self.geom;
        let mut changed = Array3::from_elem(self.phi.dim(), false);
        let flipped = AtomicUsize::new(0);
        let before = self.edge_signs();
        let edges = self.edges();
        let edge = move |i: usize, j: usize, k: usize| edges.iter().any(|&(a, l, _)| [i, j, k][a] == l);
        Zip::indexed(&mut self.phi)
            .and(&mut changed)
            .par_for_each(|(i, j, k), phi, ch| {
                if phi.abs() >= band {
                    return;
                }
                let q = geom.to_physical([(lo[0] + i) as f64, (lo[1] + j) as f64, (lo[2] + k) as f64]);
                let nn = tree.knn(q, neighbours, None);
                let d0 = nn.first().map(|n| n.1).unwrap_or(0.0);
                let (mut ws, mut acc) = (0.0, 0.0);
                for &(v, d2) in &nn {
                    // relative to the nearest, so far voxels still get weights
                    let w = (-(d2 - d0) * inv).exp();
                    ws += w;
                    acc += w * s[v as usize];
                }
                if ws > 0.0 {
                    let e = acc / ws;
                    if e.abs() > 1e-9 {
                        let inside = phi.is_sign_negative();
                        *phi = (*phi as f64 + e).clamp(-(band as f64), band as f64) as f32;
                        *ch = true;
                        if phi.is_sign_negative() != inside && !edge(i, j, k) {
                            flipped.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        // the layers on the image's faces follow their neighbours: count
        // their flips against their signs before the move
        let flipped = flipped.into_inner() + self.open_edges(&mut changed, Some(&before));
        (changed, flipped)
    }

    /// The grid layers on the image's faces: per axis, the low and the high
    /// layer, if they lie on the image's face (and the grid has a layer next
    /// to them).
    fn edges(&self) -> Vec<(usize, usize, usize)> {
        let sh = self.phi.shape();
        let mut out = Vec::new();
        for a in 0..3 {
            if sh[a] < 2 {
                continue;
            }
            if self.lo[a] == 0 {
                out.push((a, 0, 1));
            }
            if self.lo[a] + sh[a] == self.dims[a] {
                out.push((a, sh[a] - 1, sh[a] - 2));
            }
        }
        out
    }

    /// The signs of `φ` on the [`Self::edges`], in their order.
    fn edge_signs(&self) -> Vec<Vec<bool>> {
        self.edges()
            .iter()
            .map(|&(a, l, _)| {
                self.phi
                    .index_axis(ndarray::Axis(a), l)
                    .iter()
                    .map(|p| p.is_sign_negative())
                    .collect()
            })
            .collect()
    }

    /// Copy `φ` onto the [`Self::edges`] from the layers next to them (an open
    /// boundary, module documentation), marking the voxels that change in
    /// `changed`. Returns how many changed sign against `before` (their
    /// signs from [`Self::edge_signs`]; 0 without).
    fn open_edges(&mut self, changed: &mut Array3<bool>, before: Option<&[Vec<bool>]>) -> usize {
        let mut flipped = 0;
        for (n, &(a, l, from)) in self.edges().iter().enumerate() {
            let src = self.phi.index_axis(ndarray::Axis(a), from).to_owned();
            let mut dst = self.phi.index_axis_mut(ndarray::Axis(a), l);
            let mut ch = changed.index_axis_mut(ndarray::Axis(a), l);
            Zip::from(&mut dst).and(&mut ch).and(&src).for_each(|d, c, &s| {
                if *d != s {
                    *d = s;
                    *c = true;
                }
            });
            if let Some(b) = before {
                flipped += dst
                    .iter()
                    .zip(&b[n])
                    .filter(|(p, &w)| p.is_sign_negative() != w)
                    .count();
            }
        }
        flipped
    }

    /// Keep the voxels marked in `forbidden` (image-shaped) outside the surface,
    /// `φ ← max(φ, h/2)` there (`h` the smallest spacing): half a voxel keeps the
    /// extracted surface between the forbidden voxel and its neighbours. Changed
    /// voxels are marked in `changed`. Returns how many were inside.
    pub fn forbid(&mut self, forbidden: &ArrayView3<bool>, changed: &mut Array3<bool>) -> usize {
        let h = 0.5 * self.geom.min_spacing() as f32;
        let lo = self.lo;
        let inside = AtomicUsize::new(0);
        Zip::indexed(&mut self.phi)
            .and(changed)
            .par_for_each(|(i, j, k), phi, ch| {
                if forbidden[[lo[0] + i, lo[1] + j, lo[2] + k]] && *phi < h {
                    if phi.is_sign_negative() {
                        inside.fetch_add(1, Ordering::Relaxed);
                    }
                    *phi = h;
                    *ch = true;
                }
            });
        inside.into_inner()
    }

    /// Reset `φ` to the signed distance to `mesh` on the voxels `only` (all if
    /// `None`), keeping the sign: the distance to the closest point on the faces
    /// around the 4 nearest vertices (a closest point on a mesh lies on a face of
    /// a nearby vertex; 4 guards against the nearest vertex not owning the
    /// closest face), clamped to `band`; voxels farther than the band from every
    /// vertex get `±band`. The distance is to the mesh without its `cap`
    /// vertices (may be empty), and the layers on the image's faces are then
    /// copied from their neighbours (module documentation).
    pub fn redistance(&mut self, mesh: &Mesh, cap: &[bool], only: Option<&Array3<bool>>) {
        let open = cap
            .iter()
            .any(|&c| c)
            .then(|| mesh.submesh(&cap.iter().map(|&c| !c).collect::<Vec<_>>()).0);
        let mesh = open.as_ref().unwrap_or(mesh);
        if mesh.vertices.is_empty() {
            return;
        }
        let points = MeshPoints::new(mesh);
        let band = self.band;
        let reach = band + 2.0 * self.geom.spacing.iter().cloned().fold(0.0, f64::max);
        let (_, s1, s2) = self.phi.dim();
        let new: Vec<Option<f32>> = (0..self.phi.len())
            .into_par_iter()
            .map(|f| {
                let (i, j, k) = (f / (s1 * s2), (f / s2) % s1, f % s2);
                if let Some(o) = only {
                    if !o[[i, j, k]] {
                        return None;
                    }
                }
                let q = self.position(i, j, k);
                let sign = if self.phi[[i, j, k]].is_sign_negative() {
                    -1.0
                } else {
                    1.0
                };
                let d = points.closest(q, reach).map_or(band, |c| c.dist.min(band));
                Some((sign * d) as f32)
            })
            .collect();
        let phi = self.phi.as_slice_mut().expect("phi is in standard layout");
        for (p, v) in phi.iter_mut().zip(new) {
            if let Some(v) = v {
                *p = v;
            }
        }
        let mut changed = Array3::from_elem(self.phi.dim(), false);
        self.open_edges(&mut changed, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::nets::extract_surface;
    use crate::util::{norm, sub};

    fn ball(n: usize, r: f64) -> Array3<u8> {
        let c = (n as f64 - 1.0) / 2.0;
        Array3::from_shape_fn((n, n, n), |(i, j, k)| {
            let d = ((i as f64 - c).powi(2) + (j as f64 - c).powi(2) + (k as f64 - c).powi(2)).sqrt();
            (d < r) as u8
        })
    }

    fn mean_radius(m: &Mesh, c: f64) -> (f64, f64) {
        let r: Vec<f64> = m.vertices.iter().map(|&p| norm(sub(p, [c; 3]))).collect();
        let mean = r.iter().sum::<f64>() / r.len() as f64;
        let sd = (r.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / r.len() as f64).sqrt();
        (mean, sd)
    }

    /// A band that follows the moves (`max|s| + 3h`) gives the same surfaces
    /// as a band wide enough for every move.
    #[test]
    fn band_following_the_moves_gives_the_same_surfaces() {
        let n = 48;
        let g = Geometry::new([1.0; 3]);
        let mut mesh = extract_surface(&ball(n, 14.0).view(), &g, 1.0).mesh;
        mesh.taubin_smooth(50, 0.5, 0.1, None);
        let mut wide = LevelSet::from_mesh(&mesh, &[], [n; 3], &g, 6.0, 6.0, 1);
        // the same distances to start from, the band then narrowed
        let mut follow = LevelSet {
            phi: wide.phi.clone(),
            lo: wide.lo,
            dims: wide.dims,
            band: wide.band,
            moved: wide.moved,
            geom: wide.geom,
            step: wide.step,
        };
        let (mut mw, mut mf) = (wide.extract().mesh, follow.extract().mesh);
        assert_eq!(mw.vertices, mf.vertices);
        // within the narrower band, the two are the same distances
        let differ = Zip::from(&wide.phi)
            .and(&follow.phi)
            .fold(0usize, |a, &w, &f| a + (w.abs() < 1.0 && w != f) as usize);
        assert_eq!(differ, 0, "initial distances differ");
        for step in 0..6 {
            // a varying displacement, inwards and outwards, up to 1.6 voxels
            let s: Vec<f64> = mw
                .vertices
                .iter()
                .map(|p| 1.6 * ((0.3 * p[0] + 0.2 * p[1]).sin() * (0.25 * p[2] + step as f64).cos()))
                .collect();
            let smax = s.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
            follow.set_band(&mf, &[], smax + 3.0);
            let fb = follow.band as f32;
            let differ = |a: &LevelSet, b: &LevelSet, within: f32| {
                let mut worst = (0usize, 0.0f32, 0.0f32);
                Zip::from(&a.phi).and(&b.phi).for_each(|&w, &f| {
                    if w.abs() < within && w != f {
                        worst.0 += 1;
                        if (w - f).abs() > (worst.1 - worst.2).abs() {
                            worst = (worst.0, w, f);
                        }
                    }
                });
                worst
            };
            assert_eq!(
                differ(&wide, &follow, fb - 0.01).0,
                0,
                "move {step}: before advancing {:?}",
                differ(&wide, &follow, fb - 0.01)
            );
            let (cw, _) = wide.advance(&mw.vertices, &s, 1.0, 8);
            let (cf, _) = follow.advance(&mf.vertices, &s, 1.0, 8);
            assert_eq!(
                differ(&wide, &follow, 2.0).0,
                0,
                "move {step}: after advancing {:?}",
                differ(&wide, &follow, 2.0)
            );
            let (ew, ef) = (wide.extract().mesh, follow.extract().mesh);
            assert_eq!(ew.vertices, ef.vertices, "move {step}");
            wide.redistance(&ew, &[], Some(&cw));
            follow.redistance(&ef, &[], Some(&cf));
            (mw, mf) = (ew, ef);
        }
    }

    #[test]
    fn sphere_round_trip_and_uniform_move() {
        let n = 40;
        let c = (n as f64 - 1.0) / 2.0;
        let g = Geometry::new([1.0; 3]);
        let mut mesh = extract_surface(&ball(n, 12.0).view(), &g, 1.0).mesh;
        mesh.taubin_smooth(50, 0.5, 0.1, None);
        let (r0, _) = mean_radius(&mesh, c);
        let mut ls = LevelSet::from_mesh(&mesh, &[], [n; 3], &g, 4.0, 4.0, 1);
        // re-extraction reproduces the surface
        let e = ls.extract();
        assert!(e.mesh.is_closed_manifold());
        let (r1, sd1) = mean_radius(&e.mesh, c);
        assert!((r1 - r0).abs() < 0.05, "{r0} {r1}");
        assert!(sd1 < 0.1, "{sd1}");
        // move 1.5 inwards everywhere
        let s = vec![1.5; e.mesh.vertices.len()];
        let (ch, flipped) = ls.advance(&e.mesh.vertices, &s, 1.0, 8);
        // the voxels flipped fill the shell between the radii
        let shell = 4.0 / 3.0 * std::f64::consts::PI * (r1.powi(3) - (r1 - 1.5).powi(3));
        assert!(
            (flipped as f64 / shell - 1.0).abs() < 0.1,
            "{flipped} voxels flipped, shell {shell:.0}"
        );
        let e2 = ls.extract();
        ls.redistance(&e2.mesh, &[], Some(&ch));
        let (r2, sd2) = mean_radius(&e2.mesh, c);
        assert!((r2 - (r1 - 1.5)).abs() < 0.05, "{r1} {r2}");
        assert!(sd2 < 0.1);
        // and a second, outward move after re-distancing
        let s = vec![-2.0; e2.mesh.vertices.len()];
        ls.advance(&e2.mesh.vertices, &s, 1.0, 8);
        let (r3, _) = mean_radius(&ls.extract().mesh, c);
        assert!((r3 - (r2 + 2.0)).abs() < 0.08, "{r2} {r3}");
    }
}
