//! Room around a bone in an image cropped close to it.
//!
//! HR-pQCT images are often cropped to a few voxels around the bone in the
//! plane of the slices. Where the surface reaches the edge of the array,
//! surface extraction closes it there with a cap, as it must where the bone
//! is cut by the image (the first and last slices of a scan), and a cap is
//! not fitted (and the level set treats its face as open): the surface sticks
//! to the edge in flat "wings" and never settles. So refinement pads every face of the image the bone is
//! not cut by with a margin of voxels that hold no data: their profile
//! samples get zero weight and the surface is kept out of them (they are
//! excluded), but the surface can lie against the image's edge without
//! becoming a cap.
//!
//! A face is cut where the scanning protocol says bone may be cut off
//! ([`RefineOptions::cut_faces`](super::RefineOptions::cut_faces), by
//! default the first and last slices) and the starting mask meets it over at
//! least half its largest section parallel to it within the margin of the
//! face. A cut end meets the face over a whole section of the bone, about as
//! large as the sections just inside it; a bone that only comes near the
//! edge meets it over a sliver, which widens quickly inwards (for a rounded
//! surface, about a third of the section a few voxels in). The comparison is
//! local: a shaft cut by the image is a cut end even where the bone is many
//! times wider elsewhere (a femur's shaft and its condyles). It does not
//! depend on the bone's size or the units. Every other face is padded: where
//! the field of view clips a bone along its side (the image's edge runs along
//! the bone's surface), the section hardly changes inwards either, but
//! opening the surface there lets it creep into the bone.

use ndarray::{s, Array3, ArrayView3, Axis};

use crate::options::Options;
use crate::volume::Voxel;

/// The voxels added before (`lo`) and after (`hi`) the image along each axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Padding {
    pub lo: [usize; 3],
    pub hi: [usize; 3],
}

impl Padding {
    /// `margin` voxels on each face the mask is not cut by; only the faces
    /// marked in `cut_faces` (per axis, first and last) can be cut (module
    /// documentation).
    pub fn of<U: Voxel>(mask: &ArrayView3<U>, margin: usize, cut_faces: &[[bool; 2]; 3]) -> Padding {
        let (mut lo, mut hi) = ([0; 3], [0; 3]);
        for axis in 0..3 {
            let n = mask.len_of(Axis(axis));
            let count = |i: usize| {
                mask.index_axis(Axis(axis), i)
                    .iter()
                    .filter(|v| v.to_f64() != 0.0)
                    .count()
            };
            // the largest section within `margin` voxels of the face
            let near = |range: std::ops::RangeInclusive<usize>| range.map(count).max().unwrap_or(0);
            let reach = margin.min(n - 1);
            let cut = |face: usize, section: usize| section > 0 && 2 * count(face) >= section;
            let [may_lo, may_hi] = cut_faces[axis];
            lo[axis] = if may_lo && cut(0, near(0..=reach)) { 0 } else { margin };
            hi[axis] = if may_hi && cut(n - 1, near(n - 1 - reach..=n - 1)) {
                0
            } else {
                margin
            };
        }
        Padding { lo, hi }
    }

    pub fn is_none(&self) -> bool {
        self.lo == [0; 3] && self.hi == [0; 3]
    }

    fn shape(&self, dim: (usize, usize, usize)) -> (usize, usize, usize) {
        (
            dim.0 + self.lo[0] + self.hi[0],
            dim.1 + self.lo[1] + self.hi[1],
            dim.2 + self.lo[2] + self.hi[2],
        )
    }

    /// The image padded with its edge voxels (their values are never used:
    /// the padding is excluded).
    pub fn image<T: Voxel>(&self, a: &ArrayView3<T>) -> Array3<T> {
        let (d0, d1, d2) = a.dim();
        let [l0, l1, l2] = self.lo;
        let clamp = |i: usize, l: usize, d: usize| i.saturating_sub(l).min(d - 1);
        Array3::from_shape_fn(self.shape(a.dim()), |(i, j, k)| {
            a[[clamp(i, l0, d0), clamp(j, l1, d1), clamp(k, l2, d2)]]
        })
    }

    /// A mask padded with zeros (`0`/`1`).
    pub fn mask<U: Voxel>(&self, a: &ArrayView3<U>) -> Array3<u8> {
        let mut out = Array3::zeros(self.shape(a.dim()));
        out.slice_mut(self.interior(a.dim()))
            .assign(&a.mapv(|v| u8::from(v.to_f64() != 0.0)));
        out
    }

    /// The excluded voxels: the padding, and `exclude` within the image.
    pub fn exclude(&self, exclude: Option<&Array3<bool>>, dim: (usize, usize, usize)) -> Array3<bool> {
        let mut out = Array3::from_elem(self.shape(dim), true);
        let mut inner = out.slice_mut(self.interior(dim));
        match exclude {
            Some(e) => inner.assign(e),
            None => inner.fill(false),
        }
        out
    }

    /// The options with the origin moved to the padded array's first voxel.
    pub fn options(&self, o: &Options) -> Options {
        let mut out = o.clone();
        for a in 0..3 {
            out.geometry.origin[a] -= self.lo[a] as f64 * o.geometry.spacing[a];
        }
        out
    }

    /// A padded array cropped back to the image.
    pub fn crop<A: Clone>(&self, a: Array3<A>, dim: (usize, usize, usize)) -> Array3<A> {
        a.slice(self.interior(dim)).to_owned()
    }

    fn interior(
        &self,
        dim: (usize, usize, usize),
    ) -> ndarray::SliceInfo<[ndarray::SliceInfoElem; 3], ndarray::Ix3, ndarray::Ix3> {
        let [l0, l1, l2] = self.lo;
        s![l0..l0 + dim.0, l1..l1 + dim.1, l2..l2 + dim.2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faces_a_bone_is_cut_by_are_not_padded() {
        // a shaft along axis 0 through both end slices, 1 voxel from the low
        // face of axis 2 and well clear of the others
        let mask = Array3::from_shape_fn((10, 20, 20), |(_, j, k)| {
            u8::from((5..15).contains(&j) && (1..12).contains(&k))
        });
        let all = [[true; 2]; 3];
        let p = Padding::of(&mask.view(), 3, &all);
        assert_eq!(
            p,
            Padding {
                lo: [0, 3, 3],
                hi: [0, 3, 3]
            }
        );
        // a mask touching the low face of axis 2 along a sliver only (one
        // row of voxels per slice): not a cut
        let mut m = mask.clone();
        m.slice_mut(s![.., 5..6, 0]).fill(1);
        assert_eq!(Padding::of(&m.view(), 3, &all).lo[2], 3);
        // a narrow shaft cut by the high face of axis 0, the bone many times
        // wider away from it (a femur's shaft and condyles, cut too): both cut
        let femur = Array3::from_shape_fn((30, 20, 20), |(i, j, k)| {
            u8::from(if i < 15 {
                (2..18).contains(&j) && (2..18).contains(&k)
            } else {
                (8..12).contains(&j) && (8..12).contains(&k)
            })
        });
        let p2 = Padding::of(&femur.view(), 3, &all);
        assert_eq!((p2.lo[0], p2.hi[0]), (0, 0));
        // the same shaft clipped at its side by the high face of axis 2 over
        // every slice (its section hardly changes inwards): padded unless the
        // face is listed as one that may cut bone; the axial ends stay cut
        let clipped = Array3::from_shape_fn((10, 20, 20), |(_, j, k)| u8::from((5..15).contains(&j) && k >= 8));
        let axial = Padding::of(&clipped.view(), 3, &crate::refine::options::AXIAL_ENDS);
        assert_eq!((axial.lo, axial.hi), ([0, 3, 3], [0, 3, 3]));
        assert_eq!(Padding::of(&clipped.view(), 3, &all).hi[2], 0);
        // the padded mask, excluded voxels and options round-trip
        let pm = p.mask(&mask.view());
        assert_eq!(pm.dim(), (10, 26, 26));
        assert_eq!(p.crop(pm, mask.dim()), mask);
        let e = p.exclude(None, mask.dim());
        assert!(e[[0, 0, 0]] && !e[[0, 3, 3]] && e[[0, 25, 25]]);
        let o = p.options(&Options::default());
        assert_eq!(
            o.geometry.origin[1],
            Options::default().geometry.origin[1] - 3.0 * o.geometry.spacing[1]
        );
    }
}
