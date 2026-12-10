//! Each vertex's recent moves, for refinement's convergence test and its
//! extrapolation of steadily decaying moves (ours).
//!
//! **Convergence by direction.** A vertex whose last [`WINDOW`] moves all
//! point the same way, and add up to more than [`FLOOR`] voxels, is still
//! moving: a drift, however slow, is not convergence. A vertex whose moves
//! change sign within the window is settling about a position (the fits'
//! scatter), and one whose moves add up to less than the floor has stopped.
//! Nor is a vertex whose moves keep one sign but shrink still moving once the
//! rest of its way is below the floor: for moves `d_k ∝ r^k` the rest is
//! `d_n r/(1 − r)`, with `r` the median ratio of consecutive moves in the
//! window (an asymptotic approach whose limit is within the floor; a drift
//! that does not decay, `r` near 1 or above, is still moving). The median
//! is robust to the near-zero moves that precede a jump (a full fit
//! releasing frozen nodes), which a rate from the window's ends is not.
//! The surface has converged when no region of it (radius
//! [`RefineOptions::region_radius`](super::RefineOptions::region_radius)) is
//! mostly still moving: a few scattered vertices whose fits happen to agree
//! in sign do not hold it up, a drifting patch does. The test is free of the
//! surface's size and of units (the floor is in voxels).
//!
//! **Extrapolation.** Refinement's moves shrink geometrically where it
//! converges slowly (each fit asks for a fixed fraction of the previous
//! move). For moves `d_k = d_0 r^k` the rest of the way is `d_n r/(1 − r)`
//! (Aitken's Δ², a form of Richardson extrapolation), which replaces the
//! dozens of moves it would take. A vertex is extrapolated only when its
//! last moves keep one sign and their ratios are steady (a decay, not
//! noise); the jump is averaged over the extrapolated vertices of its region
//! (so no vertex jumps alone), made only where at least half of the region's
//! moving vertices are extrapolated (its settled vertices neither help nor
//! hinder), and capped at the largest move. A jump too far
//! is corrected by the next fits (its sign flips), and a drift that does not
//! decay (`r` near 1) gets no jump and keeps refinement going.

use rayon::prelude::*;

use crate::kdtree::KdTree;
use crate::util::V3;

/// Moves per vertex the tests look at: the fits' scatter keeps one sign
/// over the window by chance once in `2^(WINDOW − 1)` (1 in 128), so on a
/// surface of tens of thousands of vertices chance runs rarely cluster into
/// a region (with 5 moves, 1 in 16, they did at every move on the HR-pQCT
/// tibia), while a drift keeps its sign whatever the window.
pub const WINDOW: usize = 8;
/// Net movement over the window (voxels) below which a vertex has stopped:
/// a quarter of a voxel over [`WINDOW`] moves. A drift slower than that
/// would take more than 30 moves to change the mask by a voxel; on the
/// HR-pQCT standard sites the fits' scatter left a few patches of a handful
/// of vertices wandering at 0.01–0.05 voxel per move, in a different place
/// every run, which a lower floor counted as still moving. A drift into a
/// dent (0.04 voxel per move, 0.3 voxel over the window) is still caught.
pub const FLOOR: f64 = 0.25;
/// Largest spread of the move ratios over the window for a steady decay.
const RATIO_SPREAD: f64 = 0.3;
/// Largest ratio extrapolated (beyond it the jump `r/(1 − r)` is too
/// uncertain: a drift).
const MAX_RATIO: f64 = 0.95;

/// A vertex's last moves (inward positive, physical units), oldest first.
#[derive(Clone, Copy, Debug, Default)]
pub struct Moves {
    d: [f64; WINDOW],
    n: u8,
}

impl Moves {
    pub fn push(&mut self, d: f64) {
        if (self.n as usize) < WINDOW {
            self.d[self.n as usize] = d;
            self.n += 1;
        } else {
            self.d.rotate_left(1);
            self.d[WINDOW - 1] = d;
        }
    }

    fn full(&self) -> Option<&[f64; WINDOW]> {
        (self.n as usize == WINDOW).then_some(&self.d)
    }

    /// Still moving: a full window of moves of one sign adding up to more
    /// than `floor`, unless they decay and the rest of the way is within
    /// `floor` (module documentation). An incomplete window has not shown
    /// that it has stopped.
    pub fn moving(&self, floor: f64) -> bool {
        match self.full() {
            None => true,
            Some(d) => {
                let one_sign = d.iter().all(|&v| v > 0.0) || d.iter().all(|&v| v < 0.0);
                if !one_sign || d.iter().sum::<f64>().abs() <= floor {
                    return false;
                }
                // the median ratio of consecutive moves
                let mut ratios: Vec<f64> = d.windows(2).map(|w| w[1] / w[0]).collect();
                ratios.sort_by(f64::total_cmp);
                let r = ratios[ratios.len() / 2];
                !(r < 1.0 && (d[WINDOW - 1] * r / (1.0 - r)).abs() <= floor)
            }
        }
    }

    /// The moves in the window, oldest first.
    pub fn window(&self) -> &[f64] {
        &self.d[..self.n as usize]
    }

    /// The net move over the window.
    pub fn net(&self) -> f64 {
        self.d[..self.n as usize].iter().sum()
    }

    /// The rest of a steadily decaying run of moves, `d r/(1 − r)` with `d`
    /// the last move and `r` the mean ratio of consecutive moves (`None`
    /// unless the window is full, of one sign, and decays steadily).
    pub fn remaining(&self) -> Option<f64> {
        let d = self.full()?;
        if !(d.iter().all(|&v| v > 0.0) || d.iter().all(|&v| v < 0.0)) {
            return None;
        }
        let ratios: Vec<f64> = d.windows(2).map(|w| w[1] / w[0]).collect();
        let (lo, hi) = ratios
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &r| (a.min(r), b.max(r)));
        let r = ratios.iter().sum::<f64>() / ratios.len() as f64;
        (hi - lo <= RATIO_SPREAD && r > 0.0 && r <= MAX_RATIO).then(|| d[WINDOW - 1] * r / (1.0 - r))
    }
}

/// Those of `vertices` (indices into `points`) that lie in a region that is
/// mostly still moving: at least half of the vertices within `radius` of
/// them are moving (module documentation).
pub fn moving_in_regions(points: &[V3], vertices: &[usize], moving: &[bool], radius: f64) -> Vec<usize> {
    let pts: Vec<V3> = vertices.iter().map(|&v| points[v]).collect();
    if pts.is_empty() {
        return Vec::new();
    }
    let tree = KdTree::new(&pts);
    (0..pts.len())
        .into_par_iter()
        .filter(|&i| {
            if !moving[vertices[i]] {
                return false;
            }
            let mut near = Vec::new();
            tree.within(pts[i], radius, &mut near);
            let m = near.iter().filter(|&&(u, _)| moving[vertices[u as usize]]).count();
            2 * m >= near.len()
        })
        .map(|i| vertices[i])
        .collect()
}

/// Per vertex, the extrapolated rest of its moves, averaged over the
/// extrapolated vertices within `radius` among `vertices` (0 elsewhere;
/// only where at least half of the `moving` ones within `radius` are
/// extrapolated), capped so that the whole move `s + jump` stays within
/// `cap`.
pub fn jumps(
    points: &[V3],
    vertices: &[usize],
    moving: &[bool],
    remaining: &[Option<f64>],
    s: &[f64],
    radius: f64,
    cap: f64,
) -> Vec<f64> {
    let mut out = vec![0.0; points.len()];
    let pts: Vec<V3> = vertices.iter().map(|&v| points[v]).collect();
    if pts.is_empty() {
        return out;
    }
    let tree = KdTree::new(&pts);
    let jump: Vec<(usize, f64)> = (0..pts.len())
        .into_par_iter()
        .filter_map(|i| {
            let v = vertices[i];
            remaining[v]?;
            let mut near = Vec::new();
            tree.within(pts[i], radius, &mut near);
            let r: Vec<f64> = near
                .iter()
                .filter_map(|&(u, _)| remaining[vertices[u as usize]])
                .collect();
            let m = near.iter().filter(|&&(u, _)| moving[vertices[u as usize]]).count();
            if 2 * r.len() < m {
                return None;
            }
            let mean = r.iter().sum::<f64>() / r.len() as f64;
            let total = (s[v] + mean).clamp(-cap, cap);
            Some((v, total - s[v]))
        })
        .collect();
    for (v, j) in jump {
        out[v] = j;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(d: &[f64]) -> Moves {
        let mut m = Moves::default();
        for &v in d {
            m.push(v);
        }
        m
    }

    /// A full window of `f(k)`, `k = 0..WINDOW`.
    fn window(f: impl Fn(usize) -> f64) -> Moves {
        of(&(0..WINDOW).map(f).collect::<Vec<_>>())
    }

    #[test]
    fn direction_decides_whether_a_vertex_still_moves() {
        // a slow drift in one direction is still moving
        assert!(window(|_| 0.02).moving(0.01));
        // scatter about a position is not
        assert!(!window(|k| if k % 2 == 0 { 0.2 } else { -0.15 }).moving(0.01));
        // nor is one that has stopped (below the floor)
        assert!(!window(|_| 0.001).moving(0.1));
        // too few moves to tell
        assert!(of(&[0.0, 0.0]).moving(0.01));
        // a decay whose rest of the way is within the floor has converged
        // (moves 0.1 · 0.6^k: the rest is d_n · 0.6 / 0.4 = 1.5 d_n)
        let decay = |d0: f64| window(move |k| d0 * 0.6f64.powi(k as i32));
        let last = 0.6f64.powi(WINDOW as i32 - 1);
        assert!(!decay(0.1).moving(2.0 * 1.5 * 0.1 * last));
        assert!(!decay(-0.1).moving(2.0 * 1.5 * 0.1 * last));
        // but not one whose rest is farther, nor a drift that does not decay
        assert!(decay(0.1).moving(0.5 * 1.5 * 0.1 * last));
        assert!(window(|k| 0.01 + 0.001 * (k % 2) as f64).moving(0.05));
        // a jump after near-zero moves (a full fit releasing frozen nodes),
        // then a decay: the rate is that of the decay
        let jump = window(|k| if k < 3 { 2e-4 } else { 0.36 * 0.5f64.powi(k as i32 - 3) });
        assert!(!jump.moving(0.05));
        // the window keeps the latest moves
        let mut m = window(|_| 0.3);
        m.push(-0.1);
        assert!(!m.moving(0.01));
    }

    #[test]
    fn a_geometric_decay_is_extrapolated_to_its_limit() {
        // d_k = 0.8^k: after the window the rest is d_n · 0.8 / 0.2
        let d: Vec<f64> = (0..WINDOW).map(|k| 0.8f64.powi(k as i32)).collect();
        let rest = of(&d).remaining().unwrap();
        assert!((rest - d[WINDOW - 1] * 4.0).abs() < 1e-12);
        // the moves made plus the rest reach the limit 1 / (1 − 0.8) = 5
        assert!((d.iter().sum::<f64>() + rest - 5.0).abs() < 1e-12);
        // not a decay: noise, a drift, a sign change
        assert!(window(|k| if k % 2 == 0 { 1.0 } else { 0.25 }).remaining().is_none());
        assert!(window(|_| 1.0).remaining().is_none());
        assert!(window(|k| if k == 2 { -0.6 } else { 0.8f64.powi(k as i32) })
            .remaining()
            .is_none());
    }
}
