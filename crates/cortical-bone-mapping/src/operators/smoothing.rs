//! The spatial regularisation operator `ω` of our paper (Neeteson & Boyd
//! 2025).
//!
//! ```text
//! (ω x)_i = x_i − Σ_{k ∈ N(i)} w_ik x_k,   w_ik = exp(−d_ik²/2σ²) / Σ_{l ∈ N(i)} exp(−d_il²/2σ²)
//! ```
//!
//! with `N(i)` the `k` nearest nodes of `i` (excluding `i`), or every node
//! within the cut-off, and `d_ik` their distances. `ω x` is the deviation of each value from a Gaussian-weighted
//! local mean: it vanishes for a constant field, so `‖ω x‖²` penalises
//! roughness but not level. As a difference of a value and a local average it
//! is a discrete (graph) Laplacian up to a scale factor.
//!
//! Two departures from the paper, both deliberate: the node is not its own
//! neighbour (a self-weight only rescales `ω` by `1 − w_ii`, which varies from
//! node to node and so weights the penalty unevenly), and neighbours farther
//! than `cutoff · σ` can be dropped (the nearest is always kept). With
//! `k` nearest neighbours the operator acts over the radius they cover,
//! `≈ √(k/π) ×` the node spacing, so at fine node spacing the Gaussian is nearly
//! flat and `k`, not `σ`, sets the length scale; `cutoff = ∞` keeps the
//! paper's operator. Taking every node within the cut-off instead (no `k`)
//! lets `σ` set the length scale at any node spacing.
//!
//! # References
//!
//! * N. J. Neeteson, S. K. Boyd, *Advancing Cortical Bone Mapping with global
//!   optimization*, Computers in Biology and Medicine, 2025,
//!   doi:10.1016/j.compbiomed.2025.110636.

use rayon::prelude::*;

use super::neighbours::Neighbours;
use super::{gaussian_weights, SparseRows};

/// The spatial regularisation operator `ω` with the off-diagonal
/// weights stored as `f32`: `(ω x)_i = x_i − Σ_k w_ik x_k`, `Σ_k w_ik = 1`.
pub struct SmoothingOperator {
    pub rows: SparseRows<f32>,
}

impl SmoothingOperator {
    /// Build `ω` from the neighbours of each point (excluding the point
    /// itself, by the distance of `neighbours`) with normalised Gaussian
    /// weights of standard deviation `σ` (`gaussian_weights`), keeping only
    /// neighbours within `cutoff · σ` of the point but always at least the
    /// nearest one. `k = Some(k)`: the `k` nearest (`cutoff = ∞` reproduces
    /// the plain k-nearest-neighbour operator of our paper); `k = None`: every
    /// point within `cutoff · σ` (which must be finite), so the operator's
    /// reach is set by `σ` whatever the node spacing.
    ///
    /// Memory: 8 bytes per stored neighbour (`u32` index + `f32` weight; single
    /// precision is ample for averaging weights). Rows are built a block at a
    /// time (a sixteenth of them at most) and appended to storage sized once
    /// up front, so construction holds at most one block beyond the operator.
    pub fn new(neighbours: &Neighbours, k: Option<usize>, sigma: f64, cutoff: f64) -> Self {
        let n = neighbours.points().len();
        // a sixteenth of the rows at most, so a block adds little to the operator
        let block = (n / 16).clamp(256, 1 << 14);
        let r = cutoff * sigma;
        let r2 = r * r;
        let k = k.map(|k| k.max(1).min(n.saturating_sub(1)));
        assert!(
            k.is_some() || r.is_finite(),
            "all neighbours within the cut-off needs a finite cut-off"
        );
        let s = crate::stage!("smoothing operator");
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut cols: Vec<u32> = Vec::new();
        let mut vals: Vec<f32> = Vec::new();
        if n > 1 && k != Some(0) {
            for lo in (0..n).step_by(block) {
                let rows: Vec<Vec<(u32, f32)>> = (lo..(lo + block).min(n))
                    .into_par_iter()
                    .map_init(
                        || (neighbours.scratch(), Vec::new()),
                        |(s, cand), i| {
                            let nn = match k {
                                Some(k) => {
                                    let mut nn = neighbours.nearest(i, k, s);
                                    let keep = nn.iter().filter(|x| x.1 <= r2).count().max(1);
                                    nn.truncate(keep);
                                    nn
                                }
                                None => {
                                    neighbours.within(i, r, cand, s);
                                    let nn: Vec<_> = cand.iter().copied().filter(|x| x.0 as usize != i).collect();
                                    if nn.is_empty() {
                                        neighbours.nearest(i, 1, s)
                                    } else {
                                        nn
                                    }
                                }
                            };
                            let d2: Vec<f64> = nn.iter().map(|x| x.1).collect();
                            let w = gaussian_weights(&d2, sigma);
                            nn.iter().zip(w).map(|(&(j, _), wj)| (j, wj as f32)).collect()
                        },
                    )
                    .collect();
                // Size the storage once, never by doubling (which would hold
                // up to three times the operator while it copies): `n k` for
                // the k nearest (an upper bound, as rows only shrink by the
                // cut-off), otherwise the first block's mean row length over
                // all `n` rows with 5% to spare; exact growth if that falls short.
                let need: usize = rows.iter().map(Vec::len).sum();
                if lo == 0 {
                    let total = match k {
                        Some(k) => n * k,
                        None => (need as f64 / rows.len() as f64 * n as f64 * 1.05).ceil() as usize,
                    };
                    cols.reserve_exact(total.max(need));
                    vals.reserve_exact(total.max(need));
                } else {
                    cols.reserve_exact(need);
                    vals.reserve_exact(need);
                }
                for row in rows {
                    cols.extend(row.iter().map(|x| x.0));
                    vals.extend(row.iter().map(|x| x.1));
                    offsets.push(cols.len());
                }
            }
            // give back a large surplus only (shrinking copies the operator)
            if cols.len() < cols.capacity() * 3 / 4 {
                cols.shrink_to_fit();
                vals.shrink_to_fit();
            }
        } else {
            offsets.resize(n + 1, 0);
        }
        let w = cols.len();
        crate::done!(
            s,
            "{n} nodes, {} neighbours within {:.3} (sigma {sigma}): {w} weights, {:.1} per node, {:.1} MB",
            k.map_or("all".to_string(), |k| k.to_string()),
            r,
            w as f64 / n.max(1) as f64,
            (w * 8) as f64 / 1e6
        );
        SmoothingOperator {
            rows: SparseRows {
                offsets,
                cols,
                vals,
                ncols: n,
            },
        }
    }

    /// `out = ω x = x − W x`.
    pub fn apply(&self, x: &[f64], out: &mut [f64]) {
        self.rows.apply(x, out);
        out.par_iter_mut().zip(x.par_iter()).for_each(|(o, &xi)| *o = xi - *o);
    }

    /// `out = ωᵀ y = y − Wᵀ y`.
    pub fn apply_t(&self, y: &[f64], out: &mut [f64]) {
        self.rows.apply_t(y, out);
        out.par_iter_mut().zip(y.par_iter()).for_each(|(o, &yi)| *o = yi - *o);
    }

    /// [`Self::apply`] for up to 8 vectors in one pass over the operator.
    pub fn apply_many(&self, xs: &[&[f64]], outs: &mut [Vec<f64>]) {
        assert!(xs.len() <= 8 && outs.len() >= xs.len());
        self.rows.apply_many(xs, outs);
        for (o, x) in outs.iter_mut().zip(xs) {
            o.par_iter_mut().zip(x.par_iter()).for_each(|(o, &xi)| *o = xi - *o);
        }
    }

    /// [`Self::apply_t`] for up to 8 vectors in one pass over the operator.
    pub fn apply_t_many(&self, ys: &[&[f64]], outs: &mut [Vec<f64>]) {
        assert!(ys.len() <= 8 && outs.len() >= ys.len());
        self.rows.apply_t_many(ys, outs);
        for (o, y) in outs.iter_mut().zip(ys) {
            o.par_iter_mut().zip(y.par_iter()).for_each(|(o, &yi)| *o = yi - *o);
        }
    }

    /// Diagonal of `ωᵀω` (for the block-Jacobi preconditioner):
    /// `(ωᵀω)_ii = Σ_l ω_li² = 1 + Σ_l w_li²`, since `ω = I − W` and the cross
    /// term `−2 w_ii` is zero (points are not their own neighbours).
    pub fn gram_diag(&self) -> Vec<f64> {
        let ones = vec![1.0; self.rows.nrows()];
        let mut d = self.rows.col_sq_weighted(&ones);
        d.iter_mut().for_each(|v| *v += 1.0);
        d
    }

    /// Bytes used by the operator.
    pub fn memory_bytes(&self) -> usize {
        self.rows.nnz() * (4 + 4) + self.rows.offsets.len() * 8
    }
}
