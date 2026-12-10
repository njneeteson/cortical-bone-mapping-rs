//! Forward-mode dual numbers in `N` directions, for the Kalman filter's
//! derivatives: through the texture's gate (`N = 2`: the cortex's mid-line
//! `m` and thickness `t`), or through everything with cortical pores
//! (`N = 5`: all of a node's parameters).

// the product and quotient rules: clippy takes their sums for mistakes
#![allow(clippy::suspicious_arithmetic_impl)]

use std::ops::{Add, Div, Mul, Sub};

/// `v + Σ dᵢ εᵢ` with `εᵢ εⱼ = 0`: a value and its derivatives in `N`
/// directions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Dual<const N: usize = 2> {
    pub v: f64,
    pub d: [f64; N],
}

impl<const N: usize> Default for Dual<N> {
    fn default() -> Self {
        Dual::c(0.0)
    }
}

impl<const N: usize> Dual<N> {
    /// A constant (zero derivatives).
    #[inline]
    pub fn c(v: f64) -> Self {
        Dual { v, d: [0.0; N] }
    }

    /// `f(self)` for a scalar function of value `f` and slope `df` here.
    #[inline]
    fn chain(self, f: f64, df: f64) -> Self {
        Dual {
            v: f,
            d: self.d.map(|d| d * df),
        }
    }

    #[inline]
    pub fn exp(self) -> Self {
        let e = self.v.exp();
        self.chain(e, e)
    }

    #[inline]
    pub fn ln(self) -> Self {
        self.chain(self.v.ln(), 1.0 / self.v)
    }
}

impl<const N: usize> Add for Dual<N> {
    type Output = Dual<N>;
    #[inline]
    fn add(self, o: Dual<N>) -> Dual<N> {
        Dual {
            v: self.v + o.v,
            d: std::array::from_fn(|i| self.d[i] + o.d[i]),
        }
    }
}

impl<const N: usize> Sub for Dual<N> {
    type Output = Dual<N>;
    #[inline]
    fn sub(self, o: Dual<N>) -> Dual<N> {
        Dual {
            v: self.v - o.v,
            d: std::array::from_fn(|i| self.d[i] - o.d[i]),
        }
    }
}

impl<const N: usize> Mul for Dual<N> {
    type Output = Dual<N>;
    #[inline]
    fn mul(self, o: Dual<N>) -> Dual<N> {
        Dual {
            v: self.v * o.v,
            d: std::array::from_fn(|i| self.d[i] * o.v + self.v * o.d[i]),
        }
    }
}

impl<const N: usize> Div for Dual<N> {
    type Output = Dual<N>;
    #[inline]
    fn div(self, o: Dual<N>) -> Dual<N> {
        let q = self.v / o.v;
        Dual {
            v: q,
            d: std::array::from_fn(|i| (self.d[i] - q * o.d[i]) / o.v),
        }
    }
}

impl<const N: usize> Mul<f64> for Dual<N> {
    type Output = Dual<N>;
    #[inline]
    fn mul(self, k: f64) -> Dual<N> {
        Dual {
            v: self.v * k,
            d: self.d.map(|d| d * k),
        }
    }
}
