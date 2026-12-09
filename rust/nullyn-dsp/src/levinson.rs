//! Levinson–Durbin recursion for the LPC prewhitening filter.
//!
//! Same recursion as `nullyn._accel._levinson_nb` (the package's optional
//! numba kernel), which issue #13 measured within ~1e-16 of
//! `scipy.linalg.solve_toeplitz` on typical frames.

/// Solve for LPC coefficients `a[1..=p]` from autocorrelation `r[0..=p]`.
///
/// Writes `a[0] = 1` and the coefficients into `a` (length `p + 1`), using
/// `tmp` (length `p + 1`) as scratch. Returns `false`, leaving `a` in an
/// unspecified state, if the recursion breaks down (a zero prediction error
/// or a non-finite coefficient); the caller then keeps its previous filter,
/// as the Python code does when `solve_toeplitz` raises.
pub fn levinson(r: &[f64], a: &mut [f64], tmp: &mut [f64]) -> bool {
    let p = r.len() - 1;
    debug_assert!(a.len() == p + 1 && tmp.len() == p + 1);
    a.fill(0.0);
    a[0] = 1.0;
    let mut e = r[0];
    for i in 1..=p {
        if e == 0.0 {
            return false;
        }
        let mut acc = r[i];
        for j in 1..i {
            acc += a[j] * r[i - j];
        }
        let k = -acc / e;
        if !k.is_finite() {
            return false;
        }
        tmp[..=i].copy_from_slice(&a[..=i]);
        for j in 1..i {
            a[j] = tmp[j] + k * tmp[i - j];
        }
        a[i] = k;
        e *= 1.0 - k * k;
    }
    a.iter().all(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_ar1() {
        // x[n] = 0.9 x[n-1] + w[n]: r[k] = 0.9^k (up to scale); a = [1, -0.9, 0, …].
        let r: Vec<f64> = (0..5).map(|k| 0.9f64.powi(k)).collect();
        let mut a = vec![0.0; 5];
        let mut t = vec![0.0; 5];
        assert!(levinson(&r, &mut a, &mut t));
        assert!((a[1] + 0.9).abs() < 1e-12);
        for v in &a[2..] {
            assert!(v.abs() < 1e-12);
        }
    }

    #[test]
    fn rejects_zero_energy() {
        let r = [0.0, 0.0, 0.0];
        let mut a = [0.0; 3];
        let mut t = [0.0; 3];
        assert!(!levinson(&r, &mut a, &mut t));
    }
}
