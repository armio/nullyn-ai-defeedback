//! Small numeric helpers that reproduce NumPy / Python behaviour exactly.
//!
//! The Python package relies on `np.sum` / `np.mean` (pairwise summation),
//! `np.hanning` and Python's `round` (round half to even). Using the same
//! operations in the same order keeps the port's rounding close to Python's.

/// NumPy's pairwise-summation block size (`PW_BLOCKSIZE`).
const PW_BLOCKSIZE: usize = 128;

/// `np.sum(a)` for a contiguous float64 array, in NumPy's summation order.
#[inline]
pub fn pairwise_sum(a: &[f64]) -> f64 {
    pairwise_sum_by(a.len(), |i| a[i])
}

/// `np.sum([f(0), …, f(n-1)])` without building the array.
#[inline]
pub fn pairwise_sum_by<F: Fn(usize) -> f64 + Copy>(n: usize, f: F) -> f64 {
    pw(0, n, f)
}

fn pw<F: Fn(usize) -> f64 + Copy>(start: usize, n: usize, f: F) -> f64 {
    if n < 8 {
        let mut res = -0.0;
        for i in 0..n {
            res += f(start + i);
        }
        res
    } else if n <= PW_BLOCKSIZE {
        let mut r = [0.0f64; 8];
        for (j, rj) in r.iter_mut().enumerate() {
            *rj = f(start + j);
        }
        let end = n - n % 8;
        let mut i = 8;
        while i < end {
            for (j, rj) in r.iter_mut().enumerate() {
                *rj += f(start + i + j);
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += f(start + i);
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pw(start, n2, f) + pw(start + n2, n - n2, f)
    }
}

/// `np.mean(a)`.
#[inline]
pub fn mean(a: &[f64]) -> f64 {
    pairwise_sum(a) / a.len() as f64
}

/// `np.std(x)` (population, ddof = 0) with NumPy's operation order.
pub fn std(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let m = pairwise_sum(x) / n;
    let ss = pairwise_sum_by(x.len(), |i| {
        let d = x[i] - m;
        d * d
    });
    (ss / n).sqrt()
}

/// `np.hanning(m)`: `0.5 + 0.5 * cos(pi * n / (m - 1))`, `n = 1-m, 3-m, …, m-1`.
pub fn hanning(m: usize) -> Vec<f64> {
    match m {
        0 => Vec::new(),
        1 => vec![1.0],
        _ => {
            let mf = m as f64;
            (0..m)
                .map(|k| {
                    let n = (1.0 - mf) + (k as f64) * 2.0;
                    0.5 + 0.5 * (std::f64::consts::PI * n / (mf - 1.0)).cos()
                })
                .collect()
        }
    }
}

/// Python's `round(x)` for a float: round half to even.
#[inline]
pub fn round_half_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// `scipy.fft.next_fast_len(target)` (complex transforms: 11-smooth sizes).
pub fn next_fast_len(target: usize) -> usize {
    let mut n = target.max(1);
    loop {
        let mut m = n;
        for p in [2usize, 3, 5, 7, 11] {
            while m % p == 0 {
                m /= p;
            }
        }
        if m == 1 {
            return n;
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_matches_naive_sum_closely() {
        for n in [0usize, 1, 7, 8, 9, 127, 128, 129, 1000, 3072] {
            let a: Vec<f64> = (0..n)
                .map(|i| ((i * 7919) % 1013) as f64 * 0.37 - 150.0)
                .collect();
            let naive: f64 = a.iter().sum();
            assert!(
                (pairwise_sum(&a) - naive).abs() <= 1e-9 * (1.0 + naive.abs()),
                "n={n}"
            );
        }
    }

    #[test]
    fn hanning_is_symmetric_and_zero_at_ends() {
        let w = hanning(1024);
        assert_eq!(w.len(), 1024);
        assert!(w[0].abs() < 1e-15 && w[1023].abs() < 1e-15);
        for i in 0..512 {
            assert!((w[i] - w[1023 - i]).abs() < 1e-15);
        }
    }

    #[test]
    fn round_half_even_like_python() {
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(3.5), 4.0);
        assert_eq!(round_half_even(-0.5), -0.0);
        assert_eq!(round_half_even(2822.4), 2822.0);
    }

    #[test]
    fn next_fast_len_like_scipy() {
        assert_eq!(next_fast_len(2376), 2376);
        assert_eq!(next_fast_len(1049), 1050);
        assert_eq!(next_fast_len(13), 14);
    }
}
