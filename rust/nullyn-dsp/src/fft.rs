//! Real FFTs with NumPy's conventions, on preallocated buffers.
//!
//! `rfft` is unnormalised and `irfft` scales by `1/n`, like `numpy.fft`.
//! `irfft` ignores the imaginary parts of the DC and Nyquist bins, as NumPy
//! does. No method allocates.

use std::sync::Arc;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub use realfft::num_complex::Complex;

/// Double-precision complex number.
pub type C64 = Complex<f64>;

/// A forward / inverse real FFT pair of one length, with its own scratch.
pub struct Fft {
    n: usize,
    fwd: Arc<dyn RealToComplex<f64>>,
    inv: Arc<dyn ComplexToReal<f64>>,
    rbuf: Vec<f64>,
    cbuf: Vec<C64>,
    scratch: Vec<C64>,
    scale: f64,
}

impl Fft {
    pub fn new(n: usize) -> Self {
        assert!(n >= 2, "FFT length must be at least 2");
        let mut planner = RealFftPlanner::<f64>::new();
        let fwd = planner.plan_fft_forward(n);
        let inv = planner.plan_fft_inverse(n);
        let s = fwd.get_scratch_len().max(inv.get_scratch_len());
        Self {
            n,
            rbuf: vec![0.0; n],
            cbuf: vec![C64::default(); n / 2 + 1],
            scratch: vec![C64::default(); s],
            scale: 1.0 / n as f64,
            fwd,
            inv,
        }
    }

    /// Transform length (real samples).
    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Always false: an FFT has at least two points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Number of spectrum bins, `n / 2 + 1`.
    #[inline]
    pub fn bins(&self) -> usize {
        self.n / 2 + 1
    }

    /// The real work buffer, for callers that fill it themselves before
    /// [`Fft::rfft_buf`].
    #[inline]
    pub fn real_buf_mut(&mut self) -> &mut [f64] {
        &mut self.rbuf
    }

    /// `np.fft.rfft(x, n)`: `x` is zero-padded (or truncated) to `n`.
    pub fn rfft(&mut self, x: &[f64], out: &mut [C64]) {
        let m = x.len().min(self.n);
        self.rbuf[..m].copy_from_slice(&x[..m]);
        self.rbuf[m..].fill(0.0);
        self.rfft_buf(out);
    }

    /// Forward transform of the real work buffer (which it overwrites).
    pub fn rfft_buf(&mut self, out: &mut [C64]) {
        let r = self
            .fwd
            .process_with_scratch(&mut self.rbuf, out, &mut self.scratch);
        debug_assert!(r.is_ok(), "rfft: {r:?}");
    }

    fn inverse_into_rbuf(&mut self) {
        // NumPy ignores these imaginary parts; realfft would flag them.
        self.cbuf[0].im = 0.0;
        if self.n % 2 == 0 {
            let last = self.cbuf.len() - 1;
            self.cbuf[last].im = 0.0;
        }
        let r = self
            .inv
            .process_with_scratch(&mut self.cbuf, &mut self.rbuf, &mut self.scratch);
        debug_assert!(r.is_ok(), "irfft: {r:?}");
    }

    /// `np.fft.irfft(spec, n)` into `out` (length `n`).
    pub fn irfft(&mut self, spec: &[C64], out: &mut [f64]) {
        self.cbuf.copy_from_slice(spec);
        self.inverse_into_rbuf();
        for (o, &v) in out.iter_mut().zip(self.rbuf.iter()) {
            *o = v * self.scale;
        }
    }

    /// `np.fft.irfft(spec, n)[start:start+out.len()]`.
    pub fn irfft_slice(&mut self, spec: &[C64], start: usize, out: &mut [f64]) {
        self.cbuf.copy_from_slice(spec);
        self.inverse_into_rbuf();
        for (o, &v) in out.iter_mut().zip(self.rbuf[start..].iter()) {
            *o = v * self.scale;
        }
    }

    /// `rfft(irfft(spec)[:keep], n)`: the overlap-save gradient constraint.
    pub fn constrain(&mut self, spec: &[C64], keep: usize, out: &mut [C64]) {
        self.cbuf.copy_from_slice(spec);
        self.inverse_into_rbuf();
        let s = self.scale;
        for v in self.rbuf[..keep].iter_mut() {
            *v *= s;
        }
        self.rbuf[keep..].fill(0.0);
        self.rfft_buf(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_numpy_scaling() {
        for n in [8usize, 128, 384, 1050, 2376, 3072] {
            let mut f = Fft::new(n);
            let x: Vec<f64> = (0..n)
                .map(|i| ((i * 37) % 101) as f64 / 50.0 - 1.0)
                .collect();
            let mut spec = vec![C64::default(); f.bins()];
            f.rfft(&x, &mut spec);
            // DC bin is the plain sum (unnormalised forward transform).
            let sum: f64 = x.iter().sum();
            assert!((spec[0].re - sum).abs() < 1e-9);
            let mut y = vec![0.0; n];
            f.irfft(&spec, &mut y);
            for i in 0..n {
                assert!((x[i] - y[i]).abs() < 1e-12, "n={n} i={i}");
            }
        }
    }

    #[test]
    fn constrain_zeroes_the_tail() {
        let n = 64;
        let mut f = Fft::new(n);
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin()).collect();
        let mut spec = vec![C64::default(); f.bins()];
        f.rfft(&x, &mut spec);
        let mut out = vec![C64::default(); f.bins()];
        f.constrain(&spec, 32, &mut out);
        let mut y = vec![0.0; n];
        f.irfft(&out, &mut y);
        for i in 0..32 {
            assert!((y[i] - x[i]).abs() < 1e-12);
        }
        for v in &y[32..] {
            assert!(v.abs() < 1e-12);
        }
    }
}
