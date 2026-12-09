//! Forward pass of the 17-32-16-1 TinyMLP howl classifier (1,121 parameters).

use crate::features::N_FEATURES;
use crate::weights::MlpWeights;

#[derive(Clone, Copy)]
pub struct TinyMlp {
    w: &'static MlpWeights,
}

impl TinyMlp {
    pub fn new(w: &'static MlpWeights) -> Self {
        Self { w }
    }

    /// The trained decision threshold shipped with the weights.
    pub fn default_threshold(&self) -> f64 {
        self.w.thr
    }

    /// Probability that a candidate with features `x` is howl.
    pub fn predict(&self, x: &[f64; N_FEATURES]) -> f64 {
        let w = self.w;
        let mut h0 = [0.0f64; 17];
        for i in 0..17 {
            h0[i] = (x[i] - w.mu[i]) / w.sd[i];
        }
        let mut h1 = [0.0f64; 32];
        for (o, h) in h1.iter_mut().enumerate() {
            let mut acc = 0.0;
            for i in 0..17 {
                acc += h0[i] * w.w0[i][o];
            }
            *h = (acc + w.b0[o]).max(0.0);
        }
        let mut h2 = [0.0f64; 16];
        for (o, h) in h2.iter_mut().enumerate() {
            let mut acc = 0.0;
            for i in 0..32 {
                acc += h1[i] * w.w1[i][o];
            }
            *h = (acc + w.b1[o]).max(0.0);
        }
        let mut acc = 0.0;
        for i in 0..16 {
            acc += h2[i] * w.w2[i];
        }
        let z = acc + w.b2;
        1.0 / (1.0 + (-z).exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{NULLYN_V0, NULLYN_V0_1};

    #[test]
    fn parameter_count_and_range() {
        assert_eq!(NULLYN_V0.nparams, 17 * 32 + 32 + 32 * 16 + 16 + 16 + 1);
        let m = TinyMlp::new(&NULLYN_V0);
        let p = m.predict(&NULLYN_V0.mu);
        assert!(p > 0.0 && p < 1.0);
        assert_eq!(TinyMlp::new(&NULLYN_V0_1).default_threshold(), 0.9);
    }
}
