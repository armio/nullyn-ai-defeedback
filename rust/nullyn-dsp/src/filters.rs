//! Audio-path filters: RBJ peaking EQ and the dynamic IIR notch bank.
//!
//! All audio-path filtering is causal IIR (no look-ahead). The notch bank adds
//! 0 samples of latency; coefficient updates take effect on later samples.
//! Port of `nullyn/filters.py`.

use std::f64::consts::PI;

/// RBJ cookbook peaking EQ biquad as one normalised SOS row
/// `[b0, b1, b2, 1, a1, a2]`.
pub fn peaking_eq_row(f0: f64, gain_db: f64, q: f64, fs: f64) -> [f64; 6] {
    let a = 10f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f0 / fs;
    let al = w0.sin() / (2.0 * q);
    let c = w0.cos();
    let a0 = 1.0 + al / a;
    [
        (1.0 + al * a) / a0,
        (-2.0 * c) / a0,
        (1.0 - al * a) / a0,
        1.0,
        (-2.0 * c) / a0,
        (1.0 - al / a) / a0,
    ]
}

/// Notch-bank settings (the `NotchBank` keyword arguments in Python).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BankConfig {
    pub max_notches: usize,
    pub q: f64,
    pub first_db: f64,
    pub step_db: f64,
    pub min_db: f64,
    pub hold_s: f64,
    pub release_db_per_s: f64,
}

impl Default for BankConfig {
    fn default() -> Self {
        Self {
            max_notches: 24,
            q: 20.0,
            first_db: -6.0,
            step_db: -3.0,
            min_db: -30.0,
            hold_s: 8.0,
            release_db_per_s: 1.5,
        }
    }
}

/// One active notch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Notch {
    /// Centre frequency in Hz.
    pub f: f64,
    /// Gain in dB (negative).
    pub g: f64,
    /// Side-chain time of the last hit, in seconds.
    pub last: f64,
}

/// Dynamic notch bank: the zero-added-latency audio path.
///
/// Rows are preallocated for `max_notches`; `hit` and `tick` never allocate.
pub struct NotchBank {
    pub fs: f64,
    cfg: BankConfig,
    notches: Vec<Notch>,
    zi: Vec<[f64; 2]>,
    sos: Vec<[f64; 6]>,
    dirty_rows: Vec<bool>,
    n_created: u64,
    dirty: bool,
}

impl NotchBank {
    pub fn new(fs: f64, cfg: BankConfig) -> Self {
        let m = cfg.max_notches.max(1);
        let mut bank = Self {
            fs,
            cfg: BankConfig {
                max_notches: m,
                ..cfg
            },
            notches: Vec::with_capacity(m),
            zi: vec![[0.0; 2]; m],
            sos: vec![[0.0; 6]; m],
            dirty_rows: vec![false; m],
            n_created: 0,
            dirty: false,
        };
        bank.reset();
        bank
    }

    pub fn reset(&mut self) {
        self.notches.clear();
        self.zi.iter_mut().for_each(|z| *z = [0.0; 2]);
        self.sos.iter_mut().for_each(|s| *s = [0.0; 6]);
        self.dirty_rows.fill(false);
        self.n_created = 0;
        self.dirty = false;
    }

    pub fn config(&self) -> &BankConfig {
        &self.cfg
    }

    /// Active notches, oldest first.
    pub fn notches(&self) -> &[Notch] {
        &self.notches
    }

    /// Notches created since the last reset.
    pub fn n_created(&self) -> u64 {
        self.n_created
    }

    fn drop_row(&mut self, j: usize) {
        let n = self.notches.len();
        for k in j..n - 1 {
            self.zi[k] = self.zi[k + 1];
            self.sos[k] = self.sos[k + 1];
            self.dirty_rows[k] = self.dirty_rows[k + 1];
        }
        self.zi[n - 1] = [0.0; 2];
        self.sos[n - 1] = [0.0; 6];
        self.dirty_rows[n - 1] = false;
        self.notches.remove(j);
    }

    fn rebuild_dirty(&mut self) {
        let n = self.notches.len();
        for i in 0..n {
            if self.dirty_rows[i] {
                let nt = self.notches[i];
                self.sos[i] = peaking_eq_row(nt.f, nt.g, self.cfg.q, self.fs);
            }
        }
        self.dirty_rows.fill(false);
    }

    /// Deepen the notch near `f`, or create one (dropping the shallowest
    /// when the bank is full).
    pub fn hit(&mut self, f: f64, now: f64, strength: f64) {
        let q = self.cfg.q;
        for (i, n) in self.notches.iter_mut().enumerate() {
            if (n.f - f).abs() < 8.0f64.max(0.6 * n.f / q) {
                n.f = 0.7 * n.f + 0.3 * f;
                n.g = self.cfg.min_db.max(n.g + self.cfg.step_db * strength);
                n.last = now;
                self.dirty_rows[i] = true;
                self.dirty = true;
                return;
            }
        }
        if self.notches.len() >= self.cfg.max_notches {
            let mut j = 0;
            let mut best = self.notches[0].g;
            for (i, n) in self.notches.iter().enumerate() {
                if n.g > best {
                    best = n.g;
                    j = i;
                }
            }
            self.drop_row(j);
        }
        let i = self.notches.len();
        self.notches.push(Notch {
            f,
            g: self.cfg.first_db * 1.0f64.max(strength),
            last: now,
        });
        self.zi[i] = [0.0; 2];
        self.dirty_rows[i] = true;
        self.n_created += 1;
        self.dirty = true;
    }

    /// Release notches not hit for `hold_s`; remove those shallower than -1 dB.
    pub fn tick(&mut self, now: f64, dt: f64) {
        let n = self.notches.len();
        let mut write = 0;
        for j in 0..n {
            let mut ch = self.notches[j];
            if now - ch.last > self.cfg.hold_s {
                ch.g += self.cfg.release_db_per_s * dt;
                self.notches[j] = ch;
                self.dirty_rows[j] = true;
                self.dirty = true;
            }
            if ch.g < -1.0 {
                if write != j {
                    self.notches[write] = ch;
                    self.zi[write] = self.zi[j];
                    self.sos[write] = self.sos[j];
                    self.dirty_rows[write] = self.dirty_rows[j];
                }
                write += 1;
            }
        }
        if write != n {
            self.notches.truncate(write);
            for k in write..n {
                self.zi[k] = [0.0; 2];
                self.sos[k] = [0.0; 6];
                self.dirty_rows[k] = false;
            }
            self.dirty = true;
        }
    }

    /// Filter `input` into `output` (same length) through the active notches.
    pub fn process(&mut self, input: &[f64], output: &mut [f64]) {
        debug_assert_eq!(input.len(), output.len());
        if self.dirty {
            self.rebuild_dirty();
            self.dirty = false;
        }
        let n = self.notches.len();
        if n == 0 {
            output.copy_from_slice(input);
            return;
        }
        // scipy.signal.sosfilt order: per sample, every section in turn (DF2T).
        let sos = &self.sos[..n];
        let zi = &mut self.zi[..n];
        for (o, &x) in output.iter_mut().zip(input.iter()) {
            let mut xc = x;
            for (c, z) in sos.iter().zip(zi.iter_mut()) {
                let y = c[0] * xc + z[0];
                z[0] = c[1] * xc - c[4] * y + z[1];
                z[1] = c[2] * xc - c[5] * y;
                xc = y;
            }
            *o = xc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_gain_is_identity() {
        let r = peaking_eq_row(1000.0, 0.0, 20.0, 48000.0);
        assert!((r[0] - 1.0).abs() < 1e-15);
        assert!((r[1] - r[4]).abs() < 1e-15);
        assert!((r[2] - r[5]).abs() < 1e-15);
    }

    #[test]
    fn notch_cuts_its_frequency() {
        let fs = 16000.0;
        let mut bank = NotchBank::new(fs, BankConfig::default());
        for _ in 0..5 {
            bank.hit(1250.0, 0.0, 1.0);
        }
        assert_eq!(bank.notches().len(), 1);
        assert_eq!(bank.notches()[0].g, -18.0);
        let n = 16000;
        let x: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 1250.0 * i as f64 / fs).sin())
            .collect();
        let mut y = vec![0.0; n];
        bank.process(&x, &mut y);
        let rms = |v: &[f64]| (v.iter().map(|a| a * a).sum::<f64>() / v.len() as f64).sqrt();
        let att = 20.0 * (rms(&y[8000..]) / rms(&x[8000..])).log10();
        assert!((att + 18.0).abs() < 0.5, "attenuation {att}");
    }

    #[test]
    fn full_bank_drops_the_shallowest() {
        let mut bank = NotchBank::new(
            48000.0,
            BankConfig {
                max_notches: 2,
                ..Default::default()
            },
        );
        bank.hit(500.0, 0.0, 1.0);
        bank.hit(500.0, 0.0, 1.0); // -9 dB
        bank.hit(2000.0, 0.0, 1.0); // -6 dB, shallowest
        bank.hit(4000.0, 0.0, 1.0);
        let fs: Vec<f64> = bank.notches().iter().map(|n| n.f).collect();
        assert_eq!(fs, vec![500.0, 4000.0]);
        assert_eq!(bank.n_created(), 3);
    }

    #[test]
    fn release_removes_old_notches() {
        let mut bank = NotchBank::new(48000.0, BankConfig::default());
        bank.hit(1000.0, 0.0, 1.0); // -6 dB
                                    // 1.5 dB/s after an 8 s hold: gone once g >= -1 dB.
        let mut t = 0.0;
        while t < 20.0 {
            t += 0.016;
            bank.tick(t, 0.016);
        }
        assert!(bank.notches().is_empty());
    }
}
