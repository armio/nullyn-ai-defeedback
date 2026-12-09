//! Notch-layer processors: the Nullyn AI v0 detector and the classic one.
//!
//! The audio path is the causal IIR notch bank (no look-ahead). Decisions come
//! from the side chain, with a reaction time of about one analysis window.
//! Port of `nullyn/notch.py`.

use crate::features::{Candidate, SideChain, NCAND};
use crate::filters::{BankConfig, NotchBank};
use crate::mlp::TinyMlp;
use crate::npcompat::round_half_even;
use crate::weights::{CLASSIC_TUNED, NULLYN_V0, NULLYN_V0_1};

/// Which howl detector steers the notch bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetectorKind {
    /// Nullyn AI v0: TinyMLP on 17 features (the default, kept model).
    NullynV0,
    /// Nullyn AI v0.1: the retrained variant that was not adopted.
    NullynV01,
    /// Classic rule-based detector (PNPR, PHPR, PAPR, IPMP).
    Classic,
}

impl DetectorKind {
    /// Parse the names the Python package accepts.
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "nullyn_v0" | "v0" => Some(Self::NullynV0),
            "nullyn_v0.1" | "v0.1" | "nullyn_v0_1" => Some(Self::NullynV01),
            "classic" | "classic_notch" => Some(Self::Classic),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::NullynV0 => "nullyn_v0",
            Self::NullynV01 => "nullyn_v0.1",
            Self::Classic => "classic_notch",
        }
    }
}

/// Notch-layer counters, as in the Python `stats()` dict.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NotchStats {
    pub notches_created: u64,
    pub notches_active: usize,
    /// Sum of the active notch depths in dB (positive).
    pub depth_sum_db: f64,
}

enum Rule {
    Classic { th: [f64; 4] },
    Mlp { model: TinyMlp },
}

/// Peaks flagged in consecutive frames, keyed by `round(f / 10 Hz)`.
#[derive(Clone, Copy, Default)]
struct Persist {
    keys: [i64; NCAND],
    counts: [i64; NCAND],
    len: usize,
}

impl Persist {
    fn get(&self, key: i64) -> i64 {
        for i in 0..self.len {
            if self.keys[i] == key {
                return self.counts[i];
            }
        }
        0
    }

    fn set(&mut self, key: i64, c: i64) {
        for i in 0..self.len {
            if self.keys[i] == key {
                self.counts[i] = c;
                return;
            }
        }
        self.keys[self.len] = key;
        self.counts[self.len] = c;
        self.len += 1;
    }
}

/// Detector + notch bank.
pub struct NotchSuppressor {
    pub fs: f64,
    kind: DetectorKind,
    bank: NotchBank,
    sc: SideChain,
    now: f64,
    persist: Persist,
    rule: Rule,
    thr: Option<f64>,
    need: i64,
}

impl NotchSuppressor {
    pub fn new(kind: DetectorKind, fs: f64, bank: BankConfig) -> Self {
        let (rule, thr, need) = match kind {
            DetectorKind::Classic => (
                Rule::Classic {
                    th: [
                        CLASSIC_TUNED.pnpr,
                        CLASSIC_TUNED.phpr,
                        CLASSIC_TUNED.papr,
                        0.6,
                    ],
                },
                None,
                CLASSIC_TUNED.need,
            ),
            DetectorKind::NullynV0 | DetectorKind::NullynV01 => {
                let w = if kind == DetectorKind::NullynV0 {
                    &NULLYN_V0
                } else {
                    &NULLYN_V0_1
                };
                let model = TinyMlp::new(w);
                (Rule::Mlp { model }, Some(model.default_threshold()), 2)
            }
        };
        let mut s = Self {
            fs,
            kind,
            bank: NotchBank::new(fs, bank),
            sc: SideChain::new(fs),
            now: 0.0,
            persist: Persist::default(),
            rule,
            thr,
            need,
        };
        s.reset();
        s
    }

    pub fn kind(&self) -> DetectorKind {
        self.kind
    }

    pub fn reset(&mut self) {
        self.bank.reset();
        self.sc.reset();
        self.now = 0.0;
        self.persist = Persist::default();
    }

    pub fn bank(&self) -> &NotchBank {
        &self.bank
    }

    pub fn side_chain(&self) -> &SideChain {
        &self.sc
    }

    /// Detector threshold (`None` for the classic detector, which has none).
    pub fn thr(&self) -> Option<f64> {
        self.thr
    }

    /// Set the TinyMLP threshold; ignored by the classic detector.
    pub fn set_thr(&mut self, thr: f64) {
        if self.thr.is_some() {
            self.thr = Some(thr);
        }
    }

    /// Consecutive flagged frames needed before a notch is placed.
    pub fn need(&self) -> i64 {
        self.need
    }

    pub fn set_need(&mut self, need: i64) {
        self.need = need;
    }

    pub fn stats(&self) -> NotchStats {
        let mut depth = 0.0;
        for n in self.bank.notches() {
            depth += -n.g;
        }
        NotchStats {
            notches_created: self.bank.n_created(),
            notches_active: self.bank.notches().len(),
            depth_sum_db: depth,
        }
    }

    /// Filter `input` into `output` and update notches as frames complete.
    ///
    /// The input is split at hop boundaries, so a coefficient update takes
    /// effect on later samples of the same call (as with block-wise calls).
    pub fn process(&mut self, input: &[f64], output: &mut [f64]) {
        debug_assert_eq!(input.len(), output.len());
        let mut i = 0;
        while i < input.len() {
            let until = self.sc.hop - self.sc.pending();
            let n = (input.len() - i).min(until);
            self.consume(&input[i..i + n], &mut output[i..i + n]);
            i += n;
        }
    }

    fn consume(&mut self, chunk: &[f64], out: &mut [f64]) {
        self.bank.process(chunk, out);
        if self.sc.push_partial(chunk) {
            let dt = self.sc.hop as f64 / self.sc.fs;
            self.now += dt;
            self.bank.tick(self.now, dt);
            let mut cands = [Candidate::default(); NCAND];
            let n = self.sc.candidates().len();
            cands[..n].copy_from_slice(self.sc.candidates());
            let mut flagged = [0.0f64; NCAND];
            let nf = self.decide(&cands[..n], &mut flagged);
            for &f in &flagged[..nf] {
                self.bank.hit(f, self.now, 1.0);
            }
        }
    }

    /// Frequencies to notch this frame (strength is always 1.0).
    fn decide(&mut self, cands: &[Candidate], out: &mut [f64; NCAND]) -> usize {
        let mut fl = [0.0f64; NCAND];
        let mut nfl = 0;
        match &self.rule {
            Rule::Classic { th } => {
                let [pn, ph, pa, ip] = *th;
                for c in cands {
                    if c.x[1] >= pn && c.x[2] >= ph && c.x[0] >= pa && c.x[4] >= ip {
                        fl[nfl] = c.f;
                        nfl += 1;
                    }
                }
            }
            Rule::Mlp { model } => {
                let thr = self.thr.unwrap_or(0.5);
                for c in cands {
                    if model.predict(&c.x) >= thr {
                        fl[nfl] = c.f;
                        nfl += 1;
                    }
                }
            }
        }
        self.persistent(&fl[..nfl], out)
    }

    fn persistent(&mut self, flagged: &[f64], out: &mut [f64; NCAND]) -> usize {
        let mut new = Persist::default();
        let mut n = 0;
        for &f in flagged {
            let key = round_half_even(f / 10.0) as i64;
            let c = 1 + self
                .persist
                .get(key - 1)
                .max(self.persist.get(key))
                .max(self.persist.get(key + 1));
            new.set(key, c);
            if c >= self.need {
                out[n] = f;
                n += 1;
            }
        }
        self.persist = new;
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_names() {
        assert_eq!(
            DetectorKind::parse("nullyn_v0"),
            Some(DetectorKind::NullynV0)
        );
        assert_eq!(DetectorKind::parse("V0.1"), Some(DetectorKind::NullynV01));
        assert_eq!(DetectorKind::parse("classic"), Some(DetectorKind::Classic));
        assert_eq!(DetectorKind::parse("bogus"), None);
    }

    #[test]
    fn notches_a_growing_tone() {
        let fs = 16000.0;
        for kind in [DetectorKind::NullynV0, DetectorKind::Classic] {
            let mut ns = NotchSuppressor::new(kind, fs, BankConfig::default());
            let n = 3 * 16000;
            let mut g = crate::rng::Rng::new(3);
            let x: Vec<f64> = (0..n)
                .map(|i| {
                    let t = i as f64 / fs;
                    0.02 * g.standard_normal()
                        + 0.3 * (t / 1.5).min(1.0) * (2.0 * std::f64::consts::PI * 1250.0 * t).sin()
                })
                .collect();
            let mut y = vec![0.0; n];
            for (xi, yi) in x.chunks(64).zip(y.chunks_mut(64)) {
                ns.process(xi, yi);
            }
            let st = ns.stats();
            assert!(st.notches_created >= 1, "{kind:?}: {st:?}");
            assert!(ns
                .bank()
                .notches()
                .iter()
                .any(|nt| (nt.f - 1250.0).abs() < 20.0));
        }
    }
}
