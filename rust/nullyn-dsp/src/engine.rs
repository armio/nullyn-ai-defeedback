//! Streaming engine: `process(mic, Some(reference), out)`.
//!
//! Port of `nullyn/engine.py` (`NullynEngine`). The closed-loop canceller
//! runs on fixed blocks of [`Engine::block`] samples. A callback whose length
//! is a multiple of the block is processed in place with no added delay;
//! other lengths go through a small FIFO that pads the start of the output
//! with zeros (see [`fifo_delay_samples`]). Notch-only processing accepts any
//! length with no added delay.
//!
//! [`Engine::process`] does not allocate, for any callback length: the FIFO
//! never holds more than one block, and notch-only input is sanitised through
//! a fixed scratch buffer.

use core::fmt;

use crate::afc::{AfcParams, AfcStats, ClosedLoopAfc};
use crate::filters::BankConfig;
use crate::notch::{DetectorKind, NotchStats, NotchSuppressor};
use crate::{block_size, DEFAULT_BLOCK_MS};

/// Chunk size for sanitising notch-only input (the notch layer gives the same
/// output for any split of its input).
const NOTCH_CHUNK: usize = 256;

/// Processing mode, as in the Python engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Closed loop when a reference is supplied, notch only otherwise. Once a
    /// reference has been seen the canceller keeps running (zeros stand in
    /// for a missing reference).
    Auto,
    /// The notch layer only; references are ignored.
    Notch,
    /// Always the closed-loop canceller; a missing reference counts as zeros.
    ClosedLoop,
}

impl Mode {
    /// Parse `auto`, `notch` or `closedloop` (also `closed_loop`).
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Mode::Auto),
            "notch" => Some(Mode::Notch),
            "closedloop" | "closed_loop" | "closed-loop" => Some(Mode::ClosedLoop),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Notch => "notch",
            Mode::ClosedLoop => "closedloop",
        }
    }
}

/// Engine settings (the `NullynEngine` constructor arguments).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineConfig {
    pub fs: f64,
    pub mode: Mode,
    pub detector: DetectorKind,
    /// Seconds of sound-check probe after a reset (closed loop only).
    pub soundcheck_s: f64,
    pub block_ms: f64,
    /// Run the notch layer after the canceller.
    pub fallback: bool,
    pub bank: BankConfig,
    pub afc: AfcParams,
}

impl EngineConfig {
    pub fn new(fs: f64) -> Self {
        Self {
            fs,
            ..Default::default()
        }
    }
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            fs: 48000.0,
            mode: Mode::Auto,
            detector: DetectorKind::NullynV0,
            soundcheck_s: 0.0,
            block_ms: DEFAULT_BLOCK_MS,
            fallback: true,
            bank: BankConfig::default(),
            afc: AfcParams::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    /// A configuration value is out of range; the message names it.
    InvalidConfig(&'static str),
    /// `reference` or `out` does not have the length of `mic`.
    LengthMismatch { mic: usize, other: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidConfig(m) => write!(f, "invalid configuration: {m}"),
            Error::LengthMismatch { mic, other } => {
                write!(
                    f,
                    "buffer length {other} does not match the mic block length {mic}"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

/// Engine counters (the Python `stats()` dict).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    /// Whether the canceller is in the audio path (`mode` in Python:
    /// `closedloop` or `notch`).
    pub closed_loop: bool,
    pub notch: NotchStats,
    /// Canceller counters, when the engine has a canceller.
    pub afc: Option<AfcStats>,
    pub nonfinite_samples: u64,
}

/// Block-based streaming processor for the Nullyn AI algorithm.
pub struct Engine {
    cfg: EngineConfig,
    block: usize,
    notch: NotchSuppressor,
    afc: Option<ClosedLoopAfc>,
    in_m: Vec<f64>,
    in_r: Vec<f64>,
    in_n: usize,
    blk_m: Vec<f64>,
    blk_r: Vec<f64>,
    y: Vec<f64>,
    have_ref: bool,
    out_buf: Vec<f64>,
    out_n: usize,
    nonfinite: u64,
    scratch: [f64; NOTCH_CHUNK],
}

fn check_finite_pos(v: f64, what: &'static str) -> Result<(), Error> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidConfig(what))
    }
}

#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn count_nonfinite(x: &[f64]) -> u64 {
    x.iter().filter(|v| !v.is_finite()).count() as u64
}

impl Engine {
    pub fn new(cfg: EngineConfig) -> Result<Self, Error> {
        check_finite_pos(cfg.fs, "fs must be a positive finite number")?;
        check_finite_pos(cfg.block_ms, "block_ms must be a positive finite number")?;
        if !(cfg.soundcheck_s.is_finite() && cfg.soundcheck_s >= 0.0) {
            return Err(Error::InvalidConfig("soundcheck_s must be finite and >= 0"));
        }
        let b = &cfg.bank;
        if b.max_notches == 0 {
            return Err(Error::InvalidConfig("max_notches must be at least 1"));
        }
        check_finite_pos(b.q, "q must be a positive finite number")?;
        let a = &cfg.afc;
        if a.p == 0 || a.lpc_order == 0 || a.lpc_every == 0 {
            return Err(Error::InvalidConfig(
                "P, lpc_order and lpc_every must be at least 1",
            ));
        }
        // Frames must fit the block (and the 2-sample minimum of the side chain).
        let block = block_size(cfg.fs, cfg.block_ms);
        if cfg.fs < 1000.0 {
            return Err(Error::InvalidConfig("fs must be at least 1000 Hz"));
        }
        let notch = NotchSuppressor::new(cfg.detector, cfg.fs, cfg.bank);
        let afc = match cfg.mode {
            Mode::Notch => None,
            Mode::Auto | Mode::ClosedLoop => {
                let (thr0, need0) = if cfg.fallback {
                    (notch.thr(), Some(notch.need()))
                } else {
                    (None, None)
                };
                Some(ClosedLoopAfc::new(
                    cfg.fs,
                    cfg.block_ms,
                    cfg.soundcheck_s,
                    cfg.afc,
                    thr0,
                    need0,
                ))
            }
        };
        let block = afc.as_ref().map(|a| a.b).unwrap_or(block);
        let mut e = Self {
            cfg,
            block,
            notch,
            afc,
            in_m: vec![0.0; block],
            in_r: vec![0.0; block],
            in_n: 0,
            blk_m: vec![0.0; block],
            blk_r: vec![0.0; block],
            y: vec![0.0; block],
            have_ref: false,
            out_buf: vec![0.0; (4 * block).max(1024)],
            out_n: 0,
            nonfinite: 0,
            scratch: [0.0; NOTCH_CHUNK],
        };
        e.reset();
        Ok(e)
    }

    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    /// Canceller block length in samples (4 ms by default).
    pub fn block(&self) -> usize {
        self.block
    }

    pub fn has_canceller(&self) -> bool {
        self.afc.is_some()
    }

    /// Clear every filter, FIFO and counter, and restart the sound check.
    pub fn reset(&mut self) {
        self.notch.reset();
        if let Some(afc) = self.afc.as_mut() {
            let inner = if self.cfg.fallback {
                Some(&mut self.notch)
            } else {
                None
            };
            afc.reset(inner);
        }
        self.in_m.fill(0.0);
        self.in_r.fill(0.0);
        self.in_n = 0;
        self.have_ref = false;
        self.out_n = 0;
        self.nonfinite = 0;
    }

    pub fn stats(&self) -> Stats {
        Stats {
            closed_loop: self.afc.is_some() && (self.have_ref || self.cfg.mode == Mode::ClosedLoop),
            notch: self.notch.stats(),
            afc: self.afc.as_ref().map(|a| a.stats()),
            nonfinite_samples: self.nonfinite,
        }
    }

    pub fn notch(&self) -> &NotchSuppressor {
        &self.notch
    }

    /// Added delay in samples for callbacks of `n` samples (0 is best).
    /// Notch-only processing never buffers.
    pub fn fifo_delay_samples(&self, n: usize, with_reference: bool) -> usize {
        if self.afc.is_none() || !(with_reference || self.cfg.mode == Mode::ClosedLoop) {
            return 0;
        }
        fifo_delay_samples(n, self.block).unwrap_or(0)
    }

    /// Process one callback. `out` must have the length of `mic`, and so
    /// must `reference` when the canceller uses it. NaN and ±Inf input
    /// samples are replaced by 0 and counted in [`Stats::nonfinite_samples`].
    pub fn process(
        &mut self,
        mic: &[f64],
        reference: Option<&[f64]>,
        out: &mut [f64],
    ) -> Result<(), Error> {
        let n = mic.len();
        if out.len() != n {
            return Err(Error::LengthMismatch {
                mic: n,
                other: out.len(),
            });
        }
        let use_afc = self.afc.is_some()
            && (self.cfg.mode == Mode::ClosedLoop
                || (self.cfg.mode == Mode::Auto && reference.is_some())
                || self.have_ref);
        if !use_afc {
            self.nonfinite += count_nonfinite(mic);
            self.process_notch(mic, out);
            return Ok(());
        }
        if let Some(r) = reference {
            if r.len() != n {
                return Err(Error::LengthMismatch {
                    mic: n,
                    other: r.len(),
                });
            }
        }
        self.nonfinite += count_nonfinite(mic);
        if let Some(r) = reference {
            self.nonfinite += count_nonfinite(r);
            self.have_ref = true;
        }

        let b = self.block;
        let produced = b * ((self.in_n + n) / b);
        if self.out_n + produced < n {
            let n_zeros = n - self.out_n - produced;
            out[..n_zeros].fill(0.0);
            let on = self.out_n;
            out[n_zeros..n_zeros + on].copy_from_slice(&self.out_buf[..on]);
            self.out_n = 0;
            self.drain(mic, reference, out, n_zeros + on);
            return Ok(());
        }
        let mut pos = 0;
        if self.out_n > 0 {
            let take = self.out_n.min(n);
            out[..take].copy_from_slice(&self.out_buf[..take]);
            if take < self.out_n {
                self.out_buf.copy_within(take..self.out_n, 0);
                self.out_n -= take;
            } else {
                self.out_n = 0;
            }
            pos = take;
        }
        self.drain(mic, reference, out, pos);
        Ok(())
    }

    fn process_notch(&mut self, mic: &[f64], out: &mut [f64]) {
        let mut i = 0;
        while i < mic.len() {
            let m = (mic.len() - i).min(NOTCH_CHUNK);
            for (d, &v) in self.scratch[..m].iter_mut().zip(&mic[i..i + m]) {
                *d = finite_or_zero(v);
            }
            self.notch.process(&self.scratch[..m], &mut out[i..i + m]);
            i += m;
        }
    }

    /// Run one canceller block from `blk_m` / `blk_r` and write its output.
    fn run_block(&mut self, out: &mut [f64], pos: usize) -> usize {
        let b = self.block;
        let afc = self.afc.as_mut().expect("canceller present");
        let inner = if self.cfg.fallback {
            Some(&mut self.notch)
        } else {
            None
        };
        let room = out.len() - pos;
        if room >= b {
            afc.process(&self.blk_m, inner, &mut out[pos..pos + b]);
            afc.push_ref(&self.blk_r);
            return pos + b;
        }
        afc.process(&self.blk_m, inner, &mut self.y);
        afc.push_ref(&self.blk_r);
        out[pos..].copy_from_slice(&self.y[..room]);
        let rest = b - room;
        let need = self.out_n + rest;
        if need > self.out_buf.len() {
            // Not reached: the FIFO holds less than one block (see module docs).
            self.out_buf.resize(need.max(2 * self.out_buf.len()), 0.0);
        }
        self.out_buf[self.out_n..need].copy_from_slice(&self.y[room..]);
        self.out_n = need;
        out.len()
    }

    fn fill_block(dst: &mut [f64], src: &[f64]) {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = finite_or_zero(v);
        }
    }

    /// Append mic/ref to the leftover input and process every full block.
    fn drain(&mut self, mic: &[f64], reference: Option<&[f64]>, out: &mut [f64], mut pos: usize) {
        let b = self.block;
        let n = mic.len();
        let mut i = 0;
        if self.in_n > 0 {
            let need = b - self.in_n;
            let k = self.in_n;
            if n < need {
                Self::fill_block(&mut self.in_m[k..k + n], mic);
                match reference {
                    Some(r) => Self::fill_block(&mut self.in_r[k..k + n], r),
                    None => self.in_r[k..k + n].fill(0.0),
                }
                self.in_n += n;
                return;
            }
            self.blk_m[..k].copy_from_slice(&self.in_m[..k]);
            Self::fill_block(&mut self.blk_m[k..], &mic[..need]);
            self.blk_r[..k].copy_from_slice(&self.in_r[..k]);
            match reference {
                Some(r) => Self::fill_block(&mut self.blk_r[k..], &r[..need]),
                None => self.blk_r[k..].fill(0.0),
            }
            pos = self.run_block(out, pos);
            self.in_n = 0;
            i = need;
        }
        while i + b <= n {
            Self::fill_block(&mut self.blk_m, &mic[i..i + b]);
            match reference {
                Some(r) => Self::fill_block(&mut self.blk_r, &r[i..i + b]),
                None => self.blk_r.fill(0.0),
            }
            pos = self.run_block(out, pos);
            i += b;
        }
        let rem = n - i;
        if rem > 0 {
            Self::fill_block(&mut self.in_m[..rem], &mic[i..]);
            match reference {
                Some(r) => Self::fill_block(&mut self.in_r[..rem], &r[i..]),
                None => self.in_r[..rem].fill(0.0),
            }
            self.in_n = rem;
        }
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Samples of delay the closed-loop FIFO adds for callbacks of `n` samples
/// with canceller blocks of `block`. Exact for [`Engine::process`].
pub fn fifo_delay_samples(n: usize, block: usize) -> Result<usize, Error> {
    if n == 0 || block == 0 {
        return Err(Error::InvalidConfig("n and block must be positive"));
    }
    let (n64, b64) = (n as u64, block as u64);
    // The pattern repeats every lcm(n, block) samples, i.e. every
    // block / gcd calls; two periods settle it (as in Python).
    let calls = 2 * (b64 / gcd(n64, b64)) + 2;
    let (mut pending, mut ready, mut zeros) = (0u64, 0u64, 0u64);
    for _ in 0..calls {
        pending += n64;
        let k = pending / b64;
        pending -= k * b64;
        ready += k * b64;
        if ready < n64 {
            zeros += n64 - ready;
            ready = 0;
        } else {
            ready -= n64;
        }
    }
    Ok(zeros as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_names() {
        assert_eq!(Mode::parse("closedloop"), Some(Mode::ClosedLoop));
        assert_eq!(Mode::parse(" Auto "), Some(Mode::Auto));
        assert_eq!(Mode::parse("closeloop"), None);
    }

    #[test]
    fn fifo_delay_matches_simulation() {
        assert_eq!(fifo_delay_samples(192, 192).unwrap(), 0);
        assert_eq!(fifo_delay_samples(384, 192).unwrap(), 0);
        assert_eq!(fifo_delay_samples(128, 176).unwrap(), 160);
        assert_eq!(fifo_delay_samples(256, 176).unwrap(), 160);
        assert!(fifo_delay_samples(0, 192).is_err());
    }

    #[test]
    fn rejects_bad_config() {
        assert!(Engine::new(EngineConfig {
            fs: 0.0,
            ..Default::default()
        })
        .is_err());
        assert!(Engine::new(EngineConfig {
            fs: f64::NAN,
            ..Default::default()
        })
        .is_err());
        assert!(Engine::new(EngineConfig {
            soundcheck_s: -1.0,
            ..Default::default()
        })
        .is_err());
    }

    #[test]
    fn length_mismatch_is_an_error() {
        let mut e = Engine::new(EngineConfig::new(16000.0)).unwrap();
        let mic = [0.0; 64];
        let mut out = [0.0; 63];
        assert!(e.process(&mic, None, &mut out).is_err());
        let mut out = [0.0; 64];
        assert!(e.process(&mic, Some(&[0.0; 32]), &mut out).is_err());
    }

    /// Mixed callback sizes give the block-aligned output delayed by exactly
    /// the FIFO delay.
    #[test]
    fn fifo_output_is_delayed_block_output() {
        let fs = 16000.0;
        let cfg = EngineConfig {
            fs,
            mode: Mode::ClosedLoop,
            ..Default::default()
        };
        let mut g = crate::rng::Rng::new(3);
        let total = 192 * 60;
        let mic: Vec<f64> = (0..total).map(|_| 0.1 * g.standard_normal()).collect();
        let rf: Vec<f64> = (0..total).map(|_| 0.1 * g.standard_normal()).collect();

        let mut a = Engine::new(cfg).unwrap();
        let b = a.block();
        let mut want = vec![0.0; total];
        for i in (0..total).step_by(b) {
            a.process(&mic[i..i + b], Some(&rf[i..i + b]), &mut want[i..i + b])
                .unwrap();
        }

        let n = 48;
        let d = fifo_delay_samples(n, b).unwrap();
        let mut e = Engine::new(cfg).unwrap();
        let mut got = vec![0.0; total];
        for i in (0..total).step_by(n) {
            e.process(&mic[i..i + n], Some(&rf[i..i + n]), &mut got[i..i + n])
                .unwrap();
        }
        assert!(got[..d].iter().all(|v| *v == 0.0));
        assert_eq!(&got[d..], &want[..total - d]);
    }

    #[test]
    fn nonfinite_input_is_zeroed_and_counted() {
        for mode in [Mode::Notch, Mode::ClosedLoop] {
            let mut e = Engine::new(EngineConfig {
                fs: 16000.0,
                mode,
                ..Default::default()
            })
            .unwrap();
            let b = e.block();
            let mut mic = vec![0.01; b];
            mic[3] = f64::NAN;
            mic[7] = f64::INFINITY;
            let mut rf = vec![0.0; b];
            rf[0] = f64::NEG_INFINITY;
            let mut out = vec![0.0; b];
            for _ in 0..20 {
                e.process(&mic, Some(&rf), &mut out).unwrap();
                assert!(out.iter().all(|v| v.is_finite()));
            }
            let want = if mode == Mode::Notch { 40 } else { 60 };
            assert_eq!(e.stats().nonfinite_samples, want);
        }
    }
}
