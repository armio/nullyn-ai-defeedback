//! C ABI for `nullyn-dsp`.
//!
//! Used by the Python comparison tests (`tests/_nullyn_rs.py`, through
//! ctypes) and usable from C or C++ hosts. Every function catches panics, so
//! none unwinds across the FFI boundary. Status codes:
//!
//! | code | meaning                                        |
//! |------|------------------------------------------------|
//! | 0    | success                                        |
//! | -1   | a required pointer was null                    |
//! | -2   | invalid argument (bad config, length mismatch) |
//! | -3   | internal error (a caught panic)                |
//!
//! Handles are not thread-safe: use each from one thread at a time.

#![allow(clippy::missing_safety_doc)]

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use nullyn_dsp::{
    fifo_delay_samples, Candidate, DetectorKind, Engine, EngineConfig, Mode, SideChain,
};

pub const NULLYN_OK: i32 = 0;
pub const NULLYN_ERR_NULL: i32 = -1;
pub const NULLYN_ERR_INVALID: i32 = -2;
pub const NULLYN_ERR_PANIC: i32 = -3;

/// Engine settings. `mode`: 0 auto, 1 notch, 2 closed loop. `detector`:
/// 0 Nullyn AI v0, 1 Nullyn AI v0.1, 2 classic. Booleans are 0 / 1.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NullynConfig {
    pub fs: f64,
    pub mode: i32,
    pub detector: i32,
    pub soundcheck_s: f64,
    pub block_ms: f64,
    pub tracking: i32,
    pub fallback: i32,
    pub probe_seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NullynStats {
    pub closed_loop: i32,
    pub has_afc: i32,
    pub notches_created: u64,
    pub notches_active: u64,
    pub depth_sum_db: f64,
    pub gamma: f64,
    pub use_fast: i32,
    pub tracking: i32,
    pub change_timer: u64,
    pub n_path_changes: u64,
    pub n_fast_blocks: u64,
    pub n_blocks: u64,
    pub frac_fast: f64,
    pub nonfinite_samples: u64,
}

pub struct NullynEngine(Engine);
pub struct NullynSideChain(SideChain);

fn guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

fn to_config(c: &NullynConfig) -> Option<EngineConfig> {
    let mode = match c.mode {
        0 => Mode::Auto,
        1 => Mode::Notch,
        2 => Mode::ClosedLoop,
        _ => return None,
    };
    let detector = match c.detector {
        0 => DetectorKind::NullynV0,
        1 => DetectorKind::NullynV01,
        2 => DetectorKind::Classic,
        _ => return None,
    };
    let mut cfg = EngineConfig {
        fs: c.fs,
        mode,
        detector,
        soundcheck_s: c.soundcheck_s,
        block_ms: c.block_ms,
        fallback: c.fallback != 0,
        ..Default::default()
    };
    cfg.afc.tracking = c.tracking != 0;
    cfg.afc.probe_seed = c.probe_seed;
    Some(cfg)
}

/// The Python defaults: 48 kHz, auto mode, Nullyn AI v0, 4 ms blocks,
/// tracking and fallback on, no sound check.
#[no_mangle]
pub extern "C" fn nullyn_config_default() -> NullynConfig {
    let d = EngineConfig::default();
    NullynConfig {
        fs: d.fs,
        mode: 0,
        detector: 0,
        soundcheck_s: d.soundcheck_s,
        block_ms: d.block_ms,
        tracking: d.afc.tracking as i32,
        fallback: d.fallback as i32,
        probe_seed: d.afc.probe_seed,
    }
}

/// A new engine, or null if `cfg` is null or invalid. Free it with
/// [`nullyn_engine_free`].
#[no_mangle]
pub unsafe extern "C" fn nullyn_engine_new(cfg: *const NullynConfig) -> *mut NullynEngine {
    if cfg.is_null() {
        return std::ptr::null_mut();
    }
    let c = *cfg;
    guard(std::ptr::null_mut(), || {
        match to_config(&c).map(Engine::new) {
            Some(Ok(e)) => Box::into_raw(Box::new(NullynEngine(e))),
            _ => std::ptr::null_mut(),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn nullyn_engine_free(e: *mut NullynEngine) {
    if !e.is_null() {
        guard((), || drop(Box::from_raw(e)));
    }
}

/// Process `n` samples of `mic` (and `reference`, which may be null) into
/// `out`. `out` may not overlap the inputs.
#[no_mangle]
pub unsafe extern "C" fn nullyn_engine_process(
    e: *mut NullynEngine,
    mic: *const f64,
    reference: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    if e.is_null() || ((mic.is_null() || out.is_null()) && n > 0) {
        return NULLYN_ERR_NULL;
    }
    if n == 0 {
        return NULLYN_OK;
    }
    guard(NULLYN_ERR_PANIC, || {
        let eng = &mut (*e).0;
        let mic = slice::from_raw_parts(mic, n);
        let r = if reference.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(reference, n))
        };
        let out = slice::from_raw_parts_mut(out, n);
        match eng.process(mic, r, out) {
            Ok(()) => NULLYN_OK,
            Err(_) => NULLYN_ERR_INVALID,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn nullyn_engine_reset(e: *mut NullynEngine) -> i32 {
    if e.is_null() {
        return NULLYN_ERR_NULL;
    }
    guard(NULLYN_ERR_PANIC, || {
        (*e).0.reset();
        NULLYN_OK
    })
}

/// Canceller block length in samples (0 for a null handle).
#[no_mangle]
pub unsafe extern "C" fn nullyn_engine_block(e: *const NullynEngine) -> usize {
    if e.is_null() {
        return 0;
    }
    guard(0, || (*e).0.block())
}

#[no_mangle]
pub unsafe extern "C" fn nullyn_engine_stats(e: *const NullynEngine, out: *mut NullynStats) -> i32 {
    if e.is_null() || out.is_null() {
        return NULLYN_ERR_NULL;
    }
    guard(NULLYN_ERR_PANIC, || {
        let s = (*e).0.stats();
        let mut o = NullynStats {
            closed_loop: s.closed_loop as i32,
            has_afc: s.afc.is_some() as i32,
            notches_created: s.notch.notches_created,
            notches_active: s.notch.notches_active as u64,
            depth_sum_db: s.notch.depth_sum_db,
            nonfinite_samples: s.nonfinite_samples,
            gamma: 1.0,
            ..Default::default()
        };
        if let Some(a) = s.afc {
            o.gamma = a.gamma;
            o.use_fast = a.use_fast as i32;
            o.tracking = a.tracking as i32;
            o.change_timer = a.change_timer;
            o.n_path_changes = a.n_path_changes;
            o.n_fast_blocks = a.n_fast_blocks;
            o.n_blocks = a.n_blocks;
            o.frac_fast = a.frac_fast;
        }
        *out = o;
        NULLYN_OK
    })
}

/// Added delay for callbacks of `n` samples (see `Engine::fifo_delay_samples`).
#[no_mangle]
pub unsafe extern "C" fn nullyn_engine_fifo_delay(
    e: *const NullynEngine,
    n: usize,
    with_reference: i32,
) -> usize {
    if e.is_null() || n == 0 {
        return 0;
    }
    guard(0, || (*e).0.fifo_delay_samples(n, with_reference != 0))
}

/// FIFO delay for callbacks of `n` with blocks of `block`; -1 if either is 0.
#[no_mangle]
pub extern "C" fn nullyn_fifo_delay_samples(n: usize, block: usize) -> i64 {
    guard(-1, || match fifo_delay_samples(n, block) {
        Ok(d) => d as i64,
        Err(_) => -1,
    })
}

/// RBJ peaking-EQ biquad `[b0, b1, b2, 1, a1, a2]` (normalised) into `out[6]`.
#[no_mangle]
pub unsafe extern "C" fn nullyn_peaking_eq(
    f0: f64,
    gain_db: f64,
    q: f64,
    fs: f64,
    out: *mut f64,
) -> i32 {
    if out.is_null() {
        return NULLYN_ERR_NULL;
    }
    guard(NULLYN_ERR_PANIC, || {
        let row = nullyn_dsp::filters::peaking_eq_row(f0, gain_db, q, fs);
        slice::from_raw_parts_mut(out, 6).copy_from_slice(&row);
        NULLYN_OK
    })
}

/// A side-chain analyser (for comparing features), or null.
#[no_mangle]
pub extern "C" fn nullyn_sidechain_new(fs: f64) -> *mut NullynSideChain {
    if !(fs.is_finite() && fs >= 1000.0) {
        return std::ptr::null_mut();
    }
    guard(std::ptr::null_mut(), || {
        Box::into_raw(Box::new(NullynSideChain(SideChain::new(fs))))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nullyn_sidechain_free(s: *mut NullynSideChain) {
    if !s.is_null() {
        guard((), || drop(Box::from_raw(s)));
    }
}

/// Analysis hop in samples (0 for a null handle).
#[no_mangle]
pub unsafe extern "C" fn nullyn_sidechain_hop(s: *const NullynSideChain) -> usize {
    if s.is_null() {
        return 0;
    }
    guard(0, || (*s).0.hop)
}

/// Push samples; returns how many frames completed (negative on error).
/// After a push, [`nullyn_sidechain_candidates`] reads the last frame's.
#[no_mangle]
pub unsafe extern "C" fn nullyn_sidechain_push(
    s: *mut NullynSideChain,
    x: *const f64,
    n: usize,
) -> i64 {
    if s.is_null() || (x.is_null() && n > 0) {
        return NULLYN_ERR_NULL as i64;
    }
    if n == 0 {
        return 0;
    }
    guard(NULLYN_ERR_PANIC as i64, || {
        let mut frames = 0i64;
        (*s).0.push(slice::from_raw_parts(x, n), |_| frames += 1);
        frames
    })
}

/// Copy the last frame's candidates (at most `max`): bin index into `k`,
/// frequency into `f`, and 17 features each into `x` (row-major). Returns the
/// number copied, or a negative status.
#[no_mangle]
pub unsafe extern "C" fn nullyn_sidechain_candidates(
    s: *const NullynSideChain,
    k: *mut i64,
    f: *mut f64,
    x: *mut f64,
    max: usize,
) -> i64 {
    if s.is_null() || ((k.is_null() || f.is_null() || x.is_null()) && max > 0) {
        return NULLYN_ERR_NULL as i64;
    }
    guard(NULLYN_ERR_PANIC as i64, || {
        let cands: &[Candidate] = (*s).0.candidates();
        let n = cands.len().min(max);
        if n == 0 {
            return 0;
        }
        let nf = nullyn_dsp::features::N_FEATURES;
        let ks = slice::from_raw_parts_mut(k, n);
        let fs = slice::from_raw_parts_mut(f, n);
        let xs = slice::from_raw_parts_mut(x, n * nf);
        for (i, c) in cands[..n].iter().enumerate() {
            ks[i] = c.k as i64;
            fs[i] = c.f;
            xs[i * nf..(i + 1) * nf].copy_from_slice(&c.x);
        }
        n as i64
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_through_the_c_abi() {
        unsafe {
            let mut c = nullyn_config_default();
            c.fs = 16000.0;
            c.mode = 2;
            let e = nullyn_engine_new(&c);
            assert!(!e.is_null());
            let b = nullyn_engine_block(e);
            assert_eq!(b, 64);
            let mic = vec![0.01; b];
            let mut out = vec![0.0; b];
            assert_eq!(
                nullyn_engine_process(e, mic.as_ptr(), std::ptr::null(), out.as_mut_ptr(), b),
                0
            );
            let mut s = NullynStats::default();
            assert_eq!(nullyn_engine_stats(e, &mut s), 0);
            assert_eq!(s.has_afc, 1);
            assert_eq!(s.n_blocks, 1);
            nullyn_engine_free(e);

            c.mode = 7;
            assert!(nullyn_engine_new(&c).is_null());
            assert_eq!(nullyn_fifo_delay_samples(128, 176), 160);
            assert_eq!(nullyn_fifo_delay_samples(0, 176), -1);
            // Huge callback sizes neither overflow nor loop for long.
            assert!(nullyn_fifo_delay_samples(usize::MAX / 4, 192) >= 0);
        }
    }
}
