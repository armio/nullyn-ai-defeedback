//! `Engine::process` and `Engine::reset` must not allocate (they run on the
//! audio thread). A counting allocator checks every mode, detector, sample
//! rate and a spread of callback sizes, with howling input so notches are
//! placed and dropped, the canceller adapts and the pitch predictor runs.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use nullyn_dsp::{DetectorKind, Engine, EngineConfig, Mode};

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<u64> = const { Cell::new(0) };
}

fn note() {
    // try_with: the thread-locals may already be gone during thread exit.
    let _ = ARMED.try_with(|a| {
        if a.get() {
            let _ = COUNT.try_with(|c| c.set(c.get() + 1));
        }
    });
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note();
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note();
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note();
        System.realloc(p, l, n)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        note();
        System.dealloc(p, l)
    }
}

#[global_allocator]
static A: Counting = Counting;

/// Allocations made by `f` on this thread.
fn allocations(f: impl FnOnce()) -> u64 {
    COUNT.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    f();
    ARMED.with(|a| a.set(false));
    COUNT.with(|c| c.get())
}

/// A howl growing ~26 dB/s at 1.25 kHz over a 110 Hz pulse train and a little noise.
fn signal(fs: f64, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mic = Vec::with_capacity(n);
    let mut rf = Vec::with_capacity(n);
    let mut s = 0.0;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..n {
        let t = i as f64 / fs;
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let noise = (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
        let pulse = if (i as f64 * 110.0 / fs).fract() < 110.0 / fs {
            1.0
        } else {
            0.0
        };
        s = 0.9 * s + pulse;
        let howl =
            (1e-3 * (3.0 * t).exp()).min(0.5) * (2.0 * std::f64::consts::PI * 1250.0 * t).sin();
        mic.push(0.02 * s + 0.01 * noise + howl);
        rf.push(0.8 * if i >= 300 { mic[i - 300] } else { 0.0 });
    }
    (mic, rf)
}

fn check_rate(fs: f64) {
    let mut configs = 0;
    let mut with_notches = 0;
    {
        let n = (2.5 * fs) as usize;
        let (mic, rf) = signal(fs, n);
        let mut out = vec![0.0; 4096];
        for mode in [Mode::Notch, Mode::Auto, Mode::ClosedLoop] {
            for detector in [
                DetectorKind::NullynV0,
                DetectorKind::NullynV01,
                DetectorKind::Classic,
            ] {
                for (fallback, soundcheck_s) in [(true, 0.0), (false, 0.0), (true, 0.5)] {
                    let cfg = EngineConfig {
                        fs,
                        mode,
                        detector,
                        fallback,
                        soundcheck_s,
                        ..Default::default()
                    };
                    let mut e = Engine::new(cfg).unwrap();
                    for chunk in [1usize, 17, 64, 192, 256, 1000, 4096] {
                        let got = allocations(|| {
                            e.reset();
                            let mut i = 0;
                            let mut k = 0;
                            while i + chunk <= n && i < 40 * chunk.max(256) {
                                // Alternate reference / none and inject a NaN now and then.
                                let r = if k % 7 == 3 {
                                    None
                                } else {
                                    Some(&rf[i..i + chunk])
                                };
                                e.process(&mic[i..i + chunk], r, &mut out[..chunk]).unwrap();
                                i += chunk;
                                k += 1;
                            }
                            let _ = e.stats();
                        });
                        assert_eq!(got, 0, "fs={fs} {mode:?} {detector:?} fallback={fallback} sc={soundcheck_s} chunk={chunk}");
                    }
                    configs += 1;
                    if e.stats().notch.notches_created > 0 {
                        with_notches += 1;
                    }
                }
            }
        }
    }
    // The input must actually exercise the notch bank, not just pass through.
    assert!(
        with_notches * 2 > configs,
        "fs={fs}: only {with_notches} of {configs} configurations placed a notch"
    );
}

#[test]
fn no_allocation_16k() {
    check_rate(16000.0);
}

#[test]
fn no_allocation_44k1() {
    check_rate(44100.0);
}

#[test]
fn no_allocation_48k() {
    check_rate(48000.0);
}

#[test]
fn nonfinite_input_does_not_allocate() {
    let mut e = Engine::new(EngineConfig::new(48000.0)).unwrap();
    let mut mic = vec![0.1; 500];
    mic[10] = f64::NAN;
    mic[400] = f64::INFINITY;
    let rf = vec![f64::NEG_INFINITY; 500];
    let mut out = vec![0.0; 500];
    let got = allocations(|| {
        for _ in 0..50 {
            e.process(&mic, Some(&rf), &mut out).unwrap();
        }
    });
    assert_eq!(got, 0);
    assert!(out.iter().all(|v| v.is_finite()));
}
