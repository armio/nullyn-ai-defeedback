//! Per-block compute time of `Engine::process`, in pure Rust (no FFI).
//!
//! `cargo run --release --example bench [seconds]`
//!
//! A closed loop like `scripts/bench_latency.py` (speech-like source, a room
//! response of ~120 ms, gain 4 dB over the loop's stable limit, the speaker
//! soft-clipped), but simpler and with its own seeded noise, so the numbers
//! are comparable in size, not sample for sample. Only `process` is timed.

use std::time::Instant;

use nullyn_dsp::{DetectorKind, Engine, EngineConfig, Mode};

struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

fn room_ir(fs: f64, delay_ms: f64, rng: &mut Noise) -> Vec<f64> {
    let n = (0.12 * fs) as usize;
    let d = (delay_ms * 1e-3 * fs) as usize;
    let decay = (-6.9 / (0.5 * fs)).exp(); // rt60 0.5 s
    let mut h = vec![0.0; n];
    let mut g = 1.0;
    for v in h.iter_mut().skip(d) {
        *v = g * rng.next();
        g *= decay;
    }
    h[d] = 1.0;
    // Scale so the loop gain peaks around 0.6 (just below howl) before the
    // speaker gain below pushes it over.
    let e: f64 = h.iter().map(|v| v * v).sum::<f64>().sqrt();
    h.iter_mut().for_each(|v| *v *= 0.6 / e);
    h
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn run(fs: f64, mode: Mode, seconds: f64) {
    let cfg = EngineConfig {
        fs,
        mode,
        detector: DetectorKind::NullynV0,
        ..Default::default()
    };
    let mut eng = Engine::new(cfg).unwrap();
    let b = eng.block();
    let n = (seconds * fs) as usize / b * b;
    let mut rng = Noise(0x2026_1126);
    let h = room_ir(fs, 12.0, &mut rng);
    let k = 10f64.powf(4.0 / 20.0) / 0.6;
    let mut lp = 0.0;
    let src: Vec<f64> = (0..n)
        .map(|i| {
            lp = 0.95 * lp + 0.05 * rng.next();
            let env = if ((i as f64 / fs) * 4.0).fract() < 0.6 {
                1.0
            } else {
                0.05
            };
            0.3 * lp * env
        })
        .collect();
    let mut spk = vec![0.0; n];
    let mut out = vec![0.0; b];
    let mut times = Vec::with_capacity(n / b);
    let zeros = vec![0.0; b];
    for i in (0..n).step_by(b) {
        let mut mic = [0.0f64; 4096];
        for (j, v) in mic[..b].iter_mut().enumerate() {
            let t = i + j;
            let mut acc = 0.0;
            for (m, hv) in h.iter().enumerate().take(t + 1) {
                if *hv != 0.0 {
                    acc += hv * spk[t - m];
                }
            }
            *v = src[t] + acc;
        }
        let r = if mode == Mode::Notch {
            None
        } else if i >= b {
            Some(&spk[i - b..i])
        } else {
            Some(&zeros[..])
        };
        let t0 = Instant::now();
        eng.process(&mic[..b], r, &mut out).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        for j in 0..b {
            spk[i + j] = 4.0 * (k * out[j] / 4.0).tanh();
        }
    }
    let warm = (0.5 * fs) as usize / b;
    let mut t = times[warm..].to_vec();
    t.sort_by(|a, b| a.total_cmp(b));
    let budget = 1e3 * b as f64 / fs;
    let s = eng.stats();
    println!(
        "{:<10} {:>6} {:>4} {:>7.3} {:>7.4} {:>7.4} {:>7.4} {:>7.4} {:>6.1}% {:>8} {:>6}",
        match mode {
            Mode::Notch => "notch",
            _ => "closedloop",
        },
        fs,
        b,
        budget,
        percentile(&t, 0.5),
        percentile(&t, 0.95),
        percentile(&t, 0.99),
        t[t.len() - 1],
        100.0 * percentile(&t, 0.5) / budget,
        s.notch.notches_created,
        s.afc.map(|a| a.n_path_changes).unwrap_or(0),
    );
}

fn main() {
    let seconds: f64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(10.0);
    println!("# {seconds} s per configuration; times in ms per block (Engine::process only)");
    println!(
        "{:<10} {:>6} {:>4} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>6}",
        "mode", "fs", "B", "budget", "median", "p95", "p99", "max", "load", "notches", "paths"
    );
    for (fs, mode) in [
        (48000.0, Mode::ClosedLoop),
        (44100.0, Mode::ClosedLoop),
        (16000.0, Mode::ClosedLoop),
        (48000.0, Mode::Notch),
    ] {
        run(fs, mode, seconds);
    }
}
