# Nullyn AI DSP in Rust

A port of the Python package in `src/nullyn` to Rust, as the real-time core
for native plugins (Audio Unit, CLAP, VST3) and other hosts. Same algorithm and
models; this directory is a library only, not a plugin.

| crate        | what it is                                                                   |
|--------------|------------------------------------------------------------------------------|
| `nullyn-dsp` | the DSP: notch bank, side chain, TinyMLP / classic detectors, closed-loop canceller, streaming engine |
| `nullyn-ffi` | a C ABI over `nullyn-dsp` (`cdylib` / `staticlib`), used by the Python comparison tests |

`nullyn-dsp` modules map onto the Python ones:

| Rust                    | Python                              |
|-------------------------|-------------------------------------|
| `filters.rs`            | `filters.py` (RBJ peaking-EQ notch bank, DF2T cascade) |
| `features.rs`           | `features.py` (`SideChain`, 17 features) |
| `mlp.rs`, `notch.rs`    | `mlp.py`, `notch.py` (`NullynV0`, `ClassicNotch`) |
| `afc.rs`                | `closedloop/afc.py` (`ClosedLoopAFC`) |
| `engine.rs`             | `engine.py` (`NullynEngine`, `fifo_delay_samples`) |
| `weights.rs`            | `data/*.npz`, `data/classic_tuned.json` (generated) |
| `npcompat.rs`, `fft.rs`, `levinson.rs`, `rng.rs` | the NumPy / SciPy pieces the above rely on |

## Build and test

```bash
cd rust
cargo test --workspace                      # unit tests + the allocation check
cargo build --release -p nullyn-ffi         # the C library for the Python tests
cd .. && python -m pytest tests/test_rust_port.py   # Rust against Python
```

Rust 1.77 or newer. The only dependency is `realfft` (and through it `rustfft`).

## Use

```rust
use nullyn_dsp::{Engine, EngineConfig, Mode};

let mut engine = Engine::new(EngineConfig { fs: 48000.0, mode: Mode::Auto, ..Default::default() })?;
let mut out = vec![0.0; mic.len()];
engine.process(&mic, Some(&speaker_ref), &mut out)?;   // closed loop
engine.process(&mic, None, &mut out)?;                 // notch layer only
```

`process` takes any callback length. Lengths that are a multiple of
`engine.block()` (192 samples at 48 kHz, 4 ms) add no delay; other lengths go
through a FIFO, and `engine.fifo_delay_samples(n, true)` says how many samples
it adds. NaN and ±Inf inputs are replaced by 0 and counted in
`stats().nonfinite_samples`.

## Real-time behaviour

- Everything is allocated in `Engine::new`. `process`, `reset` and `stats` do
  not allocate for any callback length: `nullyn-dsp/tests/no_alloc.rs` runs
  every mode, detector, 16 / 44.1 / 48 kHz and callback sizes from 1 to 4096
  under a counting allocator and fails on any allocation.
- No locks, no I/O, no system calls in the audio path.
- Every C ABI function catches panics, so none unwinds into the host.

## Agreement with Python

`tests/test_rust_port.py` runs both implementations on the same input, mostly
inside a closed acoustic loop (the output feeds back to the microphone), which
amplifies any difference:

- notch layer (all three detectors, 16 and 48 kHz): identical output, bit for
  bit, on the machine tested; side-chain features agree to ~1e-13;
- closed-loop canceller (tracking on and off, path change half-way, pitched
  source, 16 / 44.1 / 48 kHz, odd callback sizes through the FIFO): output
  agrees to ≤ 5e-13 relative after 12 s, with identical notch counts,
  path-change counts, fast-filter block counts and γ.

Bit-exact agreement is not possible for the canceller: the FFT libraries
(pocketfft vs rustfft) and a few NumPy SIMD / BLAS summation orders differ.
The tests use tolerances 1e-12 (notch) and 1e-9 (canceller) relative to the
signal peak and check the discrete outcomes exactly. Changing one threshold in
the canceller (e.g. the pitch-predictor gate 0.2 → 0.21) fails nine of them.

Known differences, all deliberate:

- Sound-check probe noise comes from xoshiro256++ (Box–Muller), not NumPy's
  PCG64 + ziggurat, so probe samples differ; the identification result is
  tested to be equivalent (ERLE within 3 dB of Python's).
- Configuration is validated: an unknown mode or detector, a non-positive
  `fs` or `block_ms`, or a negative sound-check time is an error. Python
  accepts some of these silently (for example `mode="closeloop"` runs the
  notch layer only).
- `stats()` always includes the notch counters, also with `fallback` off.
- Levinson–Durbin uses the package's own recursion (as its numba kernel), not
  `scipy.linalg.solve_toeplitz`; the two agree to ~1e-16 per frame.

## Performance

Per-block compute time of `process`, from `scripts/bench_latency.py`
(seeded closed acoustic loop; 8 s × 4 scenarios; only `process` timed). The
Rust row goes through ctypes, so it includes the Python-side call overhead.
Intel Xeon @ 2.3 GHz, 4 vCPU, Python 3.13, NumPy 2.5:

| config               | budget | Python median / p99 | Rust median / p99 |
|----------------------|-------:|--------------------:|------------------:|
| 48 kHz closed loop   | 4.0 ms | 0.776 / 2.291 ms    | 0.275 / 0.524 ms  |
| 16 kHz closed loop   | 4.0 ms | 0.280 / 0.957 ms    | 0.077 / 0.198 ms  |
| 48 kHz notch only    | 4.0 ms | 0.030 / 0.738 ms    | 0.017 / 0.128 ms  |

Pure Rust, no FFI (`cargo run --release --example bench`): 48 kHz closed loop
median 0.20 ms, p99 0.39 ms (about 5% of one core); notch only 0.003 ms median.

```bash
python scripts/bench_latency.py --engine rust --json bench-rs.json
python scripts/compare_bench.py bench-py.json bench-rs.json
```

## C ABI

`nullyn-ffi/src/lib.rs`: `nullyn_config_default`, `nullyn_engine_new / free /
process / reset / block / stats / fifo_delay`, `nullyn_fifo_delay_samples`,
plus `nullyn_peaking_eq` and `nullyn_sidechain_*` for comparing internals.
Status codes: 0 ok, -1 null pointer, -2 invalid argument, -3 caught panic.
`tests/_nullyn_rs.py` is a ctypes wrapper with the `NullynEngine` interface.

## Model weights

`nullyn-dsp/src/weights.rs` is generated from `src/nullyn/data`:

```bash
python rust/tools/export_weights.py          # regenerate
python rust/tools/export_weights.py --check  # CI: fail if stale
```
