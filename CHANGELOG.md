# Changelog

All notable changes to the Nullyn AI package are documented here.
Version numbers follow [pyproject.toml](pyproject.toml): patch bumps for
fixes, minor bumps for features.

## Unreleased

Rust port of the DSP (`rust/`), the real-time core for native plugins. The Python package is unchanged.

- `rust/nullyn-dsp`: notch bank, side chain, TinyMLP v0 / v0.1 and classic detectors, the closed-loop canceller (tracking, pitch predictor, sound check) and the streaming engine with its FIFO and non-finite guard. `rust/nullyn-ffi`: a C ABI over it.
- Agreement with Python (`tests/test_rust_port.py`, 27 cases, skipped unless the library is built): notch-layer output identical; canceller output within 5e-13 relative after 12 s of closed-loop feedback with a path change, with identical notch, path-change and fast-filter counts. Sound-check probe noise uses a different generator; the identification result is checked instead.
- `Engine::process` never allocates (checked under a counting allocator for every mode, detector, 16 / 44.1 / 48 kHz and callback sizes 1–4096).
- Speed (`scripts/bench_latency.py --engine rust`, new option): 48 kHz closed loop median 0.78 → 0.28 ms, p99 2.29 → 0.52 ms per 4 ms block, on the same machine.
- CI: a `rust` job runs rustfmt, clippy, a Rust 1.77 build, `cargo test` and the comparison tests. `rust/tools/export_weights.py --check` keeps the Rust copy of the weights in sync.

## 0.4.12 — 2026-12-09

Real-time callback robustness and input validation (issue #71). Engine DSP is unchanged; audio output is bit-identical.

- `RtCallback` no longer raises inside the audio callback when PortAudio delivers more frames than the stream `blocksize` (before: `ValueError: could not broadcast input array from shape (150,) into shape (64,)`, which aborts the stream). The preallocated buffers grow once to the larger size; the steady-state path is still allocation-free.
- Channel numbers are 1-based. `RtCallback` now raises `ValueError` for a channel below 1 or a `blocksize` below 1, and `nullyn rt` exits with a clear message for `--mic-channel`, `--ref-channel` or `--output-channel` below 1 before opening any device. Before, channel 0 became index -1 and silently used the last channel.
- New `tests/test_rt_callback.py` (17 cases): channel routing, short and oversize frames (oversize output checked bit-exact against the engine), xrun counters, timing-ring wrap order, CLI channel validation, and `nullyn process --ref` including the sample-rate mismatch error. Line coverage: `rt.py` 62% → 90%, `cli.py` 67% → 74%, package 84% → 86%.

## 0.4.11 — 2026-12-08

Engine ignores NaN and infinite input samples instead of being poisoned by them (issue #69). Output for finite input is unchanged.

- Before: one NaN in a mic block, or one Inf in a reference block, left every later block NaN in `closedloop` and `auto` modes (300 of 300 following blocks in a 48 kHz, 400-block repro); `notch` mode emitted one bad block and recovered.
- Now `NullynEngine.process` replaces non-finite mic/ref samples with 0.0 on a copy (the caller's array is never changed) and counts them in `stats()["nonfinite_samples"]` (cleared by `reset()`). Output stays finite in all three modes.
- Cost with finite input: one `isfinite().all()` per input array, 0.71–0.73 µs at 64 or 192 samples. Paired in-process A/B on the closed-loop engine (seed 20261126): no measurable change in median, p95 or p99 (differences within run-to-run noise). The finite path returns the input untouched, so output is bit-identical.
- New `tests/test_nonfinite_input.py` (9 cases). README streaming-API example notes the behaviour. CONTRIBUTING.md no longer points at the removed README Real-time table (stale since #48). `ClosedLoopAFC.process` called directly is not guarded; the engine is the supported entry point.

## 0.4.10 — 2026-11-30

Remove the pending real-room test log table from the README (issue #47). Documentation only.

- Removed the README subsection **Results → Real-time**: its heading, the "Pending: Krish's room tests" line, the instruction to fill the table, and the placeholder table (Date (CT) … Notes, with one "pending" row). **Performance and complexity** stays.
- The `scripts/record_session.py` how-to (command and session keys) now lives in **v1 laptop setup**. The links that pointed at the removed section were updated: the `#real-time` link in Performance and complexity, the "Real-time results table" sentence, and the Room test issue template's description.

## 0.4.9 — 2026-11-30

README section on performance and complexity (issue #26). Documentation only.

- New README section **Performance and complexity**: a final benchmark of 0.4.8 against v0.2.0, run alternately in the same session (30 Nov 2026, shared Linux box, seed 20261126). 48 kHz closed loop: median 0.686–0.728 → 0.554–0.565 ms, p95 2.659–2.839 → 1.415–1.436 ms, p99 3.078–3.213 → 1.679–1.854 ms, transient allocation 799.2 → 413.8 KiB. 16 kHz closed loop: p95 1.489–1.596 → 0.825–0.865 ms. Notch only at 48 kHz: median 0.076–0.079 → 0.027 ms.
- Per-stage time and space table for the current code, with measured stage shares and persistent memory (3.89 MB at 48 kHz, 1.31 MB at 16 kHz). Also records which optimisations were not adopted because they failed the quality gate, and what is not measured (real-hardware PortAudio latency, ASIO/CoreAudio, analog round trip, laptop GC/priority flags, real rooms).
- `docs/performance.md` status and progress log updated. Raw data in `docs/perf/issue-26/`.

## 0.4.8 — 2026-11-29

Per-instance constants instead of per-call rebuilds (issue #25). No change in behaviour.

- `ClosedLoopAFC` computes the LPC lag window once in `__init__`, caches `10 ** (erle_drop_db / 10)` and `10 ** (prefer_slow_db / 10)` per value (recomputed if the attribute changes), and builds the zero-padded `[0…0, e]` and `[prev, m]` FFT inputs in preallocated 2B buffers instead of `np.concatenate`. `SideChain.analyze` writes the peak mask and fractional offsets straight into the history rows instead of allocating and copying them.
- Measured gain is within the box's noise. Interleaved at 48 kHz (4 pairs): `push_ref` 19.14–21.35 → 19.72–20.52 µs, `_update_lpc` 152.26–172.64 → 148.24–160.29 µs. Stage profiler (single runs): `afc.lpc+ltp` 0.319 → 0.289 ms/call, `sidechain.analyze` 0.449 → 0.421 ms/call. End to end, 48 kHz closed-loop p95/p99 1.535–1.592 / 1.978–2.002 ms → 1.454–1.486 / 1.809–1.848 ms, interleaved with 0.4.7; allocation peak unchanged at 413.8 KiB.
- Bit-exact: engine output over 1.5 s at 16 and 48 kHz (sound-check, tracking, notch fallback) is identical to 0.4.7 on the development box; a committed fingerprint pins it (atol 1e-9 for other machines). Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.7 — 2026-11-29

Continuous integration with a latency regression check (issue #23). No change in the package.

- New GitHub Actions workflow `.github/workflows/ci.yml` on every pull request and on pushes to main: `pytest` (Python 3.12, without numba), and on pull requests `bench_latency.py --quick` for the base branch and the head on the same runner. The JSON results are uploaded as the `bench-latency` artifact.
- New `scripts/compare_bench.py`: fails a configuration only if its median is more than 25% above the base **and** at least 0.010 ms slower; p95/p99 are reported, not enforced. Tests in `tests/test_compare_bench.py`. The audio quality gate stays local (it needs the private research workspace).

## 0.4.6 — 2026-11-29

Prewhitening FIR as a sparse cascade at long pitch lags (issue #22). No intended change in behaviour.

- With the LTP on, `A_f = A ⊛ (1 − b·z^−T)` was applied as one dense convolution of up to 977 taps. When `T ≥ 500` samples, `_fir` now applies the 17-tap LPC FIR and then `r[n] − b·r[n−T]`. Shorter lags keep the dense path, because the cascade was measured slower there (0.75× at T = 120, 0.88× at T = 400 at 48 kHz; slower at every lag at 16 kHz, where lags stop at 320).
- In-place `_fir` micro-benchmark at 48 kHz (8 interleaved pairs, seed 22): T = 500 10.37 → 8.42 µs (1.23×), T = 600 11.57 → 8.96 µs (1.29×), T = 800 14.21 → 9.90 µs (1.44×), T = 960 12.57 → 11.34 µs (1.11×); T ≤ 499 unchanged (0.99–1.00×, same code). Max difference 8.9e-16. Stage profiler, `afc.lpc+ltp` 0.384 → 0.326 ms/call and `push_ref` 0.038 → 0.037 ms (single runs, noisy). End to end, 48 kHz closed-loop p95/p99 is within the box's noise: 1.453–1.510 / 1.814–1.858 ms → 1.422–1.751 / 1.665–2.204 ms, interleaved with 0.4.5.
- A unit test pins the cascade to the dense FIR within 1e-12 on output and filter weights over 1.5 s of periodic input at 48 kHz (cascade used) and 16 kHz (not used). Quality gate on all 575 held-out steady scenarios (SIMULATED, 16 kHz, so the dense path): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.5 — 2026-11-28

Engine and side-chain buffers without per-call concatenation (issue #20). No change in behaviour.

- When the callback is one AFC block and the FIFOs are empty, `NullynEngine.process` calls the canceller directly instead of concatenating input and output FIFOs. Otherwise leftover input is packed in preallocated B-sample buffers and leftover output is packed in a fixed buffer that grows only if a call needs more. `NotchSuppressor.process` writes hop chunks into a preallocated output array instead of `np.concatenate`.
- `SideChain.push` writes into a circular window of length `nfft` and assembles the FFT input only when a frame is due, instead of concatenating `buf` and `x` and copying the 3,072-sample window on every call.
- Isolated engine FIFO (dummy AFC, 8 interleaved pairs): at N = B = 192, 2.47–2.66 µs (median 2.55) → 0.45–0.51 µs (median 0.48), 5.32×; tracemalloc peak 7.1 KiB → 0.1 KiB. At N = 128 the ring path is not a speed-up (median 2.33 → 2.54 µs) but peak allocation fell 8.6 KiB → 1.4 KiB. `SideChain.push` of 192 samples at 48 kHz: wall time within noise (median 80.25 → 80.03 µs); tracemalloc peak 181.3 KiB → 131.6 KiB.
- End to end, 48 kHz closed-loop p95/p99 is within the box's noise: 1.296–1.354 / 1.452–1.536 ms → 1.364–1.396 / 1.577–1.691 ms, interleaved with 0.4.4. The benchmark's transient peak stayed at 414 KiB (the canceller still dominates that tracer).
- A unit test pins the new engine, side-chain and notch paths to the previous concatenate implementations within 1e-12, including mixed callback sizes. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.4 — 2026-11-28

Faster side-chain neighbour search (issue #19). No change in behaviour.

- `SideChain.analyze` computed a 1-bin neighbour-or and neighbour-max with six `np.roll` calls on the 1,537-bin history arrays. It now uses padded slices into preallocated buffers, which is exactly `src | roll(src, 1) | roll(src, -1)` (and the same for `maximum`).
- Interleaved micro-benchmark of `analyze` with `_features` stubbed (2 s of the equivalence-test signal, 125 frames, 8 pairs): at 48 kHz, 151.76–169.49 µs (median 153.53) → 106.91–113.02 µs (median 109.95), 1.40×; at 16 kHz, 122.99–139.55 µs (median 128.27) → 78.80–111.10 µs (median 84.12), 1.52×. In the stage profiler (with features), `sidechain.analyze` went from 0.526 to 0.454 ms/call (0.132 → 0.113 ms/block). End to end, 48 kHz closed-loop p95/p99 is within the box's noise: 1.400–1.692 / 1.589–2.144 ms → 1.516–1.650 / 1.779–2.084 ms, interleaved with 0.4.3. Peak transient allocation stayed at 414 KiB.
- `scipy.fft.rfft` and `X.real**2 + X.imag**2` were measured and not adopted. `scipy.fft` official-failed (0 flips; howling-run LSD up to 0.76 dB, 1 run > 0.5 dB; non-howling max |ΔLSD| 4.85e-13). The power formula official-passed (max howling-run LSD 0.417 dB) but moved 7 howling runs by more than 1e-6 dB, so the spectrum stays `np.fft.rfft` and `np.abs(X)**2`.
- A unit test pins candidates and features to the previous `analyze` within 1e-9. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.3 — 2026-11-28

Faster LTP pitch search at 48 kHz (issue #18). No intentional change in behaviour.

- The lag search used `np.correlate(seg, cur, "valid")` (768 × 841 at 48 kHz). It now uses `scipy.fft` with a precomputed `next_fast_len` size (2376) at 48 kHz, and keeps `np.correlate` at 16 kHz, where the FFT path was measured slower (0.32×).
- Interleaved micro-benchmark of the search itself at 48 kHz (seed 18, 8 pairs): `np.correlate` 53.94–60.07 µs (median 56.74) → 43.00–59.96 µs (median 45.46), 1.25×, max abs difference 6.4e-14. End to end, 48 kHz closed-loop p95/p99 is within the box's noise: 1.504–1.543 / 1.768–1.976 ms → 1.571–1.604 / 1.865–1.974 ms, interleaved with 0.4.2. The combined `lpc+ltp` stage in the profiler was also within noise.
- A unit test pins the 48 kHz path to `np.correlate` within 1e-12 and checks that the chosen lag matches; the 16 kHz path stays bit-exact. Quality gate on all 575 held-out steady scenarios (SIMULATED, 16 kHz, so the `np.correlate` path): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.2 — 2026-11-28

Real-time callback hygiene (issue #17). No change in DSP behaviour.

- The `nullyn rt` callback now copies each float32 input column into a preallocated float64 buffer (`np.copyto`) instead of `astype` on a strided view, writes the output channel in place, and records callback times in a fixed-size ring (trailing 4096 blocks) instead of an unbounded Python list.
- Optional `--gc-freeze` freezes the Python GC after a warm-up block, and `--priority` asks for `nice -10`. Both are laptop hints, not required for correct audio. GC on/off/freeze was previously measured as no gain on the shared box (median 0.765 / p99 3.45 ms vs off 0.779 / 3.99 and freeze 0.813 / 3.87).
- With a dummy engine (so only the wrapper is measured), tracemalloc peak over 200 callbacks of 192 samples went from 3500 bytes to 308 bytes. Wrapper wall time on this box was 7.29 µs → 12.13 µs; that is not a claimed speed-up. End to end, 48 kHz closed-loop p95/p99 is within the box's noise: 1.594–1.611 / 1.870–1.902 ms → 1.583–1.627 / 1.931–2.076 ms, interleaved with 0.4.1. The engine's own allocations are unchanged (peak 414 KiB) and are out of scope for this issue.
- Bit-exact: a unit test pins the new callback's output to the previous `astype` path. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.1 — 2026-11-28

Notch bank bookkeeping without per-hit allocations (issue #14). No change in behaviour.

- `NotchBank` preallocates `max_notches` rows for `sos` and `zi` and keeps a running active count. `hit` and `tick` update those buffers in place (no `np.vstack` / `np.delete`), and `process` rebuilds only the rows whose frequency or gain changed, with a vectorised RBJ coefficient routine.
- At 48 kHz, `NotchBank.process` went from 0.033–0.034 ms to 0.024 ms per block in the stage profiler. End to end, 48 kHz closed-loop p95/p99 is within the box's noise in this session: 1.279–1.294 / 1.447–1.485 ms → 1.238–1.278 / 1.342–1.467 ms, interleaved with 0.4.0. Peak transient allocation in the benchmark stayed at 414 KiB (the canceller still dominates that tracer).
- Bit-exact: a new test drives the preallocated bank and the previous vstack/delete bank with the same hit/tick/process sequence, including evictions and releases, and checks output, state and coefficients for exact equality. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.0 — 2026-11-28

Optional numba backend for the notch biquad cascade (issue #13). No change in behaviour when the extra is installed.

- New optional extra: `pip install nullyn[fast]` (numba). `nullyn._accel` uses a compiled DF2T biquad cascade in place of `scipy.signal.sosfilt` when numba is present, and falls back to SciPy when it is not. The kernels are compiled at engine (and canceller / notch-bank) construction so the first audio callback does not pay JIT time (`cache=True`, no `fastmath`).
- At 48 kHz, `NotchBank.process` went from 0.078–0.080 ms to 0.032–0.034 ms per block (about 2.4×). Micro-benchmarks on a 192-sample block: 19.23 → 3.37 µs at 4 notches (5.70×), 20.89 → 7.88 µs at 12 (2.65×), 25.62 → 13.23 µs at 24 (1.94×). End to end, 48 kHz closed-loop p95 1.325–1.333 → 1.266–1.275 ms, p99 1.469–1.647 → 1.394–1.424 ms, interleaved with 0.3.3 in the same session.
- A numba Levinson-Durbin kernel is included and tested (15.22 → 0.83 µs, typical frames within ~2e-16 of `solve_toeplitz`) but is not used in `_update_lpc`. Replacing SciPy's solver moved LSD on already-howling quality-gate runs by up to 7.5 dB (0 howl flips; non-howling runs stayed within 3.5e-10 dB). The audio path keeps `solve_toeplitz` so the gate stays bit-exact.
- Bit-exact: new tests pin the cascade to `scipy.signal.sosfilt` (exact equality) and the Levinson kernel to `solve_toeplitz` (≤ 1e-12), and check that construction warms the kernels up. Quality gate on all 575 held-out steady scenarios (SIMULATED), with numba enabled: 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.3.3 — 2026-11-27

Cheaper canceller update (issue #11). No change in behaviour.

- The NLMS normaliser `Σ_p Xp` and `conj(X)` are computed once per block and shared by the slow and fast filters, instead of once per filter. The update writes into persistent scratch buffers and updates `W` in place (`rfft(n=2B)` zero-pads instead of concatenating zeros).
- At 48 kHz the update went from 0.217–0.239 ms to 0.167–0.171 ms per filter call, and the mean block from 0.971–1.034 ms to 0.847–0.870 ms (stage profiler). The peak transient allocation per block went from 799 KiB to 414 KiB at 48 kHz and from 270 KiB to 141 KiB at 16 kHz. End to end, p95/p99 is within the box's noise in this session: 48 kHz closed-loop p95 1.64–1.76 → 1.62–1.79 ms.
- Bit-exact: a new test checks the update against the 0.3.2 code. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.3.2 — 2026-11-26

Canceller history without per-block shifts (issue #10). No change in behaviour.

- The partition histories `X`, `Xw`, `Xp` and `Xp0` are now sliding (P, K) windows over buffers of 2P rows. A new block writes one row (O(K)) instead of shifting all P rows (O(P·K)), and the window is copied to the upper half once every P blocks. `self.X` etc. are still contiguous (P, K) arrays, so the filter and update code is unchanged.
- `push_ref` went from 0.068 ms to 0.038 ms per block at 48 kHz (1.8×, about −30 µs per block). End to end this is within the box's noise: 48 kHz closed-loop median 0.699–0.729 → 0.661–0.727 ms, p95 1.52–1.61 → 1.45–1.63 ms.
- Bit-exact: a new test checks the windows against the old shift register over 4P+3 blocks, including the sound-check phase. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.3.1 — 2026-11-26

Faster side-chain features (issue #9). No change in behaviour.

- `SideChain._features` fits its two level slopes in closed form instead of with `np.polyfit`, reads the 8-frame history with one fancy-indexed slice instead of Python list comprehensions, and uses a small exact `np.std` replacement. Per candidate it went from 0.151 ms to 0.050 ms (3.0×), and the whole side-chain frame from 0.944 ms to 0.457 ms at 48 kHz.
- Benchmark (same seed, interleaved with 0.3.0): 48 kHz closed-loop p95 2.04–2.13 ms → 1.52–1.61 ms, p99 2.39–2.47 ms → 1.76–1.84 ms; 16 kHz p95 1.454 → 0.918 ms; notch-only 48 kHz p95 1.153 → 0.581 ms.
- Features match the old code to within 4e-14 (only the two slopes differ at all). Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.3.0 — 2026-11-26

Real-time CLI defaults that add no engine delay (issue #8). Minor bump: the `nullyn rt` default changes.

- With a reference channel, `nullyn rt` and `scripts/record_session.py` now default the callback block to the engine's 4 ms block (192 samples at 48 kHz) instead of 128. At 48 kHz a 128-sample callback made the engine FIFO add **128 samples (2.67 ms)** of delay; the default now adds **0**. Notch-only keeps 128.
- New `--latency` option (default `low`; `high` or seconds also work). It is passed to PortAudio, which defaulted to `high` before. The real-world effect depends on the driver and was not measured on hardware.
- The CLI prints the engine FIFO delay and warns when a `--blocksize` is not a multiple of the engine block. New `NullynEngine.fifo_delay_samples(n)` and `nullyn.engine.fifo_delay_samples(n, block)`.
- No DSP change: quality gate on all 575 held-out steady scenarios (SIMULATED) is identical to 0.2.1 (0 howl flips, 0 dB LSD change).

## 0.2.2 — 2026-11-26

Tagline update (GitHub issue #28).

- README now leads with the tagline “More gain. No feedback pain.”
- Package description in `pyproject.toml` includes the tagline. No algorithm or API changes.

## 0.2.1 — 2026-11-26

Faster LPC update in the closed-loop canceller (issue #7). No change in behaviour.

- `ClosedLoopAFC._update_lpc` now computes only the 17 autocorrelation lags it uses instead of all 6,143 (`np.correlate(..., "full")`): O(N_w·p) instead of O(N_w²). The autocorrelation step is 52× faster at 48 kHz, and the whole LPC/LTP update went from 1.02 ms to 0.27 ms per call.
- 48 kHz closed-loop benchmark (same seed, same box, interleaved runs): p95 per block 2.96–3.16 ms → 2.26–2.35 ms, p99 3.43–3.63 ms → 2.49–2.82 ms, blocks over the 4 ms budget 32–48 → 3–14 of 7,500. Median unchanged (~0.77 ms).
- Bit-exact: the quality gate on all 575 held-out steady scenarios (2,875 runs, SIMULATED) shows 0 howl flips, 0 dB LSD change and an identical output fingerprint (RMS and sampled values) on every run.

## Unreleased — performance tooling (issue #6)

No change to the `nullyn` package; tooling and docs only, so no version bump.

- `scripts/bench_latency.py`: seeded closed-loop latency benchmark at 48 kHz and 16 kHz (median, p95, p99, max, jitter, deadline misses, GC, transient allocation peak).
- `scripts/profile_hotspots.py`: per-stage timers and a cProfile mode.
- `scripts/quality_gate.py`: replays the SIMULATED held-out steady protocol with the package canceller and compares howl flags, LSD and output against a baseline. On v0.2.0 it reproduces the published counts exactly (331 / 1,725 matched runs, 4 / 690 static, 327 / 1,035 walking).
- `docs/performance.md`: per-block pipeline, time and space complexity per stage, and the v0.2.0 latency baseline. Tracking issue #27 lists the 20 performance steps in order.

## 0.2.0 — 2026-11-26

Closed-loop tracking for a moving microphone (GitHub issue #1).

- The canceller now runs a slow/accurate filter beside a faster one, detects a path change from a drop in ERLE, raises the fast step size, and backs off (plus a more aggressive notch fallback) when a stale prediction would make the residual louder than the mic. `tracking=False` restores the v0.1 canceller.
- SIMULATED, same 575 held-out scenarios, gains, and seeds as `summary.json` (07:46 CT). New closed-loop run 15:11 CT, America/Chicago. Walking howl fell from 37.6% to 31.6% (327 / 1,035 runs) but is still just above the classic notch's 30.7%. Static howl stayed at 0.6% (4 / 690; was 0.7%) with the same +15.5 dB headroom at ≤50% risk. Walking headroom rose from +2.5 dB to +3.0 dB. Overall matched howl fell from 22.8% to 19.2%; overall headroom rose from +4.0 dB to +6.0 dB.
- Per-block CPU at 48 kHz / 192 is still inside the 4.000 ms median budget (0.684–0.694 ms median, about 17% load, vs 0.356–0.394 ms in 0.1.0). The two-filter path is the reason for the increase. p95 on this shared VM can still meet or exceed the budget.
- README charts regenerated from the new closed-loop numbers (labelled SIMULATED, 15:11 CT) and the new CPU timings.

## 0.1.0 — 2026-11-26

Initial public release, maintained by Krish Moodbidri.

- Installable `nullyn` package with a streaming `process(mic_block, ref_block=None)` API, offline and real-time CLIs, a synthetic feedback demo, and tests.
- Notch layer steered by Nullyn AI v0 or a classic detector; optional closed-loop canceller in `nullyn.closedloop`.
- Algorithm paper in `paper/`.
- Released under the MIT License.
- README result charts of the simulated closed-loop steady protocol (`summary.json`, 07:46 CT, 26 Nov 2026) and the measured per-block CPU timings, plus a link to the project website at [nullyn.ai](https://nullyn.ai).
- Project status, collaborator help-wanted areas, and the v1 / v2 / v3 roadmap (no dates).
