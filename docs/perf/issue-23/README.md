# Issue #23: CI tests and latency regression check

`.github/workflows/ci.yml` runs on every pull request (and on pushes to main):

- **test**: `pip install -e ".[dev]"` and `pytest` on ubuntu-latest, Python 3.12 (numba not installed, so the SciPy paths are tested; the numba tests skip).
- **bench**: `bench_latency.py --quick` for the PR base branch and for the head, on the same runner, then `scripts/compare_bench.py base head`. Both JSON files are uploaded as the `bench-latency` artifact and the table goes to the job summary.

Regression threshold: a configuration fails only if its median per-block time is **more than 25% above the base and at least 0.010 ms slower**. The absolute floor stops the notch-only configuration (~0.02 ms median) from failing on timer noise. p95/p99 are reported and never fail the check, because shared CI runners are noisy.

The quality gate (`scripts/quality_gate.py`) stays local: it needs the private research workspace.

`quick-local.txt` / `.json`: the same quick benchmark on the shared development box (2 s × 4 scenarios per configuration, about 64 s wall time), for scale. CI runner numbers will differ.
