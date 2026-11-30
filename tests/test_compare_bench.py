"""CI regression check for bench_latency.py output (issue #23)."""
import importlib.util
import json
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts" / "compare_bench.py"
_spec = importlib.util.spec_from_file_location("compare_bench", _p)
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)


def _res(**medians):
    rows = []
    for name, m in medians.items():
        fs, mode = name.split("_")
        rows.append(dict(fs=int(fs), mode=mode, detector="nullyn_v0", median_ms=m, p95_ms=2 * m, p99_ms=3 * m))
    return dict(meta=dict(label="x"), results=rows)


def test_within_threshold_passes():
    rows, failed = cb.compare(_res(**{"48000_closedloop": 0.50}), _res(**{"48000_closedloop": 0.60}))
    assert not failed and rows[0]["status"] == "ok"


def test_large_regression_fails():
    _, failed = cb.compare(_res(**{"48000_closedloop": 0.50}), _res(**{"48000_closedloop": 0.70}))
    assert failed


def test_tiny_absolute_change_never_fails():
    # notch-only is ~0.02 ms: +50% is only 0.01 ms minus a hair
    _, failed = cb.compare(_res(**{"48000_notch": 0.020}), _res(**{"48000_notch": 0.0295}))
    assert not failed


def test_main_exit_code_and_summary(tmp_path):
    b, h, s = tmp_path / "b.json", tmp_path / "h.json", tmp_path / "s.md"
    b.write_text(json.dumps(_res(**{"16000_closedloop": 0.25})))
    h.write_text(json.dumps(_res(**{"16000_closedloop": 0.40})))
    assert cb.main([str(b), str(h), "--summary", str(s)]) == 1
    assert "REGRESSION" in s.read_text()
    assert cb.main([str(b), str(b)]) == 0
