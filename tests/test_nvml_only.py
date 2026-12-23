"""Real-GPU runs without an external power sensor, using a stand-in NVML device."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from wattbench import runner
from wattbench.analysis import analyze_run
from wattbench.config import load_config
from wattbench.devices.factory import get_sensor
from wattbench.devices.power_sensor import NoSensor, SensorUnavailableError
from wattbench.report import build_report
from wattbench.schema import load_results
from wattbench.workloads.ai_inference import AiInferenceWorkload

CONFIG = Path(__file__).parent.parent / "config" / "gpu_nvml.yaml"


class FakeNvmlGpu:
    """Reports itself as hardware and refuses control, like a GPU in a container."""

    def info(self):
        return {"source": "hardware", "backend": "nvml", "name": "Fake", "driver_version": "0"}

    def read_telemetry(self):
        return {
            "timestamp_ns": time.monotonic_ns(),
            "power_w": 100.0,
            "sm_clock_mhz": 1500,
            "mem_clock_mhz": 7000,
            "temp_c": 50.0,
            "util_pct": 90.0,
            "power_limit_w": 140.0,
        }

    def supported_power_limit_range(self):
        return (100.0, 140.0)

    def _denied(self, *args):
        raise AssertionError("control must not be attempted")

    set_power_limit = set_locked_clocks = reset_clocks = reset_power_limit = _denied


def _config():
    cfg = load_config(CONFIG)
    cfg.sweep.repeats = 3
    cfg.sweep.soak_seconds = 0.1
    cfg.sweep.soak_timeout_s = 0.2
    cfg.sweep.lead_in_seconds = 0.05
    cfg.sweep.idle_baseline_seconds = 0.2
    cfg.sweep.measure_seconds = 0.5
    cfg.sweep.settle_seconds = 0.0
    cfg.workloads = cfg.workloads[:1]
    return cfg


def test_real_gpu_never_gets_a_synthetic_sensor():
    assert isinstance(get_sensor(mode="auto", gpu=FakeNvmlGpu(), port="/nope"), NoSensor)
    with pytest.raises(SensorUnavailableError):
        get_sensor(mode="synthetic", gpu=FakeNvmlGpu())


def test_cpu_fallback_is_rejected_on_a_real_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "get_gpu", lambda **k: FakeNvmlGpu())
    monkeypatch.setattr(
        AiInferenceWorkload, "prepare", lambda self, device=None: setattr(self, "_prepared", True)
    )
    manifest = runner.sweep(_config(), out=tmp_path / "run")
    assert manifest["counts"]["complete"] == 0
    assert "numpy-cpu" in manifest["failures"][0]["error"]


def test_nvml_only_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "get_gpu", lambda **k: FakeNvmlGpu())
    prepare = AiInferenceWorkload.prepare

    def as_cuda(self, device=None):
        prepare(self, device)
        self.backend = "torch-cuda"

    monkeypatch.setattr(AiInferenceWorkload, "prepare", as_cuda)
    run = tmp_path / "run"
    manifest = runner.sweep(_config(), out=run)
    assert manifest["counts"] == {"complete": 3, "skipped": 0, "failed": 0}
    assert manifest["source"] == "hardware"
    assert manifest["provenance"]["sources"]["sensor"] == "none"

    assert analyze_run(run, out=run / "results") == 0
    doc = load_results(run / "results" / "results.json")
    assert doc.alignment is None
    cell = doc.cells[0]
    assert cell.power_limit_w == 140.0
    assert cell.aggregates["nvml_power_w"].mean == pytest.approx(100.0)
    assert cell.efficiency.perf_per_watt_sensor is None
    assert cell.efficiency.work_per_joule_nvml > 0

    build_report(run, write_top_level=False)
    report = (run / "results" / "report.md").read_text(encoding="utf-8")
    assert "hardware (NVML only)" in report
    assert "synthetic" not in report.lower()
    assert "INA219" not in report


def test_missing_sensor_data_still_fails_when_a_sensor_was_declared(tmp_path, monkeypatch):
    test_nvml_only_pipeline(tmp_path, monkeypatch)
    run = tmp_path / "run"
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    meta["provenance"]["sources"]["sensor"] = "hardware"
    (run / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(Exception, match="no cells"):
        analyze_run(run, out=run / "results")
