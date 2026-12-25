# WattBench report — 20261112T160500Z

**Measurement source: synthetic.** These numbers were produced by WattBench's deterministic synthetic GPU and synthetic INA219 backends. The power model integrates a first-order thermal soak, throttles clocks against the configured board cap, and adds per-sample noise; the sensor stream carries an independent clock skew, drift, gain error and noise. The identical pipeline runs unchanged on a real rig — set `gpu.mode: hardware` and `sensor.mode: hardware`.

Run completed 2026-11-12T15:57:12+00:00 in 372.7 s. Matrix: 8 power/clock configurations x 3 workloads x 2 repeats = 24 aggregated cells (48 measured repeats).

## Headline results

| Workload | Peak throughput | Peak board power | Best perf/W | At power limit | Throughput there | Knee (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| AI inference | 59.95 inferences/s | 230.1 W | 0.4909 inferences/s/W | 90 W | 73.9% of peak | 90.3 W (90.1 to 90.5) |
| Gaming proxy | 89.95 frames/s | 203.0 W | 0.4720 frames/s/W | 90 W | 47.2% of peak | 90.0 W (90.0 to 90.1) |
| ProViz render | 11.45 frames/s | 240.6 W | 0.0514 frames/s/W | 140 W | 62.8% of peak | 121.7 W (120.7 to 122.7) |

## Efficiency knee findings

The knee is the power limit with the highest measured performance per watt. Beyond it, an extra watt buys less than the average watt did. The interval comes from resampling the repeats.

**AI inference.** Performance per watt peaks at a 90 W limit: 73.9% of the peak throughput for 39.2% of the power. It is 88.4% more efficient there than at the peak.

**Gaming proxy.** Performance per watt peaks at a 90 W limit: 47.2% of the peak throughput for 44.3% of the power. It is 6.5% more efficient there than at the peak.

**ProViz render.** Performance per watt peaks at a 140 W limit: 62.8% of the peak throughput for 58.1% of the power. It is 8.1% more efficient there than at the peak.

## Charts

![Throughput vs power limit](plots/perf_vs_power_limit.png)

![Performance per watt with knee](plots/perf_per_watt.png)

![NVML vs external sensor agreement](plots/nvml_vs_external.png)

![Power time series with soak, baseline and measurement](plots/timeseries_ai_inference_190W.png)

![Efficiency by domain](plots/domain_efficiency.png)

## Measurement confidence

Both power streams were resampled to a common grid and aligned by maximising normalized cross-correlation of their derivatives. Across 24 cells the fitted sensor clock offset is **-110.5 ms** (stdev 10.8 ms) with a fitted drift of **+164.4 ppm** (stdev 578.2 ppm). The drift is a short-window estimate; the synthetic-injection test in `test_align.py` recovers a known drift on a longer trace.

During the steady-state measurement window, NVML and the external sensor agree to a mean absolute difference of **2.34 W**, a signed bias of **-1.25%**, and a full-trace Pearson r of **0.9931**. The 95% Bland-Altman limits of agreement are **-6.45 W to +2.58 W** (sensor minus NVML). No cell exceeded the configured bias threshold.

Run-to-run repeatability: coefficient of variation for NVML power is 0.01% (min) / 0.12% (median) / 0.60% (max); for throughput it is 0.00% / 0.01% / 0.08%. 0 repeat(s) were rejected as modified-z outliers (threshold 3.5); every rejection is listed in `results.json`, not silently dropped. Each cell was measured with 2 usable repeat(s) after rejection.


## Rig configuration appendix

```yaml
run:
  name: phoenix-sweep
  seed: 20261112
  out_dir: runs
sampling:
  gpu_hz: 20
  sensor_hz: 50
  align_grid_hz: 20
  bias_threshold_pct: 5.0
gpu:
  mode: auto
  index: 0
  seed: 42
  default_power_limit_w: 250
sensor:
  mode: auto
  port: /dev/ttyUSB0
  baud: 115200
  shunt_ohms: 0.005
  units: mv
  sample_rate_hz: 50
  seed: 7
sweep:
  power_limits_w:
  - 90
  - 140
  - 190
  - 240
  clock_points:
  - min_mhz: 0
    max_mhz: 0
    label: unlocked
  - min_mhz: 1700
    max_mhz: 1700
    label: locked-1700
  repeats: 2
  soak_seconds: 1.8
  soak_timeout_s: 2.8
  soak_slope_c_per_s: 0.05
  idle_baseline_seconds: 1.0
  measure_seconds: 3.5
  randomized: true
  outlier_z: 3.5
  settle_seconds: 0.25
analysis:
  knee_marginal_fraction: 0.9
  regression_z: 3.0
  regression_rel_tol: 0.03
workloads:
- name: ai_inference
  domain: ai
  duration_s: 3.5
- name: proviz_render
  domain: proviz
  duration_s: 3.5
- name: gaming_proxy
  domain: gaming
  duration_s: 3.5
```

## Provenance

- Measurement source: **synthetic**
- GPU: Synthetic Phoenix X24 (emulated) (synthetic backend, driver synthetic-1.0)
- Sensor: synthetic-ina219 on synthetic://ina219, shunt 0.005 Ω
- Host: Abhirams-MacBook-Air.local, macOS-27.2.1-arm64-arm-64bit, 8 CPUs
- Versions: PyYAML 6.0.3, matplotlib 3.11.2, numpy 2.4.6, pandas 3.1.1, pydantic 2.14.3, pynvml 13.0.1, pyserial 3.5, python 3.11.14, wattbench 0.1.0
- Git commit: beaf8e6 (dirty=True)
- Config hash: 149fcf028321490a
- Captured: 2026-11-12T15:50:59+00:00

Top background processes by CPU at sweep start:

```
  50.1%  Python
  37.3%  WindowServer
  13.7%  Google Chrome
  12.4%  opencode-cli
   9.0%  OpenCode Helper
```

## Method notes

- Each sweep cell applies the power limit and clock lock, runs a thermal soak until the temperature slope flattens or the timeout expires, measures an idle baseline, then runs the workload for the configured measurement window.
- Energy is integrated with the trapezoid rule over the sampled power trace, so it reflects the actual power shape rather than a setpoint. Work per joule is reported both with and without idle-power subtraction in `results.json`.
- Cells are executed in randomized order to spread thermal bias, and the sweep is resumable. Repeats are aggregated with mean, median, stdev, CV and a 95% confidence interval; modified-z outliers are recorded, never silently removed.
- The external sensor is aligned to NVML by a fitted constant offset and linear drift; agreement is reported as MAE, percent bias, Pearson r, and Bland-Altman limits.
