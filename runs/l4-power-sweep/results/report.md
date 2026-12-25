# WattBench report — l4-power-sweep

**Measurement source: hardware (NVML only).** Power, clocks and temperature were read from a physical GPU through NVML. No external shunt sensor was attached.

Run completed 2026-12-25T05:59:10+00:00 in 2408.7 s. Matrix: 12 power/clock configurations x 3 workloads x 3 repeats = 36 aggregated cells (108 measured repeats).

## Headline results

| Workload | Peak throughput | Peak board power | Best perf/W | At power limit | Throughput there | Knee (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| AI inference | 53.00 inferences/s | 72.0 W | 0.7357 inferences/s/W | 72 W | 100.0% of peak | none |
| Gaming proxy | 365.39 frames/s | 72.1 W | 5.0696 frames/s/W | 72 W | 100.0% of peak | none |
| ProViz render | 13.21 frames/s | 72.0 W | 0.2183 frames/s/W | 58 W | 95.8% of peak | 58.0 W (57.2 to 58.6) |

## Efficiency knee findings

The knee is the power limit with the highest measured performance per watt. Beyond it, an extra watt buys less than the average watt did. The interval comes from resampling the repeats.

**AI inference.** No knee: performance per watt still rises at the highest tested limit, 72 W. A lower limit costs a larger share of the throughput than it saves in power.

**Gaming proxy.** No knee: performance per watt still rises at the highest tested limit, 72 W. A lower limit costs a larger share of the throughput than it saves in power.

**ProViz render.** Performance per watt peaks at a 58 W limit: 95.8% of the peak throughput for 80.5% of the power. It is 18.9% more efficient there than at the peak.

## Charts

![Throughput vs power limit](plots/perf_vs_power_limit.png)

![Performance per watt with knee](plots/perf_per_watt.png)

![Power time series with soak, baseline and measurement](plots/timeseries_ai_inference_40W.png)

![Efficiency by domain](plots/domain_efficiency.png)

## Measurement confidence

No external power sensor was attached, so board power comes from NVML alone and has not been cross-checked against a shunt.

Run-to-run repeatability: coefficient of variation for NVML power is 0.01% (min) / 0.11% (median) / 1.55% (max); for throughput it is 0.00% / 0.71% / 4.95%. 0 repeat(s) were rejected as modified-z outliers (threshold 3.5); every rejection is listed in `results.json`, not silently dropped. Each cell was measured with 3 usable repeat(s) after rejection.


## Rig configuration appendix

```yaml
run:
  name: l4-power-sweep
  seed: 20261225
  out_dir: runs
sampling:
  gpu_hz: 20
  sensor_hz: 50
  align_grid_hz: 20
  bias_threshold_pct: 5.0
gpu:
  mode: hardware
  index: 0
  seed: 42
  default_power_limit_w: 250.0
sensor:
  mode: none
  port: /dev/ttyUSB0
  baud: 115200
  shunt_ohms: 0.005
  units: mv
  sample_rate_hz: 50.0
  seed: 7
sweep:
  power_limits_w:
  - 40
  - 46
  - 52
  - 58
  - 65
  - 72
  clock_points:
  - min_mhz: 0
    max_mhz: 0
    label: unlocked
  - min_mhz: 900
    max_mhz: 900
    label: locked-900
  repeats: 3
  soak_seconds: 5
  soak_timeout_s: 8
  soak_slope_c_per_s: 0.1
  idle_baseline_seconds: 2
  measure_seconds: 8
  randomized: true
  outlier_z: 3.5
  settle_seconds: 0.5
  control: true
  lead_in_seconds: 3
analysis:
  knee_marginal_fraction: 0.9
  regression_z: 3.0
  regression_rel_tol: 0.03
workloads:
- name: ai_inference
  domain: ai
  duration_s: 8
  params:
    batch: 2048
    features: 4096
- name: proviz_render
  domain: proviz
  duration_s: 8
  params:
    width: 1920
    height: 1080
    max_iter: 128
- name: gaming_proxy
  domain: gaming
  duration_s: 8
  params:
    width: 1920
    height: 1080
    shader_layers: 16
```

## Provenance

- Measurement source: **hardware**
- GPU: NVIDIA L4 (nvml backend, driver 580.196.07)
- Sensor: none on none, shunt 0.005 Ω
- Host: fix-l4, Linux-6.8.0-1077-gcp-x86_64-with-glibc2.35, 4 CPUs
- Versions: PyYAML 6.0.5, matplotlib 3.11.2, numpy 2.5.5, pandas 3.1.2, pydantic 2.14.4, pynvml 13.0.1, pyserial 3.5, python 3.12.16, wattbench 0.1.0
- Git commit: unknown (dirty=False)
- Config hash: 7d128e6da3e0c058
- Captured: 2026-12-25T05:19:01+00:00

Top background processes by CPU at sweep start:

```
  84.0%  wattbench
   2.6%  systemd
   1.0%  sshd
   0.1%  systemd
   0.1%  nvidia-persiste
```

## Method notes

- Each sweep cell applies the power limit and clock lock, runs a thermal soak until the temperature slope flattens or the timeout expires, measures an idle baseline, then runs the workload for the configured measurement window.
- Energy is integrated with the trapezoid rule over the sampled power trace, so it reflects the actual power shape rather than a setpoint. Work per joule is reported both with and without idle-power subtraction in `results.json`.
- Cells are executed in randomized order to spread thermal bias, and the sweep is resumable. Repeats are aggregated with mean, median, stdev, CV and a 95% confidence interval; modified-z outliers are recorded, never silently removed.
