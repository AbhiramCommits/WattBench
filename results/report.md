# WattBench report — 20261223T063050Z-a4000

**Measurement source: hardware (NVML only).** Power, clocks and temperature were read from a physical GPU through NVML. No external shunt sensor was attached.

Run completed 2026-12-23T06:47:12+00:00 in 981.6 s. Matrix: 1 power/clock configurations x 3 workloads x 5 repeats = 3 aggregated cells (15 measured repeats).

## Headline results

| Workload | Peak throughput | Peak board power | Best perf/W | At power limit | Knee power limit | Knee throughput |
|---|---:|---:|---:|---:|---:|---:|
| AI inference | 8385.78 inferences/s | 101.9 W | 82.3230 inferences/s/W | 140 W | n/a | n/a |
| Gaming proxy | 2190.91 frames/s | 47.0 W | 46.6347 frames/s/W | 140 W | n/a | n/a |
| ProViz render | 52.14 frames/s | 87.8 W | 0.5936 frames/s/W | 140 W | n/a | n/a |

## Charts

![Power time series with soak, baseline and measurement](plots/timeseries_ai_inference_140W.png)

![Efficiency by domain](plots/domain_efficiency.png)

## Measurement confidence

No external power sensor was attached, so board power comes from NVML alone and has not been cross-checked against a shunt.

Run-to-run repeatability: coefficient of variation for NVML power is 0.59% (min) / 0.72% (median) / 0.81% (max); for throughput it is 0.29% / 0.79% / 1.55%. 0 repeat(s) were rejected as modified-z outliers (threshold 3.5); every rejection is listed in `results.json`, not silently dropped. Each cell was measured with 5 usable repeat(s) after rejection.


## Rig configuration appendix

```yaml
run:
  name: gpu-nvml-default
  seed: 20261222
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
  - 140.0
  clock_points:
  - min_mhz: 0
    max_mhz: 0
    label: unlocked
  repeats: 5
  soak_seconds: 30
  soak_timeout_s: 60
  soak_slope_c_per_s: 0.05
  idle_baseline_seconds: 8
  measure_seconds: 20
  randomized: true
  outlier_z: 3.5
  settle_seconds: 0.5
  control: false
  lead_in_seconds: 3
analysis:
  knee_marginal_fraction: 0.9
  regression_z: 3.0
  regression_rel_tol: 0.03
workloads:
- name: ai_inference
  domain: ai
  duration_s: 20
- name: proviz_render
  domain: proviz
  duration_s: 20
- name: gaming_proxy
  domain: gaming
  duration_s: 20
```

## Provenance

- Measurement source: **hardware**
- GPU: NVIDIA RTX A4000 (nvml backend, driver 580.119.02)
- Sensor: none on none, shunt 0.005 Ω
- Host: e69b48c5a26a, Linux-6.8.0-90-generic-x86_64-with-glibc2.39, 48 CPUs
- Versions: PyYAML 6.0.3, matplotlib 3.11.2, numpy 2.1.2, pandas 3.1.2, pydantic 2.14.4, pynvml 13.0.1, pyserial 3.5, python 3.12.3, wattbench 0.1.0
- Git commit: 8289528 (dirty=False)
- Config hash: be0a37347788ae42
- Captured: 2026-12-23T06:30:50+00:00

Top background processes by CPU at sweep start:

```
 470.0%  wattbench
   0.8%  sshd
   0.0%  docker-init
   0.0%  start.sh
   0.0%  nginx
```

## Method notes

- Each sweep cell applies the power limit and clock lock, runs a thermal soak until the temperature slope flattens or the timeout expires, measures an idle baseline, then runs the workload for the configured measurement window.
- Energy is integrated with the trapezoid rule over the sampled power trace, so it reflects the actual power shape rather than a setpoint. Work per joule is reported both with and without idle-power subtraction in `results.json`.
- Cells are executed in randomized order to spread thermal bias, and the sweep is resumable. Repeats are aggregated with mean, median, stdev, CV and a 95% confidence interval; modified-z outliers are recorded, never silently removed.
- This run did not change the board power limit or clocks; the limit shown is the one the driver reported.
