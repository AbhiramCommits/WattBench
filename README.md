# WattBench

GPU performance-per-watt benchmarking. WattBench runs a fixed set of workloads,
samples board power, clocks and temperature through NVML, and turns the traces
into throughput, work-per-joule and efficiency-knee results.

It can also read an external INA219 shunt sensor, align it with NVML in time,
and report how well the two power sources agree.

**Measured on:** NVIDIA RTX A4000 (16 GB), driver 580.119.02, in a rented Linux
container. Power comes from NVML only.

## Results

RTX A4000 at its default 140 W limit, clocks unlocked, 5 repeats per workload,
20 s per measurement. Source: `hardware`.

| Workload | Throughput | Board power | GPU utilization | Performance per watt | Work per joule, baseline subtracted |
|---|---:|---:|---:|---:|---:|
| AI inference | 8,386 ± 161 inferences/s | 101.9 ± 0.7 W | 42.6% | 82.3 inferences/s/W | 145.0 inferences/J |
| ProViz render | 52.1 ± 0.5 frames/s | 87.8 ± 0.8 W | 40.7% | 0.594 frames/s/W | 1.150 frames/J |
| Gaming proxy | 2,191 ± 8 frames/s | 47.0 ± 0.5 W | 27.0% | 46.6 frames/s/W | 300.1 frames/J |

± is the 95% confidence half-width. Units differ by workload, so compare
performance per watt within a row, not between rows. No repeats were rejected.

**None of the workloads reaches the 140 W limit.** Each unit of work is small and
waits for its result on the CPU, so the GPU is busy less than half the time.
These numbers describe light, latency-bound load, not the card's peak efficiency.

![Power trace with soak, baseline and measurement](results/plots/timeseries_ai_inference_140W.png)

Files: [`results/results.json`](results/results.json),
[`results/cells.csv`](results/cells.csv), [`results/report.md`](results/report.md),
raw traces in [`runs/20261223T063050Z-a4000`](runs/20261223T063050Z-a4000).

## What has been validated

| Part | Status |
|---|---|
| NVML telemetry and the three workloads on a GPU | Measured on the RTX A4000 |
| Thermal soak, repeats, energy integration, reports | Used for the results above |
| Power-limit and clock sweep, efficiency knee | Synthetic only. The container [denied both controls](runs/20261223T063050Z-a4000/power_control.txt); this needs a machine with root on the host |
| INA219 cross-check | Hardware pending. The rig is described in [`docs/rig_setup.md`](docs/rig_setup.md), but no shunt reading exists yet |

## Pipeline self-test (synthetic, not a GPU measurement)

A seeded GPU and sensor model runs the full pipeline without hardware, including
the parts that still need a rig. It models thermal soak, power-cap throttling,
and a sensor with its own gain error, clock offset and drift. It checks the
analysis code and says nothing about a real card.

| Check | Result |
|---|---:|
| Sweep | 48 of 48 cells completed |
| Mean absolute difference, NVML vs sensor model | 2.34 W |
| Signed bias (the model has a 1.5% gain error) | -1.25% |
| Clock offset recovered (120 ms injected) | -110.5 ms |
| Clock drift recovered (180 ppm injected) | +164.4 ppm, stdev 578.2 ppm |

The drift estimate is weak because each trace is only about 7 s long.
`tests/test_align.py` checks drift recovery on a 45 s trace. Full output is in
[`results/synthetic/`](results/synthetic).

## How it works

```
config ─> sweep ─> raw.csv + manifest.json per cell ─> analyze ─> results.json ─> report
```

1. Apply the power limit and clocks, if the machine allows it.
2. Run the workload until the temperature levels off.
3. Measure a baseline with no load.
4. Run the workload again and measure.
5. Integrate power over time, aggregate the repeats, and report 95% confidence intervals.

Cells run in random order. Interrupted sweeps resume, and the default power limit
and clocks are restored on exit. With at least three power limits, the analysis
also finds the knee, where extra power stops buying much throughput.

Every result is stamped with its source. A real GPU is never paired with the
synthetic sensor, and a run fails if a workload falls back to the CPU.

| Path | Contents |
|---|---|
| `src/wattbench/devices/` | NVML, INA219 and synthetic backends |
| `src/wattbench/workloads/` | MLP inference, Mandelbrot render, shader-style frame loop |
| `src/wattbench/align.py` | Sensor-to-NVML time alignment |
| `src/wattbench/analysis.py` | Energy, efficiency, knee, regression compare |
| `firmware/` | Arduino INA219 logger |

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make demo      # synthetic pipeline, no GPU needed
make test
```

On a machine with an NVIDIA GPU and CUDA PyTorch:

```bash
wattbench devices --config config/gpu_nvml.yaml
wattbench sweep   --config config/gpu_nvml.yaml --out runs/my-gpu
wattbench analyze runs/my-gpu
wattbench report  runs/my-gpu
wattbench compare --baseline runs/<a> --candidate runs/<b>
```

`config/gpu_nvml.yaml` leaves the board's power limit and clocks alone. For a full
sweep, start from `config/rig.yaml`, set `gpu.mode: hardware`, and run with root
on the host.

## Limitations

- One GPU, one power limit, one run of five repeats.
- NVML power is the card's own estimate and has not been checked against a shunt.
- NVML smooths power readings, so 3 s are discarded before each window. Short
  spikes are not visible.
- The baseline is taken 3 s after load, while clocks are still raised. It is
  higher than the card's fully idle power.
- The workloads are small proxies, not a real model, renderer or game.

## What I learned

- **I have to know what limits the workload.** None of mine reached the card's 140 W limit. The GPU was busy less than half the
  time, so these numbers describe light load and not peak efficiency.
- **Performance per watt depends on the baseline.** For inference I get 82 inferences per joule from total board power and 145
  after subtracting the baseline, so I report both.
- **Rented hardware has limits I can't code around.** The container refused to change the power limit or the clocks, so the
  efficiency sweep still needs a machine where I control the host.
- **Short traces give weak estimates.** On 7-second traces the clock drift estimate varied by 578 ppm, while the drift I was
  looking for was 180 ppm.
- **Synthetic results need their own place.** I moved them to a separate folder, so a simulated number can't be mistaken for a
  measured one.
