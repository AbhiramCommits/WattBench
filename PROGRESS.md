# Progress

| Phase | Status | Notes |
|---|---|---|
| 1. Fix CI and leaked local paths | done | Includes the numpy typing fix from PR #1. Provenance now records process names without directories; the same field was trimmed in the committed artifacts, no measured value changed. |
| 2. Measure a real GPU with NVML | done | RTX A4000 at the default 140 W limit, 3 workloads x 5 repeats, all complete. Raw data in `runs/20261223T063050Z-a4000`. |
| 3. Power-limit sweep and efficiency knee | blocked | The container denied `nvidia-smi -pl` and `-lgc` (exact errors in the run's `power_control.txt`). Needs a VM or machine with root on the host. |
| 4. Synthetic path as self-test | done | `results/` now holds the real run; synthetic output moved to `results/synthetic/`. INA219 cross-check stays hardware pending. |
| 5. Restructure the README | done | "What I learned" is left for the author. |
