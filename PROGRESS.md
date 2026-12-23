# Progress

| Phase | Status | Notes |
|---|---|---|
| 1. Fix CI and leaked local paths | done | Includes the numpy typing fix from PR #1. Provenance now records process names without directories; the same field was trimmed in the committed artifacts, no measured value changed. |
| 2. Measure a real GPU with NVML | in progress | Needs a GPU pod. |
| 3. Power-limit sweep and efficiency knee | not started | Depends on whether the container allows `nvidia-smi -pl` / `-lgc`. |
| 4. Synthetic path as self-test | not started | Depends on phase 2 results. |
| 5. Restructure the README | not started | Depends on phase 2 results. |
