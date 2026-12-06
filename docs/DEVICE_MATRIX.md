# Device matrix (development host)

Measured on the project development machine during roadmap implementation.

| Item | Value |
| --- | --- |
| Host | Mac mini (Mac14,3) |
| Chip | Apple M2 (8 cores: 4P + 4E) |
| Memory | 8 GB unified |
| OS | macOS 26.5.1 |
| Arch | arm64 |
| Ollama | 0.40.21 |
| Vision model | `qwen3-vl:4b-instruct` (~3.3 GB) |
| PyTorch | 2.15.0 in project `.venv` |
| `torch.backends.mps.is_built()` | True |
| `torch.backends.mps.is_available()` | **False** (observed in this venv) |
| CUDA | Not available |

## Implications

- CalorieK currently falls back to **CPU** on this host until MPS availability is fixed (reinstall a macOS MPS-enabled PyTorch wheel / verify OS permissions).
- Keep recognition (Ollama) and nutrition (PyTorch) **sequential** on 8 GB RAM.
- Warm recognition on `meal.jpg` is approximately **60 seconds** for Qwen3-VL 4B at 1024 / 8192; do not claim 10–15s e2e without a new measured Pareto.

## Re-check command

```bash
.venv/bin/python - <<'PY'
import torch
print('mps built', torch.backends.mps.is_built())
print('mps available', torch.backends.mps.is_available())
print('cuda', torch.cuda.is_available())
PY
```
