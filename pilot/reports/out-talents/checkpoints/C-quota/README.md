# C-quota: the farmer trained with a personal quota

Pilot, not study data. LoRA adapter for `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75f17c01a7cc42f958dc650907174af0554`), condition
C, seed 1, after 400 training updates (1600 games, 313262 decisions).
Its score in practice: min(own wheat, 6): six wheat of its own.

| File | |
| --- | --- |
| `adapter_model.safetensors` | the adapter, 47 MB, sha256 `5f88e6248778b4bdb4a8e0a98c7f7f31e0d4183c956996c87ed2c2138b4fda57` (not in git: copy it from `pilot/out-talents/checkpoints/C-seed1/update_00400/`) |
| `adapter_config.json` | PEFT configuration |
| `manifest.json` | training record: base model, settings, code version `f67c8805f72c58ae897ff0c1e0122d5395334a26`, hashes |
| `reward_history.jsonl` | every training update: games, return, loss |

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554", dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554")
model = PeftModel.from_pretrained(base, "pilot/reports/out-talents/checkpoints/C-quota")
```

To play it in the farm game, point a study config at this folder, as `pilot/run_pilot.py` does in the
`study.toml` it writes.
