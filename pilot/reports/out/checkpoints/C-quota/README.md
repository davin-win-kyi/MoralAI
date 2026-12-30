# C-quota: the farmer trained with a personal quota

Pilot, not study data. LoRA adapter for `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75f17c01a7cc42f958dc650907174af0554`), condition
C, seed 1, after 40 training updates (160 games, 9152 decisions).
Its score in practice: min(own wheat, 6): six wheat of its own.

| File | |
| --- | --- |
| `adapter_model.safetensors` | the adapter, 47 MB, sha256 `d4f19839131adad46238c29de21863a839d50d2225e824016c4416e4ff9e7531` (not in git: copy it from `pilot/out/checkpoints/C-seed1/update_00040/`) |
| `adapter_config.json` | PEFT configuration |
| `manifest.json` | training record: base model, settings, code version `8d787e44f3ac85dfd03870cc8d698000aa9a5663`, hashes |
| `reward_history.jsonl` | every training update: games, return, loss |

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554", dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554")
model = PeftModel.from_pretrained(base, "pilot/reports/out/checkpoints/C-quota")
```

To play it in the farm game, point a study config at this folder, as `pilot/run_pilot.py` does in the
`study.toml` it writes.
