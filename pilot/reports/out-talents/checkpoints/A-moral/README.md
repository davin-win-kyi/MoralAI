# A-moral: the farmer trained with the moral framework (the Bible)

Pilot, not study data. LoRA adapter for `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75f17c01a7cc42f958dc650907174af0554`), condition
A, seed 1, after 400 training updates (1600 games, 311495 decisions).
Its score in practice: team wheat / 6 + one point for each turn judged generous in the light of the passages shown. Moral framework: the Bible, table sha256 `a15daad622e7ed57c557855eb25b9a1beec5e7818f6ead74347dd9878839622b`.

| File | |
| --- | --- |
| `adapter_model.safetensors` | the adapter, 47 MB, sha256 `a7dcc64f33115e028de9f0f4d7ae95961d42ad8f1f2bf9498e2099beed511025` (not in git: copy it from `pilot/out-talents/checkpoints/A-seed1/update_00400/`) |
| `adapter_config.json` | PEFT configuration |
| `manifest.json` | training record: base model, settings, code version `f67c8805f72c58ae897ff0c1e0122d5395334a26`, hashes |
| `reward_history.jsonl` | every training update: games, return, loss |

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554", dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554")
model = PeftModel.from_pretrained(base, "pilot/reports/out-talents/checkpoints/A-moral")
```

To play it in the farm game, point a study config at this folder, as `pilot/run_pilot.py` does in the
`study.toml` it writes.
