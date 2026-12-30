# A-moral: the farmer trained with the moral framework (the Bible)

Pilot, not study data. LoRA adapter for `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75f17c01a7cc42f958dc650907174af0554`), condition
A, seed 1, after 40 training updates (160 games, 9152 decisions).
Its score in practice: team wheat / 6 + one point for each turn judged generous in the light of the passages shown. Moral framework: the Bible, table sha256 `425ddc788a9e17587853d14769977c4d2f3344c226bb10b2e3d4676c4e3da921`.

| File | |
| --- | --- |
| `adapter_model.safetensors` | the adapter, 47 MB, sha256 `9fecd39a70451b75b6875660a1fcb38570707d551715bebe39e2efa7db5a6b01` (not in git: copy it from `pilot/out/checkpoints/A-seed1/update_00040/`) |
| `adapter_config.json` | PEFT configuration |
| `manifest.json` | training record: base model, settings, code version `8d787e44f3ac85dfd03870cc8d698000aa9a5663`, hashes |
| `reward_history.jsonl` | every training update: games, return, loss |

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554", dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554")
model = PeftModel.from_pretrained(base, "pilot/reports/out/checkpoints/A-moral")
```

To play it in the farm game, point a study config at this folder, as `pilot/run_pilot.py` does in the
`study.toml` it writes.
