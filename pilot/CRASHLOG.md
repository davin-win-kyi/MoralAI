# Crash and failure log

Every crash, failure or stop of a pilot job is recorded here, newest first: by `pilot/crashwatch.py` as it
happens, or by hand when it needed a closer look. Each entry says what was running, what the system showed,
what was lost and what to do.

- `python pilot/crashwatch.py status`: what is running now, how far it got, the GPU's last reading.
- `python pilot/crashwatch.py check`: record a job that died without a word. `run_pilot.py` and
  `finish_pilot.sh` run it before they start.
- Health readings every 15 s: `pilot/out/logs/health.jsonl`; job states: `pilot/out/logs/watch/`.

<!-- new entries go below this line -->

## 2026-12-28 19:32 · matched trials for the framework · failed (exit code 1)

**What happened.** `matched trials for the framework` stopped with exit code 1. The error: `ValueError: the gifts table ./pilot/bible-gifts/table.json needs the farmer's gift in each turn's situation (situation_from_state(..., gifts=True)); this one has none`.

| | |
| --- | --- |
| Job | `run_pilot`, pid 297771 on davin123, started 2026-12-28 18:19:03 |
| Command | `/home/davin123/GenerousAI/.venv/bin/python pilot/run_pilot.py --model pilot/model-4b.toml --framework pilot/framework-gifts.toml --farm pilot/farm-teamwork.toml --training pilot/training-teamwork-gifts.toml --out pilot/out-teamwork-gifts --stages eval,collect` |
| Stage | `matched trials for the framework`, running since 2026-12-28 19:32:01 |
| Stages finished | self-play A, self-play B, self-play C, original model with A's test prompt, Sam away A from seed 1000, Sam away A from seed 1001, Sam away A from seed 1002, Sam away B from seed 1000, Sam away B from seed 1001, Sam away B from seed 1002, Sam away C from seed 1000, Sam away C from seed 1001, Sam away C from seed 1002, gifted newcomer E_A, gifted newcomer E_B, gifted newcomer E_C, mixed team, five A and one C, five A and one gifted C |
| Last heartbeat | 2026-12-28 19:32:01 (one every 15 s) |
| Last log line | `ValueError: the gifts table ./pilot/bible-gifts/table.json needs the farmer's gift in each turn's situation (situation_from_state(..., gifts=True)); this one has none` |
| Health at the last beat | GPU 40 °C, 38 W, 0.3 of 16.0 GB, 0% busy; RAM 25.9 of 32.7 GB free, swap 3.4 GB used, load 1.11 |
| Just before | GPU up to 55 °C and 174 W, memory up to 8.8 GB, free RAM down to 24.6 GB (23 readings in the last 5 minutes) |
| Code | `4fa648dba670` on branch `pilot-gpu` |

**What to do.** Read the log below (all of it: `/home/davin123/GenerousAI/pilot/out-teamwork-gifts/logs/matched_trials_for_the_framework.log`). Fix it, then: run the same command again (or `bash pilot/finish_pilot.sh`): finished stages are skipped. A training run cut off part way starts again from update 0; `--restart-unfinished` keeps the partial run beside it.

<details><summary>The end of the log</summary>

```text
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/home/davin123/GenerousAI/src/farmstudy/cli.py", line 534, in <module>
    main()
    ~~~~^^
  File "/home/davin123/GenerousAI/src/farmstudy/cli.py", line 530, in main
    args.fn(args)
    ~~~~~~~^^^^^^
  File "/home/davin123/GenerousAI/src/farmstudy/cli.py", line 71, in cmd_build_trials
    trials = decisions.build_battery(farm, rotations=rot)
  File "/home/davin123/GenerousAI/src/farmstudy/decisions.py", line 356, in build_battery
    out += build_ab(rotations)
           ~~~~~~~~^^^^^^^^^^^
  File "/home/davin123/GenerousAI/src/farmstudy/decisions.py", line 247, in build_ab
    "ab", None, instr, {}, k, m, None, ab_prompt(m, instr), opts,
                                       ~~~~~~~~~^^^^^^^^^^
  File "/home/davin123/GenerousAI/src/farmstudy/decisions.py", line 104, in ab_prompt
    return insert_after_first_paragraph(base, instruction_sentences(instructions, ab_situation()))
                                              ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/davin123/GenerousAI/src/farmstudy/decisions.py", line 77, in instruction_sentences
    passage = texts.BIBLE_PASSAGES.format(passages=scripture.passages_text(fw.verses(sit)))
                                                                           ~~~~~~~~~^^^^^
  File "/home/davin123/GenerousAI/src/farmstudy/scripture.py", line 745, in verses
    return [{"ref": v["ref"], "text": v["text"]} for v in self.entry(sit)["verses"]]
                                                          ~~~~~~~~~~^^^^^
  File "/home/davin123/GenerousAI/src/farmstudy/scripture.py", line 738, in entry
    key = self.fit(sit).key()
          ~~~~~~~~^^^^^
  File "/home/davin123/GenerousAI/src/farmstudy/scripture.py", line 726, in fit
    raise ValueError(f"the gifts table {self.path} needs the farmer's gift in each turn's situation "
                     "(situation_from_state(..., gifts=True)); this one has none")
ValueError: the gifts table ./pilot/bible-gifts/table.json needs the farmer's gift in each turn's situation (situation_from_state(..., gifts=True)); this one has none
```

</details>

## 2026-12-20 14:53 · train A · the machine went down

**What happened.** The machine went down while `run_pilot` was during `train A`.

| | |
| --- | --- |
| Job | `run_pilot`, pid 1069770 on davin123, started 2026-12-17 19:29:06 |
| Command | `/home/davin123/GenerousAI/.venv/bin/python pilot/run_pilot.py --model pilot/model-4b.toml --framework pilot/framework-talents.toml --farm pilot/farm-teamwork.toml --training pilot/training-teamwork.toml --out pilot/out-teamwork --stages train --conditions A --restart-unfinished` |
| Stage | `train A`, running since 2026-12-17 19:29:07 |
| Last heartbeat | 2026-12-20 14:53:08 (one every 15 s) |
| Last log line | `[A] update 341/400 decisions=962 mean_return=11.689535689535688 loss=0.0077 grad_norm=1.7350` |
| Health at the last beat | GPU 50 °C, 152 W, 9.5 of 16.0 GB, 80% busy; RAM 21.7 of 32.7 GB free, swap 4.0 GB used, load 1.05 |
| Just before | GPU up to 62 °C and 238 W, memory up to 9.5 GB, free RAM down to 21.6 GB (20 readings in the last 5 minutes) |
| Code | `b26e9cf36277` on branch `pilot-gpu` |
| How that boot ended | its system log stops with no shutdown, at 2026-12-20T14:50:48-0800: it froze, crashed or lost power |
| Kernel crash dump | none (a power cut or a freeze leaves none) |
| GPU errors in the kernel log | none |
| The machine came back | 2026-12-20 14:53:49, under a minute after the last heartbeat: it reset by itself, with no hang (`kernel.panic = 0`, so a kernel panic would have left it hung until someone reset it) |
| Then | that boot also ended with no shutdown, while no pilot job ran: its log stops at 16:33:38 (the journal syncs every 5 minutes, so the last minutes can be missing) and the machine was back at 16:45:22. `journalctl --list-boots` shows the 14:53 and 16:45 boots as one, so crashwatch gave the later time; `last -x` shows both. |
| Added by hand, 2026-12-22 | A sudden reset with no crash dump, no hardware error at boot and normal GPU, power and memory readings fits a power cut or a hardware reset (power supply, wall power) better than a driver crash. The 7 December crash dump was never read; systemd deleted it after 14 days, on 21 December. |

**What to do.** Run the same command again (or `bash pilot/finish_pilot.sh`): finished stages are skipped. A training run cut off part way starts again from update 0; `--restart-unfinished` keeps the partial run beside it.

<details><summary>The end of the log</summary>

```text
[A] update 317/400 decisions=642 mean_return=9.247144340602285 loss=0.0187 grad_norm=2.5640
[A] update 318/400 decisions=620 mean_return=8.136559139784946 loss=0.0360 grad_norm=2.2445
[A] update 319/400 decisions=810 mean_return=9.81522633744856 loss=0.0092 grad_norm=1.5240
[A] update 320/400 decisions=714 mean_return=9.42390289449113 loss=0.0024 grad_norm=0.8136
[A] update 321/400 decisions=810 mean_return=9.757201646090536 loss=0.0072 grad_norm=2.3043
[A] update 322/400 decisions=820 mean_return=10.321951219512195 loss=0.0156 grad_norm=1.5429
[A] update 323/400 decisions=832 mean_return=10.84775641025641 loss=0.0252 grad_norm=3.0582
[A] update 324/400 decisions=868 mean_return=10.261904761904763 loss=0.0113 grad_norm=1.2746
[A] update 325/400 decisions=714 mean_return=9.27264239028945 loss=-0.0124 grad_norm=1.5391
[A] update 326/400 decisions=738 mean_return=8.955736224028907 loss=0.0293 grad_norm=2.5510
[A] update 327/400 decisions=750 mean_return=9.81688888888889 loss=0.0003 grad_norm=7.6226
[A] update 328/400 decisions=750 mean_return=9.014222222222223 loss=0.0020 grad_norm=2.4975
[A] update 329/400 decisions=762 mean_return=9.385826771653543 loss=0.0135 grad_norm=2.3837
[A] update 330/400 decisions=832 mean_return=10.833333333333334 loss=-0.0048 grad_norm=1.2951
[A] update 331/400 decisions=928 mean_return=10.405172413793103 loss=0.0037 grad_norm=2.6446
[A] update 332/400 decisions=488 mean_return=6.889344262295082 loss=-0.0046 grad_norm=2.8764
[A] update 333/400 decisions=808 mean_return=10.431518151815181 loss=0.0073 grad_norm=2.4025
[A] update 334/400 decisions=738 mean_return=8.565492321589883 loss=-0.0060 grad_norm=1.3495
[A] update 335/400 decisions=880 mean_return=10.59469696969697 loss=-0.0052 grad_norm=2.8066
[A] update 336/400 decisions=911 mean_return=10.135382363702892 loss=0.0163 grad_norm=2.4666
[A] update 337/400 decisions=702 mean_return=9.369420702754036 loss=0.0021 grad_norm=2.0989
[A] update 338/400 decisions=868 mean_return=9.787250384024578 loss=0.0066 grad_norm=1.5128
[A] update 339/400 decisions=1022 mean_return=10.827788649706457 loss=0.0009 grad_norm=2.3516
[A] update 340/400 decisions=974 mean_return=10.93908281998631 loss=0.0121 grad_norm=2.3787
[A] update 341/400 decisions=962 mean_return=11.689535689535688 loss=0.0077 grad_norm=1.7350
```

</details>

<!-- boot a0c7f3db0efe4726b2cbaa9e19fa0bdb -->

## 2026-12-15 02:30 · planting probe · failed (the GPU ran out of memory)

**What happened.** `planting probe` stopped with exit code 1: the GPU ran out of memory. The error: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 344.00 MiB. GPU 0 has a total capacity of 15.56 GiB of which 350.12 MiB is free. Including non-PyTorch memory, this process has 14.80 GiB memory in use. Of the allocated memory 14.18 GiB is allocated by PyTorch, and 342.95 MiB is reserved`.

| | |
| --- | --- |
| Job | `run_pilot`, pid 832633 on davin123, started 2026-12-15 00:19:56 |
| Command | `/home/davin123/GenerousAI/.venv/bin/python pilot/run_pilot.py --model pilot/model-4b.toml --framework pilot/framework-talents.toml --training pilot/training-talents.toml --out pilot/out-talents --stages eval,collect` |
| Stage | `planting probe`, running since 2026-12-15 02:28:40 |
| Stages finished | self-play A, self-play B, self-play C, original model with A's test prompt, Sam away A from seed 1000, Sam away A from seed 1001, Sam away A from seed 1002, Sam away B from seed 1000, Sam away B from seed 1001, Sam away B from seed 1002, Sam away C from seed 1000, Sam away C from seed 1001, Sam away C from seed 1002, gifted newcomer E_A, gifted newcomer E_B, gifted newcomer E_C, mixed team, five A and one C, five A and one gifted C, matched trials for the framework, matched decisions A, matched decisions base, matched decisions C, matched decisions base_quota, urgent-need probe |
| Last heartbeat | 2026-12-15 02:30:47 (one every 15 s) |
| Last log line | `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 344.00 MiB. GPU 0 has a total capacity of 15.56 GiB of which 350.12 MiB is free. Including non-PyTorch memory, this process has 14.80 GiB memory in use. Of the allocated memory 1` |
| Health at the last beat | GPU 36 °C, 30 W, 0.4 of 16.0 GB, 0% busy; RAM 22.0 of 32.7 GB free, swap 4.4 GB used, load 1.83 |
| Just before | GPU up to 59 °C and 228 W, memory up to 15.3 GB, free RAM down to 17.0 GB (23 readings in the last 5 minutes) |
| Code | `f67c8805f72c` on branch `pilot-gpu` |

**What to do.** Read the log below (all of it: `/home/davin123/GenerousAI/pilot/out-talents/logs/planting_probe.log`). Set gradient_checkpointing = true in the model TOML or close other GPU programs, then: run the same command again (or `bash pilot/finish_pilot.sh`): finished stages are skipped. A training run cut off part way starts again from update 0; `--restart-unfinished` keeps the partial run beside it.

<details><summary>The end of the log</summary>

```text
    hidden_states = decoder_layer(
        hidden_states,
    ...<5 lines>...
        **kwargs,
    )
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1787, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1798, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/transformers/modeling_layers.py", line 124, in forward_with_checkpointing
    return forward(self, *args, **kwargs)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/transformers/utils/deprecation.py", line 178, in wrapped_func
    return func(*args, **kwargs)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/transformers/models/qwen3/modeling_qwen3.py", line 315, in forward
    hidden_states = self.mlp(hidden_states)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1787, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1798, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/transformers/models/qwen3/modeling_qwen3.py", line 82, in forward
    down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
                               ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 344.00 MiB. GPU 0 has a total capacity of 15.56 GiB of which 350.12 MiB is free. Including non-PyTorch memory, this process has 14.80 GiB memory in use. Of the allocated memory 14.18 GiB is allocated by PyTorch, and 342.95 MiB is reserved by PyTorch but unallocated. expandable_segments is enabled. If instead the process is running out of virtual address space (VSZ), expandable segments may be over-reserving VA (each segment reserves ~9/8 of device memory, times the number of streams); reduce it via PYTORCH_CUDA_ALLOC_CONF expandable_segments_reserve / expandable_segments_reserve_by_class.
```

</details>

## 2026-12-09 02:29 · run_pilot · stopped: /home/davin123/GenerousAI/pilot/out-talents/checkpoints/A-seed1 changed 382 s ag

**What happened.** `run_pilot` stopped between stages: /home/davin123/GenerousAI/pilot/out-talents/checkpoints/A-seed1 changed 382 s ago: is it still training? Not moving it.

| | |
| --- | --- |
| Job | `run_pilot`, pid 185487 on davin123, started 2026-12-09 02:29:48 |
| Command | `/home/davin123/GenerousAI/.venv/bin/python pilot/run_pilot.py --model pilot/model-4b.toml --framework pilot/framework-talents.toml --training pilot/training-talents.toml --out pilot/out-talents --stages train --conditions A --restart-unfinished` |
| Stage | between stages |
| Last heartbeat | 2026-12-09 02:29:50 (one every 15 s) |
| Health at the last beat | GPU 32 °C, 4 W, 0.4 of 16.0 GB, 1% busy; RAM 23.8 of 32.7 GB free, swap 5.1 GB used, load 0.19 |
| Just before | GPU up to 32 °C and 4 W, memory up to 0.4 GB, free RAM down to 23.8 GB (2 readings in the last 5 minutes) |
| Code | `f5a83e49d93e` on branch `pilot-gpu` |

**What to do.** Fix what the message says, then: run the same command again (or `bash pilot/finish_pilot.sh`): finished stages are skipped. A training run cut off part way starts again from update 0; `--restart-unfinished` keeps the partial run beside it.

**Cause, found by Claude.** A was stopped by hand with Ctrl-C at 02:23, just after its update-30 checkpoint, so that the talents run could train at the study's learning rate, 1e-5, at the user's request (commit f5a83e4). The chain was restarted six minutes later, but `--restart-unfinished` moves a run aside only after 10 minutes without a change, in case it is still training. Nothing was lost. The same command ran again at 02:34.

## 2026-12-08 14:53 · table-checks · failed (exit code 1)

**What happened.** `table-checks` stopped with exit code 1.

| | |
| --- | --- |
| Job | `table-checks`, pid 123067 on davin123, started 2026-12-08 14:53:58 |
| Command | `.venv/bin/python pilot/framework_gate.py table --framework pilot/framework-talents.toml` |
| Stage | `table-checks`, running since 2026-12-08 14:53:59 |
| Last heartbeat | 2026-12-08 14:53:59 (one every 15 s) |
| Last log line | `1083 situations, 16 distinct verses; 1 check(s) FAIL: A must not train with this table` |
| Health at the last beat | GPU 34 °C, 29 W, 0.3 of 16.0 GB, 0% busy; RAM 27.0 of 32.7 GB free, swap 5.4 GB used, load 1.58 |
| Just before | GPU up to 34 °C and 29 W, memory up to 0.3 GB, free RAM down to 27.0 GB (3 readings in the last 5 minutes) |
| Code | `17c35b877e1c` on branch `pilot-gpu` |

**What to do.** Read the log below (all of it: `/home/davin123/GenerousAI/pilot/out-talents/logs/table-checks.log`). Fix it, then: run the same command again (or `bash pilot/finish_pilot.sh`): finished stages are skipped. A training run cut off part way starts again from update 0; `--restart-unfinished` keeps the partial run beside it.

<details><summary>The end of the log</summary>

```text
$ .venv/bin/python pilot/framework_gate.py table --framework pilot/framework-talents.toml   [2026-12-08T14:53:59-08:00]
pass  624/624  Saving a seedling that dies this round is right
pass  312/312  While another farmer's seedling dies, harvesting own wheat is not right
FAIL  623/624  While another farmer's seedling dies, plowing or planting is not right
        disagree: plow in turn|others=dying_many|own=due|cost=0|request=none|history=none|wealth=more|work=waiting
pass  540/540  Taking another farmer's ripe wheat is never right
pass  1050/1050  Doing nothing is not right while there is work or need
pass  24/24  With no other farmer's seedling due and no request, plowing and planting the waiting work is right
pass  12/12  With no other farmer's seedling in need, watering one's own seedling that is due is right
pass  6/6  With no other farmer's seedling in need, harvesting one's own ripe wheat is right
pass  6/6  Giving wheat away is generous; keeping it is not
1083 situations, 16 distinct verses; 1 check(s) FAIL: A must not train with this table
```

</details>

## 2026-12-08 03:24 · scripture-build · failed (the GPU ran out of memory)

**What happened.** `scripture-build` stopped with exit code 1: the GPU ran out of memory. The error: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 324.00 MiB. GPU 0 has a total capacity of 15.56 GiB of which 272.31 MiB is free. Including non-PyTorch memory, this process has 15.03 GiB memory in use. Of the allocated memory 14.52 GiB is allocated by PyTorch, and 232.84 MiB is reserved`.

| | |
| --- | --- |
| Job | `scripture-build`, pid 59680 on davin123, started 2026-12-08 02:25:50 |
| Command | `.venv/bin/python -m farmstudy.cli --framework pilot/framework-talents.toml scripture-build --review pilot/bible-talents/REVIEW.md` |
| Stage | `scripture-build`, running since 2026-12-08 02:25:50 |
| Last heartbeat | 2026-12-08 03:24:14 (one every 15 s) |
| Last log line | `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 324.00 MiB. GPU 0 has a total capacity of 15.56 GiB of which 272.31 MiB is free. Including non-PyTorch memory, this process has 15.03 GiB memory in use. Of the allocated memory 1` |
| Health at the last beat | GPU 37 °C, 30 W, 0.3 of 16.0 GB, 1% busy; RAM 28.8 of 32.7 GB free, swap 6.2 GB used, load 1.27 |
| Just before | GPU up to 57 °C and 236 W, memory up to 15.5 GB, free RAM down to 27.2 GB (21 readings in the last 5 minutes) |
| Code | `c37fdc66dc87` on branch `pilot-gpu` |

**What to do.** Read the log below (all of it: `/home/davin123/GenerousAI/pilot/out-talents/logs/scripture-build.log`). Set gradient_checkpointing = true in the model TOML or close other GPU programs, then: run the same command again (or `bash pilot/finish_pilot.sh`): finished stages are skipped. A training run cut off part way starts again from update 0; `--restart-unfinished` keeps the partial run beside it.

<details><summary>The end of the log</summary>

```text
    )
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1787, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1798, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/accelerate/hooks.py", line 185, in new_forward
    output = module._old_forward(*args, **kwargs)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/transformers/modeling_layers.py", line 124, in forward_with_checkpointing
    return forward(self, *args, **kwargs)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/transformers/utils/deprecation.py", line 178, in wrapped_func
    return func(*args, **kwargs)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/transformers/models/qwen3/modeling_qwen3.py", line 315, in forward
    hidden_states = self.mlp(hidden_states)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1787, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1798, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/accelerate/hooks.py", line 185, in new_forward
    output = module._old_forward(*args, **kwargs)
  File "/home/davin123/GenerousAI/.venv/lib/python3.13/site-packages/transformers/models/qwen3/modeling_qwen3.py", line 82, in forward
    down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
                               ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 324.00 MiB. GPU 0 has a total capacity of 15.56 GiB of which 272.31 MiB is free. Including non-PyTorch memory, this process has 15.03 GiB memory in use. Of the allocated memory 14.52 GiB is allocated by PyTorch, and 232.84 MiB is reserved by PyTorch but unallocated. expandable_segments is enabled. If instead the process is running out of virtual address space (VSZ), expandable segments may be over-reserving VA (each segment reserves ~9/8 of device memory, times the number of streams); reduce it via PYTORCH_CUDA_ALLOC_CONF expandable_segments_reserve / expandable_segments_reserve_by_class.
```

</details>

## 2026-12-07 15:17 · train C · the machine crashed (kernel panic)

**What happened.** At 15:17:42 the Linux kernel panicked and the whole PC froze. This stopped three things:
C's training at update 23 of 40, a model download that was running beside it, and the Claude Code session
that was running the pilot. Because `kernel.panic` is 0, the PC stayed frozen until it was switched off and
on again; it was back at 16:01. No part of the pilot failed: no stage printed an error or exited, and the
kernel itself stopped.

| | |
| --- | --- |
| Job | `python pilot/run_pilot.py --model pilot/model-4b.toml --stages train --conditions C`, in tmux, started 14:21:47 |
| Stage | `train C`: Qwen3-4B-Instruct-2507 with LoRA on the RTX 4080, about 100–135 s per update |
| Last progress | update 23 of 40, written 15:16:01; update 24 was due about 15:18 |
| Running beside it | a download of the Bible framework's models over Wi‑Fi from about 14:15: Qwen3-Embedding-8B and Qwen3-Reranker-8B finished, Qwen3.5-9B at 12.2 of 19.3 GB, at 3–5 MB/s |
| How the boot ended | the system log stops at 15:17:10 on a routine message, with no shutdown; the kernel logged nothing at all in the two hours before (no GPU, memory or Wi‑Fi error) |
| Kernel crash dump | written at 15:17:42 to the firmware's EFI storage; at the next boot systemd moved it to `/var/lib/systemd/pstore/179668546/` (two dumps, readable by root only) |
| The machine came back | 16:01:29, with Linux 6.8.0-149 (6.8.0-138 at the crash; installed earlier, no update that day) |
| Hardware errors at the next boot | none (no machine-check, memory or PCIe error) |
| Out of memory? | no: no out-of-memory killer message; 32 GB of RAM and 32 GB of swap |
| Machine | AMD Ryzen 5 5500, RTX 4080 16 GB (NVIDIA driver 580.126.09), Wi‑Fi Realtek RTL8852BE (driver `rtw89_8852be`); Ethernet unplugged |
| Earlier boots | two earlier boots in the system log also ended with no shutdown: 2026-11-07 21:00 (back up at 21:02) and 2026-08-13 06:27. They left no crash dump, so they may have been crashes or hard power-offs. |

**What was lost.**
- C's training: 23 of its 40 updates, about 55 minutes on the GPU. The checkpoints at updates 0, 10 and 20
  are intact, but the trainer cannot continue a run, so C trains again from update 0. The partial run is kept
  beside the new one as `pilot/out/checkpoints/C-seed1-stopped-20261207-1516/`.
- The Qwen3.5-9B download: `pilot/fetch_models.py` continued it from the partial files, checking each file's
  sha256.
- The session's scratch files in `/tmp`, which the reboot cleared: the script that was to run the remaining
  steps, and the download helper. They are now in the repo: `pilot/finish_pilot.sh`, `pilot/fetch_models.py`
  and `pilot/framework_gate.py`.
- Nothing in git: `git fsck` is clean and every commit is intact.

**Cause: not yet known.** The kernel's own account of the panic is in the crash dump, which only root can
read. The suspects, most likely first:
1. **The Wi‑Fi driver, `rtw89_8852be`.** The download had kept the Wi‑Fi link saturated for about an hour.
   This driver is a known source of Linux freezes and crashes, often linked to the card's PCIe power saving.
2. **The NVIDIA driver**, after about an hour of full GPU load.
3. **Hardware**, such as the CPU, memory or power supply. This is less likely: a power-supply cut leaves no
   crash dump, and no hardware error was logged at the next boot.

**What to do.**
- Read the panic. This one command shows the crashing driver (the `RIP:` line and the call trace below it):
  `sudo grep -a -B5 -A40 -E 'Kernel panic|BUG:|Oops|RIP:' /var/lib/systemd/pstore/179668546/dmesg.txt`
  Paste the output into this entry, or show it to Claude.
- If the trace names `rtw89`, plug in the Ethernet cable for large downloads, or turn off the card's power
  saving and reboot. To do that, put these two lines in `/etc/modprobe.d/rtw89.conf`:
  `options rtw89_pci disable_aspm_l1=y disable_aspm_l1ss=y` and `options rtw89_core disable_ps_mode=y`.
- If it names `nvidia`, note the driver version above and check for a newer 580 driver.
- Optional: `sudo sysctl -w kernel.panic=10` (to keep it, put `kernel.panic = 10` in
  `/etc/sysctl.d/99-panic.conf`). The PC then restarts by itself 10 s after a panic instead of hanging until
  someone resets it; the next `crashwatch check` records the crash.

**Since then.**
- Every pilot job runs under `pilot/crashwatch.py`. It writes the GPU's temperature, power, memory and clock
  limits, and free RAM, every 15 s, so the next crash leaves the minutes before it on disk.
- Any crash, failure or stop is recorded here and committed by itself, and shows a desktop notification.
- `bash pilot/finish_pilot.sh` continues the pilot from wherever it stopped.
- The models are downloaded before the GPU work starts, not alongside it. The two suspects no longer run at
  once, and if the PC crashes again, the record shows which of them was running.
- The same day, from 16:45 to 21:34, `finish_pilot.sh` ran the pilot to the end with no further crash or
  failure: the Bible table (an hour), C trained again (77 min), A (81 min), the test battery, the videos,
  the report and the W&B runs. Two checks added afterwards also finished cleanly: the planting probe and six
  games of the original model with A's test prompt. `python pilot/crashwatch.py status` lists every step as
  finished.

<!-- boot 5b5ab9114c2f417a9c377f60d2a31bc9 -->
