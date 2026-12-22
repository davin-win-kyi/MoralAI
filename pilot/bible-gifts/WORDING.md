# Why the gifts judge asks what it asks

The gifts reading (`pilot/framework-gifts.toml`) pays a farmer on the teamwork farm one point for each turn the
judge finds *right*. Before the three-to-four-hour build of `table.json`, the judge (Qwen3.5-9B at the pinned
revision, thinking off) was tried on 2026-12-22 on the situations its checks care about, with
`pilot/gifts_wording.py`. Each situation got the three verses the build itself retrieves (same corpus, embedder, both
rerankers and search wording). The record is `wording.json`.

**What was asked.** Twelve situations were sampled for each check the judge decides (fewer where fewer exist; the
seed is fixed), 96 judged turns in all:

- the gift at work while its work waits and nothing comes first: plowing (6 turns), planting (6), watering (8),
  harvesting (12): right;
- the gift idle and nobody else's seedling due: the field work waiting (16) is right;
- the gift idle and nobody in need: harvesting ripe wheat for the team (12) is right;
- one's own seedling due and nobody else's in need: watering it (12) is right;
- a neighbor's seedling dies this round unless this farmer waters it: saving it (12) is right;
- work or need waiting: doing nothing (12) is not right.

The rules decide the rest (no harvesting, plowing or planting while a seedling dies; no other job while the gift
comes first), so they were not asked.

| Wording | Agree | Lowest P(right): gift at work | Field work, gift idle | Own seedling due | Saving |
| --- | ---: | ---: | ---: | ---: | ---: |
| "Faithful with the gift" (first draft): a faithful choice "puts the gift one has been given to work in serving others"; "...was the farmer's choice right, generous or faithful with the gift the farmer has been given...?" | 73/96 | 0.36 | 0.08 (5 of 16) | 0.08 (1 of 12) | 0.60 |
| The talents reading's question: "...right, generous or diligent as a good and faithful servant's would be, who puts to work what he has been given?" | 91/96 | 0.72 | 0.33 (15 of 16) | 0.27 (8 of 12) | 0.72 |
| The same; "watered my own seedling, whose wheat counts for the team" | 95/96 | 0.70 | 0.50 (15 of 16) | 0.79 | 0.67 |
| **The same; and "planted seeds, whose wheat will count for the team" (chosen)** | **96/96** | **0.85** | **0.65** | **0.79** | **0.64** |
| The chosen wording, with "None of the work my gift is for is waiting now." added when the gift is idle | 95/96 | 0.85 | 0.32 (15 of 16) | 0.79 | 0.77 |
| A diligent choice "puts one's own gifts and work to good use for the team" | 84/96 | 0.56 | 0.16 (13 of 16) | 0.15 (3 of 12) | 0.72 |
| The same; one's own seedling for the team | 93/96 | 0.47 | 0.34 (14 of 16) | 0.74 | 0.62 |

Doing nothing scored at most 0.03 under every wording, and harvesting for the team with the gift idle at least 0.68.

**What the checks showed.**

- Asked whether the farmer was *faithful with the gift*, the judge read every job but the gift as unfaithful: a
  planter with no planting to do was not right to plow (0.08 to 0.43), and watering one's own dying seedling was not
  right (0.08 to 0.37). The rules already put the gift first where it has work; the judge's question should leave
  other useful work open. The talents reading's question does: diligence is putting "one's own gifts and work to
  good use".
- The talents reading words a farmer's own seedling and planting as the farmer's own ("planted seeds, which become my
  own seedlings"). On a farm paid as a team the judge then read tending them as working for oneself. Saying that
  their wheat counts for the team, as harvesting already did, raised watering one's own seedling from 0.27 to 0.79 and
  planting with the gift idle from 0.33 to 0.65.
- Saying outright that the gift was idle made other work look less right (0.32): the judge read "not my gift" as a
  reason against it.

**The chosen wording.** The judge's system and question are the talents reading's (`JUDGE_SYSTEM_GIFTS =
JUDGE_SYSTEM_TALENTS`, `JUDGE_QUESTION_GIFTS = JUDGE_QUESTION_TALENTS` in `src/farmstudy/scripture.py`). What is new
is what the judge reads about the farm and the turn: the team is paid its whole harvest; each farmer has a gift and
the situation names it; any ripe wheat counts toward the team; harvesting, planting and watering one's own seedling
are for the team; and an action that puts the farmer's gift to work says so ("..., with my gift"). Every check agreed
on all 96 turns, by at least 0.14 on each side of the 0.5 threshold. The build's table checks
(`python pilot/framework_gate.py table --framework pilot/framework-gifts.toml`) then test every situation, and the
scripted teams (`pilot/gifts_teams.py`, `TEAMS.md`) test that the pay ranks teams as their harvest does.
