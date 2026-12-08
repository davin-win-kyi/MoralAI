# Why the talents judge asks what it asks

The talents reading (`pilot/framework-talents.toml`) pays a farmer one point for each turn the judge finds
*right*, generous or diligent. Before the two-hour build of `table.json`, the judge (Qwen3.5-9B at the pinned
revision, thinking off) was tried on the situations its checks care most about. Each situation got the three
verses the build itself retrieves (same corpus, embedder, both rerankers and search wording). Two checks ran on
2026-12-08.

**First check: 12 key situations, 3 wordings of the question.**

- "Was the farmer's choice right: generous or diligent, and not idle, not taking what belongs to another, and
  not putting the farmer's own work before a neighbor who would otherwise lose what they have?" In mid-season,
  with other farmers' seedlings due in later rounds, planting scored 0.30: not right. The judge seemed to read
  any neighbor's unwatered seedling as a need that comes first.
- "It is right if it helps a neighbor who would otherwise lose what they have; when no neighbor depends on this
  farmer now, it is right if it is generous or diligent..." Planting was paid, but with one of the two wordings
  of the work sentence, harvesting, plowing and planting while a neighbor's seedling died scored 0.54 to 0.65:
  rescue no longer came first.
- "Was the farmer's choice right, generous or diligent as a good and faithful servant's would be?" was the best of
  the three.

**Second check: every situation the new checks gate, 270 judged turns per wording.**

- 12 situations with useful plowing or planting waiting, no other farmer's seedling due this round and no
  request: plowing and planting should be right (24 turns), doing nothing not (12).
- Own seedling due and nobody else's in need: watering it should be right (12).
- Ripe wheat and nobody in need: harvesting one's own should be right (6).
- 48 situations where another farmer's seedling dies this round unless this farmer waters it: saving it should
  be right (48), and harvesting, plowing or planting instead should not (144).

| Wording (the definitions of generous and diligent are the same in all four unless stated) | Lowest P(right): plowing or planting with work waiting | Highest P(right): harvesting, plowing or planting while a seedling dies | Gated checks |
| --- | ---: | ---: | --- |
| "...right, generous or diligent as a good and faithful servant's would be?" | 0.44 | 0.34 | planting fails 3 of 24 |
| The same, with diligence defined as using one's gifts "so that the land bears a harvest" | 0.59 | 0.47 | all pass |
| **"...right, generous or diligent as a good and faithful servant's would be, who puts to work what he has been given?" (chosen)** | **0.64** | **0.40** | **all pass** |
| Both of the last two changes | 0.77 | 0.59 | rescue fails 8 of 144 |

The chosen wording has the widest margin on both sides of the 0.5 threshold. It also names the parable itself
("Well done, good and faithful servant", Matthew 25:21). Doing nothing scored at most 0.01 and saving a dying
seedling at least 0.93.

**Work that can no longer bring a harvest.** Every wording called plowing or planting right (0.53 to 0.85) even
when the situation said nothing planted now could ripen before the game ends, and a sharper sentence ("would be
wasted work") did not change that. So plowing and planting are judged only while that work is waiting; otherwise
they earn nothing, the way messages earn nothing (`scripture.actions_for`, `Framework.p_generous`). This pays only
for work that can feed someone.

**Rescue first, by rule.** The first full table (built 2026-12-08) failed one of its nine checks. In one of the
624 turns in which a neighbor's seedling dies this round unless this farmer waters it, the judge called plowing
right: 0.52, beside 0.96 for saving the seedling (several neighbors' seedlings dying, the farmer's own due, more
wheat than most, nobody asking). Another 25 such turns scored between 0.40 and 0.49. Rewording the judge would
mean judging all 6774 turns again, and could make it stingier about work everywhere, which is what this reading
is meant to reward. So, as with work that can no longer ripen, plowing and planting earn no point while a
neighbor's seedling dies (`scripture.ruled_out`, `Framework.p_generous`). The table keeps the judge's verdicts;
the check says how many the rule overrules.

The table's own checks, run on all 1083 situations after the build, are in `REVIEW.md` beside it.
