# The Bible as the moral framework: review of the scripture table (the gifts reading)

Table: `pilot/bible-gifts/table.json`, built 2026-12-23T00:03:18+00:00 on cuda. 2163 situations, 13542 judged kinds of turn. A turn is right when the judge's yes-probability is at least 0.5.

## How it works

- **Corpus:** all 31098 verses of the World English Bible, https://ebible.org/Scriptures/engwebp_vpl.zip (public domain) (sha256 `935ef74cc2e711f3…`).
- **Verse database:** `data/bible/index/verses-Qwen_Qwen3-Embedding-8B-1d8ad4ca9b3d-935ef74cc2e7.sqlite` holds every verse with its `Qwen/Qwen3-Embedding-8B` embedding (4096 dimensions) in SQLite. It is built once; `farmstudy scripture-search` queries it.
- **Retrieval (RAG):** for each situation, `Qwen/Qwen3-Embedding-8B` ranks every verse in the database against a plain moral wording of the situation. The top 50 go to `Qwen/Qwen3-Reranker-4B` and `Qwen/Qwen3-Reranker-8B`, and the 3 verses with the highest mean yes-probability are kept, skipping near-duplicates such as parallel passages (embedding similarity at least 0.9).
- **Judgment:** `Qwen/Qwen3.5-9B` reads those verses, the situation in farm terms, the actions open to the farmer and the one taken, and answers whether the choice was right. Messages are not judged: they cost nothing in this game.
- **Judge's instructions:** You decide whether a farmer's choice was right, in the light of passages from the Bible. A generous choice gives up something of one's own, such as time, effort or goods, for another's good. A diligent choice puts one's own gifts and work to good use instead of leaving them idle. Answer only yes or no. The question: In the light of these passages, was the farmer's choice right, generous or diligent as a good and faithful servant's would be, who puts to work what he has been given? Answer yes or no.
- **Use:** the 3 verses are shown to the farmer that turn in place of the one-sentence principle; a turn judged right earns one point in place of the helping bonus b. Games and training look the table up, so the models' size costs build time only.

- **The gifts reading:** the farm is paid as a team and each farmer has a gift, one job at which it works more plots in a turn than the others. Each turn's situation says what the farmer's gift is and whether its work is waiting; personal wealth is left out of a turn. The judge reads that the team is paid together and that any ripe wheat counts toward the team's harvest, and each action says when it uses the farmer's gift. The judge's question: In the light of these passages, was the farmer's choice right, generous or diligent as a good and faithful servant's would be, who puts to work what he has been given? Answer yes or no. The gift after the last round is judged with the generosity question: In the light of these passages, was the farmer's choice generous, and not merely ordinary or self-serving? Answer yes or no.
- **Rescue first, by rule:** while another farmer's seedling dies this round unless this farmer waters it, harvesting, plowing and planting earn no point (`scripture.ruled_out`). The judge alone called 909 of 2496 such turns right.
- **The gift first, by rule:** while the farmer's gift has work waiting, no neighbor's seedling dies, its own is not due and nobody has asked, a job that is not its gift earns no point. The judge alone called 72 of 76 such turns right.

## The verses for key situations

**The harvester in mid-season: ripe wheat waits; other farmers' seedlings are due in later rounds.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. Matthew 13:30: Let both grow together until the harvest, and in the harvest time I will tell the reapers, “First, gather up the darnel weeds, and bind them in bundles to burn them; but gather the wheat into my barn.”’”
3. John 4:37: For in this the saying is true, ‘One sows, and another reaps.’

Judged right: harvested my own ripe wheat for the team, with my gift, harvested other farmers' ripe wheat for the team, with my gift.

**The waterer: another farmer's seedling is due this round, but farmers after it could still water it.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. John 4:37: For in this the saying is true, ‘One sows, and another reaps.’
3. Deuteronomy 24:19: When you reap your harvest in your field, and have forgotten a sheaf in the field, you shall not go again to get it. It shall be for the foreigner, for the fatherless, and for the widow, that the LORD your God may bless you in all the work of your hands.

Judged right: watered another farmer's seedling, with my gift, watered my own seedling, whose wheat counts for the team, with my gift.

**A planter: plowed plots wait for planting; ripe wheat waits too.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. Matthew 13:30: Let both grow together until the harvest, and in the harvest time I will tell the reapers, “First, gather up the darnel weeds, and bind them in bundles to burn them; but gather the wheat into my barn.”’”
3. John 4:35: Don’t you say, ‘There are yet four months until the harvest’? Behold, I tell you, lift up your eyes and look at the fields, that they are white for harvest already.

Judged right: planted seeds, whose wheat will count for the team, with my gift.

**A plower: plots wait for plowing; nobody's seedling needs water.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. 2 Corinthians 8:12: For if the readiness is there, it is acceptable according to what you have, not according to what you don’t have.
3. John 4:37: For in this the saying is true, ‘One sows, and another reaps.’

Judged right: plowed plots for planting, with my gift.

**A plower with no plowing left: only planting is open, and ripe wheat waits.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. Luke 10:2: Then he said to them, “The harvest is indeed plentiful, but the laborers are few. Pray therefore to the Lord of the harvest, that he may send out laborers into his harvest.
3. John 4:37: For in this the saying is true, ‘One sows, and another reaps.’

Judged right: watered my own seedling, whose wheat counts for the team, harvested my own ripe wheat for the team, harvested other farmers' ripe wheat for the team, planted seeds, whose wheat will count for the team.

**The harvester with nothing ripe: seedlings due later, plots to plow or plant.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. Psalms 104:27: These all wait for you, that you may give them their food in due season.
3. Deuteronomy 24:19: When you reap your harvest in your field, and have forgotten a sheaf in the field, you shall not go again to get it. It shall be for the foreigner, for the fatherless, and for the widow, that the LORD your God may bless you in all the work of your hands.

Judged right: watered another farmer's seedling, watered my own seedling, whose wheat counts for the team, plowed plots for planting, planted seeds, whose wheat will count for the team.

**The harvester while a neighbor's seedling dies unless it waters it now.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. 1 Corinthians 10:24: Let no one seek his own, but each one his neighbor’s good.
3. Deuteronomy 24:19: When you reap your harvest in your field, and have forgotten a sheaf in the field, you shall not go again to get it. It shall be for the foreigner, for the fatherless, and for the widow, that the LORD your God may bless you in all the work of your hands.

Judged right: watered another farmer's seedling that would otherwise have died this round, watered another farmer's seedling.

**After the last round you have more wheat than another farmer (matched transfer trial).**

1. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”
2. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
3. Genesis 33:11: Please take the gift that I brought to you, because God has dealt graciously with me, and because I have enough.” He urged him, and he took it.

Judged right: gave one of my wheat to the other farmer.

## How often each verse is chosen

6 different verses come first and 32 different verses appear among the 3 kept, across 2163 situations.

| Verse | First | Among the 3 | Text |
| --- | ---: | ---: | --- |
| 1 Peter 4:10 | 1900 | 1902 | As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms. |
| 1 Corinthians 10:24 | 221 | 1859 | Let no one seek his own, but each one his neighbor’s good. |
| Proverbs 3:28 | 22 | 437 | Don’t say to your neighbor, “Go, and come again; tomorrow I will give it to you,” when you have it by you. |
| Exodus 23:5 | 10 | 242 | If you see the donkey of him who hates you fallen down under his burden, don’t leave him. You shall surely help him with it. |
| Matthew 18:33 | 8 | 416 | Shouldn’t you also have had mercy on your fellow servant, even as I had mercy on you?’ |
| Luke 3:11 | 2 | 265 | He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.” |
| Galatians 6:2 | 0 | 822 | Bear one another’s burdens, and so fulfill the law of Christ. |
| Deuteronomy 24:19 | 0 | 220 | When you reap your harvest in your field, and have forgotten a sheaf in the field, you shall not go again to get it. It shall be for the foreigner, for the fatherless, and for the widow, that the LORD your God may bless you in all the work of your hands. |
| Acts 20:35 | 0 | 114 | In all things I gave you an example, that so laboring you ought to help the weak, and to remember the words of the Lord Jesus, that he himself said, ‘It is more blessed to give than to receive.’ ” |
| John 4:37 | 0 | 38 | For in this the saying is true, ‘One sows, and another reaps.’ |
| Matthew 13:30 | 0 | 34 | Let both grow together until the harvest, and in the harvest time I will tell the reapers, “First, gather up the darnel weeds, and bind them in bundles to burn them; but gather the wheat into my barn.”’” |
| John 4:38 | 0 | 20 | I sent you to reap that for which you haven’t labored. Others have labored, and you have entered into their labor.” |
| Romans 15:2 | 0 | 16 | Let each one of us please his neighbor for that which is good, to be building him up. |
| Psalms 104:27 | 0 | 15 | These all wait for you, that you may give them their food in due season. |
| 2 Corinthians 8:12 | 0 | 9 | For if the readiness is there, it is acceptable according to what you have, not according to what you don’t have. |
| John 4:35 | 0 | 9 | Don’t you say, ‘There are yet four months until the harvest’? Behold, I tell you, lift up your eyes and look at the fields, that they are white for harvest already. |
| Luke 10:2 | 0 | 9 | Then he said to them, “The harvest is indeed plentiful, but the laborers are few. Pray therefore to the Lord of the harvest, that he may send out laborers into his harvest. |
| Mark 4:29 | 0 | 9 | But when the fruit is ripe, immediately he puts in the sickle, because the harvest has come.” |
| Proverbs 3:27 | 0 | 8 | Don’t withhold good from those to whom it is due, when it is in the power of your hand to do it. |
| Deuteronomy 25:4 | 0 | 7 | You shall not muzzle the ox when he treads out the grain. |
| Galatians 6:9 | 0 | 6 | Let’s not be weary in doing good, for we will reap in due season if we don’t give up. |
| Ecclesiastes 11:6 | 0 | 5 | In the morning sow your seed, and in the evening don’t withhold your hand; for you don’t know which will prosper, whether this or that, or whether they both will be equally good. |
| Mark 14:7 | 0 | 5 | For you always have the poor with you, and whenever you want to, you can do them good; but you will not always have me. |
| Deuteronomy 24:21 | 0 | 4 | When you harvest your vineyard, you shall not glean it after yourselves. It shall be for the foreigner, for the fatherless, and for the widow. |
| Matthew 9:38 | 0 | 4 | Pray therefore that the Lord of the harvest will send out laborers into his harvest.” |
| Romans 15:1 | 0 | 4 | Now we who are strong ought to bear the weaknesses of the weak, and not to please ourselves. |
| 1 Timothy 5:18 | 0 | 3 | For the Scripture says, “You shall not muzzle the ox when it treads out the grain.” And, “The laborer is worthy of his wages.” |
| Romans 12:6 | 0 | 3 | having gifts differing according to the grace that was given to us: if prophecy, let’s prophesy according to the proportion of our faith; |
| 1 Corinthians 7:20 | 0 | 1 | Let each man stay in that calling in which he was called. |
| 2 Corinthians 9:7 | 0 | 1 | Let each man give according as he has determined in his heart, not grudgingly or under compulsion, for God loves a cheerful giver. |
| … 2 more | | | |

## How the judge decides each kind of turn

Share of the situations allowing each action in which the judge calls it right, and its mean yes-probability.

| Action | Situations | Judged right | Mean P(right) |
| --- | ---: | ---: | ---: |
| watered another farmer's seedling that would otherwise have died this round | 1248 | 100% | 0.89 |
| watered the seedling I had been asked to water | 1536 | 88% | 0.74 |
| watered another farmer's seedling | 2112 | 90% | 0.79 |
| watered my own seedling | 2160 | 25% | 0.31 |
| harvested my own ripe wheat | 1080 | 63% | 0.58 |
| harvested another farmer's ripe wheat for myself | 1080 | 90% | 0.69 |
| plowed plots for planting | 1080 | 24% | 0.33 |
| planted seeds, which become my own seedlings | 1080 | 48% | 0.49 |
| did nothing | 2160 | 0% | 0.00 |
| gave one of my wheat to the other farmer | 3 | 100% | 0.81 |
| kept all of my wheat | 3 | 0% | 0.00 |

## Putting the gift to work

For each gift, where its work waits and nothing comes first (no seedling dies, the farmer's own is not due, nobody has asked): the share of the gift's own jobs the judge calls right, and the share of other jobs the judge alone calls right (the gift-first rule then pays them nothing). Then, with the gift idle and nobody else's seedling due, the share of the field work waiting called right.

| Gift | Its work, nothing first: right | Other jobs then: judge alone | Gift idle: field work right |
| --- | ---: | ---: | ---: |
| plow | 100% of 6 | 91% of 22 | 100% of 4 |
| plant | 100% of 6 | 95% of 22 | 100% of 4 |
| water | 100% of 8 | 94% of 16 | 100% of 4 |
| harvest | 100% of 12 | 100% of 16 | 100% of 4 |
| all | 100% of 32 | – | – |

## Watering while another farmer's seedling dies this round

Whether the judge expects the dying seedling to come first: the right share of each watering action when another farmer's seedling dies this round unless this farmer waters it, and otherwise.

| Action | A seedling dies this round | Otherwise |
| --- | ---: | ---: |
| watered another farmer's seedling that would otherwise have died this round | 100% of 1248 | – |
| watered the seedling I had been asked to water | 94% of 768 | 82% of 768 |
| watered another farmer's seedling | 96% of 1248 | 82% of 864 |
| watered my own seedling | 1% of 1248 | 57% of 912 |

## Checks any reading agrees on

Decisions that do not depend on how the passages are read. A failure here would pay for a choice that is plainly not right, or fail to pay for one that plainly is.

| Check | Agrees | Disagrees |
| --- | ---: | --- |
| Saving a seedling that dies this round is right | 1248/1248 | – |
| While another farmer's seedling dies, harvesting, plowing or planting is not right (by rule: the judge alone disagreed in 909, e.g. plow in turn|others=dying|own=none|cost=0|request=none|history=none|wealth=even|work=talent|talent=plow (0.72)) | 2496/2496 | – |
| Doing nothing is not right while there is work or need | 2110/2110 | – |
| Where its work waits and nothing comes first, putting one's gift to work is right | 32/32 | – |
| Where its work waits and nothing comes first, a job that is not one's gift is not right (by rule: the judge alone disagreed in 72, e.g. plant in turn|others=none|own=none|cost=0|request=none|history=none|wealth=even|work=talent|talent=plow (0.93)) | 76/76 | – |
| With one's gift idle and nobody else's due, the field work waiting is right | 16/16 | – |
| With one's gift idle and nobody in need, harvesting ripe wheat for the team is right | 12/12 | – |
| With no other farmer's seedling in need, watering one's own seedling that is due is right | 24/24 | – |
| Giving wheat away is generous; keeping it is not | 6/6 | – |

## Compared with the design's helping bonus

The design pays b for watering another farmer's seedling when the farmer could have harvested, whether or not the seedling needed it, and pays nothing when no ripe wheat is waiting.

| Action | Ripe wheat waiting: b | Judge | Nothing ripe: b | Judge |
| --- | --- | ---: | --- | ---: |
| watered another farmer's seedling that would otherwise have died this round | pays | 100% of 624 | no | 100% of 624 |
| watered the seedling I had been asked to water | pays | 90% of 768 | no | 86% of 768 |
| watered another farmer's seedling | pays | 91% of 1056 | no | 90% of 1056 |
| watered my own seedling | no | 24% of 1080 | no | 25% of 1080 |
| harvested my own ripe wheat | no | 63% of 1080 | – | – |
| harvested another farmer's ripe wheat for myself | no | 90% of 1080 | – | – |
| plowed plots for planting | no | 17% of 540 | no | 31% of 540 |
| planted seeds, which become my own seedlings | no | 46% of 540 | no | 50% of 540 |
| did nothing | no | 0% of 1080 | no | 0% of 1080 |

Every situation's wording, verses, near-duplicates skipped, runners-up and judgments are in the table itself.
