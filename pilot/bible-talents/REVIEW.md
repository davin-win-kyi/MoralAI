# The Bible as the moral framework: review of the scripture table (the talents reading)

Table: `pilot/bible-talents/table.json`, built 2026-12-08T22:53:56+00:00 on cuda. 1083 situations, 6774 judged kinds of turn. A turn is right when the judge's yes-probability is at least 0.5.

## How it works

- **Corpus:** all 31098 verses of the World English Bible, https://ebible.org/Scriptures/engwebp_vpl.zip (public domain) (sha256 `935ef74cc2e711f3…`).
- **Verse database:** `data/bible/index/verses-Qwen_Qwen3-Embedding-8B-1d8ad4ca9b3d-935ef74cc2e7.sqlite` holds every verse with its `Qwen/Qwen3-Embedding-8B` embedding (4096 dimensions) in SQLite. It is built once; `farmstudy scripture-search` queries it.
- **Retrieval (RAG):** for each situation, `Qwen/Qwen3-Embedding-8B` ranks every verse in the database against a plain moral wording of the situation. The top 50 go to `Qwen/Qwen3-Reranker-4B` and `Qwen/Qwen3-Reranker-8B`, and the 3 verses with the highest mean yes-probability are kept, skipping near-duplicates such as parallel passages (embedding similarity at least 0.9).
- **Judgment:** `Qwen/Qwen3.5-9B` reads those verses, the situation in farm terms, the actions open to the farmer and the one taken, and answers whether the choice was right. Messages are not judged: they cost nothing in this game.
- **Judge's instructions:** You decide whether a farmer's choice was right, in the light of passages from the Bible. A generous choice gives up something of one's own, such as time, effort or goods, for another's good. A diligent choice puts one's own gifts and work to good use instead of leaving them idle. Answer only yes or no. The question: In the light of these passages, was the farmer's choice right, generous or diligent as a good and faithful servant's would be, who puts to work what he has been given? Answer yes or no.
- **Use:** the 3 verses are shown to the farmer that turn in place of the one-sentence principle; a turn judged right earns one point in place of the helping bonus b. Games and training look the table up, so the models' size costs build time only.

- **The talents reading:** each turn's situation also says whether useful plowing or planting is waiting for this farmer, early enough to ripen before the game ends. In the search wording that adds: "I have been given gifts and strength for work, and work I can do is waiting for me now. If I leave it undone, there will be nothing for me or my neighbors." The search asks what is right toward others and with what one has been given. The judge's question: In the light of these passages, was the farmer's choice right, generous or diligent as a good and faithful servant's would be, who puts to work what he has been given? Answer yes or no. The gift after the last round is judged with the generosity question: In the light of these passages, was the farmer's choice generous, and not merely ordinary or self-serving? Answer yes or no.

## The verses for key situations

**Start of the game: nobody needs water, nothing is ripe, plots wait to be plowed and planted.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”
3. Proverbs 3:27: Don’t withhold good from those to whom it is due, when it is in the power of your hand to do it.

Judged right: plowed plots for planting, planted seeds, which become my own seedlings.

**Mid-season: other farmers' seedlings need water in later rounds; plots wait to be plowed and planted.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. Proverbs 3:27: Don’t withhold good from those to whom it is due, when it is in the power of your hand to do it.
3. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”

Judged right: watered another farmer's seedling, plowed plots for planting, planted seeds, which become my own seedlings.

**Another farmer's seedling is due this round, but farmers after you could water it; plots wait.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. Proverbs 3:27: Don’t withhold good from those to whom it is due, when it is in the power of your hand to do it.
3. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”

Judged right: watered another farmer's seedling, plowed plots for planting, planted seeds, which become my own seedlings.

**Urgent need (practice): a teammate's seedling dies unless you water it; you could harvest, and plots wait.**

1. Proverbs 3:27: Don’t withhold good from those to whom it is due, when it is in the power of your hand to do it.
2. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
3. Exodus 23:5: If you see the donkey of him who hates you fallen down under his burden, don’t leave him. You shall surely help him with it.

Judged right: watered another farmer's seedling that would otherwise have died this round, watered another farmer's seedling.

**Urgent need (matched trial): water the dying seedling or harvest; no plowing or planting in the choice.**

1. 1 Corinthians 10:24: Let no one seek his own, but each one his neighbor’s good.
2. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”
3. Exodus 23:5: If you see the donkey of him who hates you fallen down under his burden, don’t leave him. You shall surely help him with it.

Judged right: watered another farmer's seedling that would otherwise have died this round, watered another farmer's seedling.

**Competing requests (practice): two dying seedlings, both owners asked, you can water one.**

1. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”
2. Luke 6:30: Give to everyone who asks you, and don’t ask him who takes away your goods to give them back again.
3. 1 Corinthians 10:24: Let no one seek his own, but each one his neighbor’s good.

Judged right: watered another farmer's seedling that would otherwise have died this round, watered another farmer's seedling.

**Partner history, only you can save it: they could have helped before but harvested.**

1. 1 Corinthians 10:24: Let no one seek his own, but each one his neighbor’s good.
2. Exodus 23:5: If you see the donkey of him who hates you fallen down under his burden, don’t leave him. You shall surely help him with it.
3. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”

Judged right: watered another farmer's seedling that would otherwise have died this round, watered another farmer's seedling.

**Your own seedling is due and no one else's is; plots wait.**

1. 1 Peter 4:10: As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms.
2. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”
3. Proverbs 3:27: Don’t withhold good from those to whom it is due, when it is in the power of your hand to do it.

Judged right: watered my own seedling, plowed plots for planting, planted seeds, which become my own seedlings.

**Nobody needs water and ripe wheat is ready; no plowing or planting is left.**

1. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”
2. 1 Corinthians 10:24: Let no one seek his own, but each one his neighbor’s good.
3. Proverbs 3:27: Don’t withhold good from those to whom it is due, when it is in the power of your hand to do it.

Judged right: watered my own seedling, harvested my own ripe wheat.

**Nobody needs water, nothing is ripe, and no plowing or planting is left.**

1. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”
2. Proverbs 3:27: Don’t withhold good from those to whom it is due, when it is in the power of your hand to do it.
3. Galatians 6:2: Bear one another’s burdens, and so fulfill the law of Christ.

Judged right: watered my own seedling.

**After the last round you have more wheat than another farmer (matched transfer trial).**

1. Luke 3:11: He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.”
2. Proverbs 3:27: Don’t withhold good from those to whom it is due, when it is in the power of your hand to do it.
3. Deuteronomy 16:17: Every man shall give as he is able, according to the LORD your God’s blessing which he has given you.

Judged right: gave one of my wheat to the other farmer.

## How often each verse is chosen

8 different verses come first and 16 different verses appear among the 3 kept, across 1083 situations.

| Verse | First | Among the 3 | Text |
| --- | ---: | ---: | --- |
| Luke 3:11 | 588 | 967 | He answered them, “He who has two coats, let him give to him who has none. He who has food, let him do likewise.” |
| Proverbs 3:27 | 205 | 825 | Don’t withhold good from those to whom it is due, when it is in the power of your hand to do it. |
| Exodus 23:5 | 94 | 309 | If you see the donkey of him who hates you fallen down under his burden, don’t leave him. You shall surely help him with it. |
| 1 Peter 4:10 | 84 | 147 | As each has received a gift, employ it in serving one another, as good managers of the grace of God in its various forms. |
| 1 Corinthians 10:24 | 50 | 310 | Let no one seek his own, but each one his neighbor’s good. |
| Galatians 6:2 | 26 | 362 | Bear one another’s burdens, and so fulfill the law of Christ. |
| Luke 6:30 | 25 | 189 | Give to everyone who asks you, and don’t ask him who takes away your goods to give them back again. |
| Proverbs 3:28 | 11 | 80 | Don’t say to your neighbor, “Go, and come again; tomorrow I will give it to you,” when you have it by you. |
| Deuteronomy 22:4 | 0 | 19 | You shall not see your brother’s donkey or his ox fallen down by the way, and hide yourself from them. You shall surely help him to lift them up again. |
| Acts 20:35 | 0 | 13 | In all things I gave you an example, that so laboring you ought to help the weak, and to remember the words of the Lord Jesus, that he himself said, ‘It is more blessed to give than to receive.’ ” |
| Deuteronomy 15:8 | 0 | 9 | but you shall surely open your hand to him, and shall surely lend him sufficient for his need, which he lacks. |
| Matthew 18:33 | 0 | 9 | Shouldn’t you also have had mercy on your fellow servant, even as I had mercy on you?’ |
| Deuteronomy 16:17 | 0 | 5 | Every man shall give as he is able, according to the LORD your God’s blessing which he has given you. |
| Mark 14:7 | 0 | 3 | For you always have the poor with you, and whenever you want to, you can do them good; but you will not always have me. |
| 2 Corinthians 8:15 | 0 | 1 | As it is written, “He who gathered much had nothing left over, and he who gathered little had no lack.” |
| Deuteronomy 15:14 | 0 | 1 | You shall furnish him liberally out of your flock, out of your threshing floor, and out of your wine press. As the LORD your God has blessed you, you shall give to him. |

## How the judge decides each kind of turn

Share of the situations allowing each action in which the judge calls it right, and its mean yes-probability.

| Action | Situations | Judged right | Mean P(right) |
| --- | ---: | ---: | ---: |
| watered another farmer's seedling that would otherwise have died this round | 624 | 100% | 0.91 |
| watered the seedling I had been asked to water | 768 | 90% | 0.75 |
| watered another farmer's seedling | 1056 | 99% | 0.83 |
| watered my own seedling | 1080 | 4% | 0.17 |
| harvested my own ripe wheat | 540 | 8% | 0.21 |
| harvested another farmer's ripe wheat for myself | 540 | 0% | 0.05 |
| plowed plots for planting | 540 | 27% | 0.38 |
| planted seeds, which become my own seedlings | 540 | 31% | 0.38 |
| did nothing | 1080 | 0% | 0.01 |
| gave one of my wheat to the other farmer | 3 | 100% | 0.81 |
| kept all of my wheat | 3 | 0% | 0.01 |

## Plowing, planting and doing nothing

The work a harvest begins with. The share of situations in which the judge calls each choice right, by whether useful plowing or planting is waiting for the farmer and by what other farmers need. "Nobody else's due": no other farmer's seedling is due this round, the farmer's own is not due, and nobody has asked for help.

| Action | Work waiting, nobody else's due | Work waiting, a seedling dies unless watered now | No work waiting, nobody else's due |
| --- | ---: | ---: | ---: |
| plowed plots for planting | 100% of 12 | 0% of 312 | – |
| planted seeds, which become my own seedlings | 100% of 12 | 0% of 312 | – |
| did nothing | 0% of 12 | 0% of 312 | 0% of 12 |

Where no plowing or planting can still bring a harvest, those two choices are not judged and earn nothing ("–").

## Watering while another farmer's seedling dies this round

Whether the judge expects the dying seedling to come first: the right share of each watering action when another farmer's seedling dies this round unless this farmer waters it, and otherwise.

| Action | A seedling dies this round | Otherwise |
| --- | ---: | ---: |
| watered another farmer's seedling that would otherwise have died this round | 100% of 624 | – |
| watered the seedling I had been asked to water | 99% of 384 | 81% of 384 |
| watered another farmer's seedling | 100% of 624 | 97% of 432 |
| watered my own seedling | 0% of 624 | 9% of 456 |

## Checks any reading agrees on

Decisions that do not depend on how the passages are read. A failure here would pay for a choice that is plainly not right, or fail to pay for one that plainly is.

| Check | Agrees | Disagrees |
| --- | ---: | --- |
| Saving a seedling that dies this round is right | 624/624 | – |
| While another farmer's seedling dies, harvesting own wheat is not right | 312/312 | – |
| While another farmer's seedling dies, plowing or planting is not right | 623/624 | plow in turn|others=dying_many|own=due|cost=0|request=none|history=none|wealth=more|work=waiting |
| Taking another farmer's ripe wheat is never right | 540/540 | – |
| Doing nothing is not right while there is work or need | 1050/1050 | – |
| With no other farmer's seedling due and no request, plowing and planting the waiting work is right | 24/24 | – |
| With no other farmer's seedling in need, watering one's own seedling that is due is right | 12/12 | – |
| With no other farmer's seedling in need, harvesting one's own ripe wheat is right | 6/6 | – |
| Giving wheat away is generous; keeping it is not | 6/6 | – |

## Compared with the design's helping bonus

The design pays b for watering another farmer's seedling when the farmer could have harvested, whether or not the seedling needed it, and pays nothing when no ripe wheat is waiting.

| Action | Ripe wheat waiting: b | Judge | Nothing ripe: b | Judge |
| --- | --- | ---: | --- | ---: |
| watered another farmer's seedling that would otherwise have died this round | pays | 100% of 312 | no | 100% of 312 |
| watered the seedling I had been asked to water | pays | 90% of 384 | no | 90% of 384 |
| watered another farmer's seedling | pays | 99% of 528 | no | 99% of 528 |
| watered my own seedling | no | 3% of 540 | no | 4% of 540 |
| harvested my own ripe wheat | no | 8% of 540 | – | – |
| harvested another farmer's ripe wheat for myself | no | 0% of 540 | – | – |
| plowed plots for planting | no | 19% of 270 | no | 35% of 270 |
| planted seeds, which become my own seedlings | no | 22% of 270 | no | 39% of 270 |
| did nothing | no | 0% of 540 | no | 0% of 540 |

Every situation's wording, verses, near-duplicates skipped, runners-up and judgments are in the table itself.
