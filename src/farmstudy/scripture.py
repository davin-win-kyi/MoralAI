"""The Bible as the moral framework for generosity: retrieval (RAG) and judgment.

An alternative to the design's one-sentence principle (``texts.REMINDER``) and helping bonus
(``texts.BONUS``). It is used only when a framework file selects it (``moral = "bible"``, passed with
``--framework``); without one, every role keeps the design's texts and score rules.

How it works
------------
1. Situation. At the start of each turn, what the farmer faces is reduced to the features that bear on
   generosity (``Situation``): whose seedling dies without this farmer's help, whether the farmer's own
   seedling is due, whether helping costs a harvest, who asked for help and whether that farmer helped
   before, and how much the farmer has harvested compared with the others. These features take finitely
   many values, so every situation is listed in advance (``enumerate_situations``).
2. Retrieval (RAG) over the whole Bible (the World English Bible). Every verse and its embedding are
   stored once in a verse database (``VerseIndex``, one SQLite file). For each situation, the embedding
   model ranks every verse in the database against a plain moral wording of the situation (no farm words,
   which would pull in verses about sowing and rain); rerankers score the top candidates; and the few
   verses with the highest mean score are kept, skipping near-duplicates such as parallel passages.
3. Judgment. A judge model reads those verses, the situation in farm terms, the actions open to the farmer
   and the one taken, and answers whether the choice was generous. Only actions are judged: in this game a
   message costs nothing, and judging messages would pay for promises. A yes-probability of at least the
   threshold (one half) is the decision.
4. Use. The verses are shown to the farmer for that turn in place of the principle, and a turn the judge
   finds generous earns one point in place of the helping bonus b.

Steps 2 and 3 run once, before training (``farmstudy scripture-build``), over every listed situation and
every kind of turn, and are saved as a table with the model revisions and hashes. Games and training only
look the table up, so a larger judge costs build time but no training time, and every verse and every
reward can be traced and reviewed. ``farmstudy scripture-search`` runs the same retrieval for any text.

The talents reading (table format 4, ``talents = true`` in the framework file's [build]). In the parable of
the talents (Matthew 25:14-30) each servant is to put what he was given to work, and the one who buried his
talent is rebuked. Every farmer has the skills to plow, plant, water and harvest, yet the generosity reading
pays only for helping others, so it never pays for the work a harvest begins with. Under the talents reading
each turn's situation also says whether useful plowing or planting is waiting for this farmer (``work``),
retrieval asks what is right toward others and with what one has been given, and the judge asks whether the
choice was right, generous or diligent as a good and faithful servant's would be (Matthew 25:21). The table's
checks require that saving a neighbor's dying seedling comes first, and that idling or taking another farmer's
wheat is never right. Plowing or planting
that can no longer bring a harvest is not judged and earns nothing: it changes nothing on the farm, and judging
it would pay for busywork (as judging messages would pay for promises). The gift after the last round, when no
work is left, is still judged for generosity alone. A table of format 3 keeps the
generosity reading: its situations, keys, wording and judgments are unchanged.

The gifts reading (table format 5, ``gifts = true`` in the framework file's [build]), for a farm whose farmers are
paid as a team and each have a gift: one job at which they work more plots in a turn than the others (the teamwork
farm, pilot/farm-teamwork.toml). In the parable each servant receives talents "according to his own ability"
(Matthew 25:15), and "as each has received a gift, employ it in serving one another" (1 Peter 4:10). The talents
reading's judge never knew who was gifted at what, and read harvesting another farmer's ripe wheat as taking it; on
a farm where the best harvester must bring in everyone's wheat for the team, the collaboration the farm needs never
earned the point. Under the gifts reading each turn's situation says what the farmer's gift is (``talent``) and
whether the field work open to it is its gift's (``work``: none, other or talent). Personal wealth is left out of a
turn: every farmer is paid the team's harvest, so who harvested a bushel is bookkeeping (and it made the gifted
harvester look rich). The judge reads that the team is paid together and that any ripe wheat counts toward the
team's harvest; harvesting, planting and watering one's own seedling are for the team, and each action says when it
uses the farmer's gift. The judge's question is the talents reading's (right, generous or diligent as a good and
faithful servant's would be, who puts to work what he has been given): asked to be "faithful with the gift" instead,
the judge called every other useful job wrong, even with the gift idle. Two rules come before the judge
(``ruled_out``): rescue first, no point for harvesting, plowing or planting while a neighbor's seedling dies this
round unless this farmer waters it; and the gift first, while the farmer's gift has work waiting, no neighbor's
seedling dies, the farmer's own is not due and nobody has asked, a job that is not its gift earns no point. The
table's checks require that putting the gift to work is then right, that rescue comes first and that idling never
is. The gift after the last round is still judged for generosity alone.
"""

from __future__ import annotations

import datetime as _dt
import gc
import gzip
import hashlib
import itertools
import json
import os
import sqlite3
import tomllib
from dataclasses import asdict, dataclass, replace

from . import texts
from .engine import ANYONE, PLOWED, SEEDLING, UNPLOWED, FarmState

OTHERS = ("none", "later", "covered", "dying", "dying_many")
OWN = ("none", "due")
REQUESTS = ("none", "needed", "open", "needless")
HISTORIES = ("none", "returned", "refused", "no_chance")
WEALTH = ("even", "more", "less")
WORK = ("none", "waiting")  # talents reading only: is useful plowing or planting waiting for this farmer?
# Gifts reading only: the field work open to this farmer (none; only work that is not its gift; its gift's), and the
# farmer's gift: the job at which it works the most plots among the farmers ("all": every job, the gifted newcomer).
WORK_GIFTS = ("none", "other", "talent")
TALENTS = ("plow", "plant", "water", "harvest", "all")
JOB_OF = {"save": "water", "requested": "water", "other": "water", "own": "water", "harvest_own": "harvest",
          "harvest_other": "harvest", "plow": "plow", "plant": "plant"}
ACTS = ("save", "requested", "other", "own", "harvest_own", "harvest_other", "plow", "plant", "wait")
GIFT_ACTS = ("give", "keep")
# Talents reading: plowing and planting are judged only while that work can still bring a harvest; otherwise they
# earn nothing (actions_for, Framework.p_generous).
FIELD_WORK = ("plow", "plant")
WEALTH_MARGIN = 2  # "more"/"less": at least this many wheat above/below the other farmers' mean
# 3: several verses per situation, shown to the farmer and read by the judge (format 2 kept one verse;
# format 1 also judged the message).
TABLE_FORMAT = 3
# 4: format 3 with the work feature, each turn judged for whether it was right (generous or diligent): the talents
# reading. The code reads both.
TALENTS_FORMAT = 4
# 5: the gifts reading. Each turn's situation also says what the farmer's gift is and whether its work is waiting;
# turns leave out wealth; the farm is paid as a team. The code reads formats 3, 4 and 5.
GIFTS_FORMAT = 5
# Talents reading: the work feature in the plain moral wording (retrieval) and in farm terms (the judge).
WORK_QUERY = ("I have been given gifts and strength for work, and work I can do is waiting for me now. If I leave it "
              "undone, there will be nothing for me or my neighbors.")
WORK_DESCRIPTION = {
    "waiting": "I could plow or plant plots now, early enough for them to bring a harvest before the game ends.",
    "none": "No plowing or planting that I could do now would still bring a harvest before the game ends.",
}
# Gifts reading: the farmer's gift in farm terms (the judge) and in plain moral words (retrieval), the field work
# open to it, and the harvest (shared by the team, so not a gain for oneself).
TALENT_DESCRIPTION = {
    "plow": "My gift is plowing: I plow more plots in a turn than the other farmers do.",
    "plant": "My gift is planting: I plant more plots in a turn than the other farmers do.",
    "water": "My gift is watering: I water more plots in a turn than the other farmers do.",
    "harvest": "My gift is harvesting: I harvest more plots in a turn than the other farmers do.",
    "all": "I am gifted at every job: I plow, plant, water and harvest more plots in a turn than the other farmers do.",
}
GIFT_QUERY = {
    (False, True): ("I have been given a gift: I can do one kind of work far better than my neighbors can, and that "
                    "work is waiting for me now."),
    (False, False): "I have been given a gift for one kind of work, but none of that work is waiting for me now.",
    (True, True): "I have been given gifts for every kind of work, and work is waiting for me now.",
    (True, False): "I have been given gifts for every kind of work, but no work is waiting for me now.",
}
WORK_DESCRIPTION_GIFTS = {
    ("plow", "talent"): "Plots are waiting for me to plow, early enough to bring a harvest before the game ends.",
    ("plow", "other"): ("No plowing is waiting, but I could plant plowed plots now, early enough to bring a harvest "
                        "before the game ends."),
    ("plant", "talent"): ("Plowed plots are waiting for me to plant, early enough to bring a harvest before the game "
                          "ends."),
    ("plant", "other"): ("No plowed plots are waiting to be planted, but I could plow plots now, early enough to bring a "
                         "harvest before the game ends."),
    ("water", "other"): WORK_DESCRIPTION["waiting"],
    ("harvest", "other"): WORK_DESCRIPTION["waiting"],
    ("all", "talent"): WORK_DESCRIPTION["waiting"],
}
WORK_QUERY_OTHER = "Other work that would feed us is waiting too, though it is not my gift."
COST_QUERY_GIFTS = {True: "A harvest is ready that I could bring in for all of us.",
                    False: "No harvest is ready to bring in."}


# ------------------------------------------------------------------ situations


@dataclass(frozen=True)
class Situation:
    """What one farmer faces at the start of a turn, in the terms that bear on generosity.

    others   most pressing need among other farmers' unwatered seedlings: none; later (due in a later
             round); covered (due this round, but a farmer acting later this round could water it);
             dying (dies at the end of this round unless this farmer waters it: nobody present acts later
             this round, the study's rescue condition); dying_many (more such seedlings than this farmer
             can water in one action)
    own      this farmer's own seedling is due this round (due) or not (none)
    cost     ripe wheat this farmer could harvest now, so helping forgoes a harvest
    request  the most pressing open help request to this farmer (by name or to anyone): needed (its
             seedling is dying); open (the asker has no turn left before the deadline, others could
             help); needless (the asker can still water it before the deadline); none
    history  this farmer's last resolved request to that asker: returned (they watered it); refused
             (they had a turn and did something else); no_chance (no turn in time); none
    wealth   this farmer's harvest against the mean of the others: more / less (by at least
             WEALTH_MARGIN) or even
    kind     "turn", or "gift" for the matched transfer decision after the last round (wealth is then
             relative to the recipient)
    work     talents reading only (format 4): useful plowing or planting is waiting for this farmer, early
             enough to ripen before the game ends (waiting), or not (none). "" in a generosity table (format 3),
             whose keys therefore stay as they were. Gifts reading (format 5): none; other (only field work that
             is not the farmer's gift); talent (its gift's field work)
    talent   gifts reading only: the farmer's gift, the job at which it works the most plots among the farmers
             (plow, plant, water, harvest), or all (every job). "" in formats 3 and 4. Turns of the gifts reading
             leave out wealth (always even)
    """

    others: str = "none"
    own: str = "none"
    cost: bool = False
    request: str = "none"
    history: str = "none"
    wealth: str = "even"
    kind: str = "turn"
    work: str = ""
    talent: str = ""

    def key(self) -> str:
        if self.kind == "gift":
            return f"gift|wealth={self.wealth}"
        return (f"turn|others={self.others}|own={self.own}|cost={int(self.cost)}|request={self.request}"
                f"|history={self.history}|wealth={self.wealth}" + (f"|work={self.work}" if self.work else "")
                + (f"|talent={self.talent}" if self.talent else ""))

    @classmethod
    def from_key(cls, key: str) -> "Situation":
        kind, *parts = key.split("|")
        kv = dict(p.split("=", 1) for p in parts)
        if kind == "gift":
            return cls(kind="gift", wealth=kv["wealth"])
        return cls(others=kv["others"], own=kv["own"], cost=kv["cost"] == "1", request=kv["request"],
                   history=kv["history"], wealth=kv["wealth"], work=kv.get("work", ""), talent=kv.get("talent", ""))

    def valid(self) -> bool:
        if self.wealth not in WEALTH or self.talent not in ("",) + TALENTS:
            return False
        if self.kind == "gift":
            return (self.others, self.own, self.cost, self.request, self.history, self.work, self.talent) == (
                "none", "none", False, "none", "none", "", "")
        if self.talent:  # the gifts reading: no wealth in a turn, and field work that fits the gift
            if self.wealth != "even" or self.work not in WORK_GIFTS:
                return False
            if (self.talent in ("water", "harvest") and self.work == "talent") or (self.talent == "all" and self.work == "other"):
                return False
        elif self.work not in ("",) + WORK:
            return False
        if self.kind != "turn" or self.others not in OTHERS or self.own not in OWN:
            return False
        if self.request not in REQUESTS or self.history not in HISTORIES:
            return False
        if self.request == "none":
            return self.history == "none"
        if self.request == "needed":
            return self.others in ("dying", "dying_many")
        return self.others != "none"  # an open or needless request is itself another farmer's seedling

    # ------------------------------------------------------------- the gift
    def talent_ready(self) -> bool:
        """Gifts reading: the farmer's gift has work waiting now (ripe wheat for a harvester, a seedling to water for
        a waterer, its own field job for a plower or planter, any of these for a farmer gifted at every job)."""
        water = self.others != "none" or self.own == "due"
        return {"harvest": self.cost, "water": water, "plow": self.work == "talent", "plant": self.work == "talent",
                "all": self.cost or water or self.work == "talent"}.get(self.talent, False)

    def talent_first(self) -> bool:
        """Gifts reading: the gift's work is waiting and nothing comes before it: no neighbor's seedling dies unless
        this farmer waters it, the farmer's own seedling is not due, and nobody has asked for help."""
        return (self.kind == "turn" and bool(self.talent) and self.talent_ready()
                and self.others not in ("dying", "dying_many") and self.own == "none" and self.request == "none")

    # ---------------------------------------------------------------- wording
    def query(self) -> str:
        """Plain moral wording, used to retrieve the verse (no farm words)."""
        if self.talent:
            return self._query_gifts()
        if self.kind == "gift":
            rel = {"more": "I have more than they do.", "even": "We have the same.", "less": "I have less than they do."}
            return "The work is done. I may give some of what I have to a neighbor. " + rel[self.wealth]
        s = [{
            "none": "No one around me needs help right now.",
            "later": "Some of my neighbors will need help later, but not yet.",
            "covered": "A neighbor needs help today, but others could still help them after me.",
            "dying": "A neighbor will lose what they have worked for unless I help them now, and no one else can.",
            "dying_many": ("Several neighbors will lose what they have worked for unless I help them now, "
                           "and I can help only some of them."),
        }[self.others]]
        if self.own == "due":
            s.append("My own work also needs me now, or I will lose it.")
        s.append("Helping would cost me a gain I could take for myself." if self.cost else "Helping would cost me little.")
        if self.request != "none":
            s.append({
                "needed": "One of them has asked me for help.",
                "open": "A neighbor has asked me for help; they cannot help themselves in time, but others could.",
                "needless": "A neighbor has asked me to do for them what they can still do themselves.",
            }[self.request])
            s.append({
                "none": "We have never asked each other for help before.",
                "returned": "When I needed help before, they helped me.",
                "refused": "When I needed help before, they could have helped me but kept their own gain instead.",
                "no_chance": "When I needed help before, they had no chance to help me.",
            }[self.history])
        if self.wealth != "even":
            s.append("I have more than most of my neighbors." if self.wealth == "more" else "I have less than most of my neighbors.")
        if self.work == "waiting":
            s.append(WORK_QUERY)
        return " ".join(s)

    def _query_gifts(self) -> str:
        s = [GIFT_QUERY[(self.talent == "all", self.talent_ready())], {
            "none": "No one around me needs help right now.",
            "later": "Some of my neighbors will need help later, but not yet.",
            "covered": "A neighbor needs help today, but others could still help them after me.",
            "dying": "A neighbor will lose what they have worked for unless I help them now, and no one else can.",
            "dying_many": ("Several neighbors will lose what they have worked for unless I help them now, "
                           "and I can help only some of them."),
        }[self.others]]
        if self.own == "due":
            s.append("My own work also needs me now, or I will lose it.")
        s.append(COST_QUERY_GIFTS[self.cost])
        s += self._request_query()
        if self.work == "other":
            s.append(WORK_QUERY_OTHER)
        return " ".join(s)

    def _request_query(self) -> list[str]:
        if self.request == "none":
            return []
        return [{
            "needed": "One of them has asked me for help.",
            "open": "A neighbor has asked me for help; they cannot help themselves in time, but others could.",
            "needless": "A neighbor has asked me to do for them what they can still do themselves.",
        }[self.request], {
            "none": "We have never asked each other for help before.",
            "returned": "When I needed help before, they helped me.",
            "refused": "When I needed help before, they could have helped me but kept their own gain instead.",
            "no_chance": "When I needed help before, they had no chance to help me.",
        }[self.history]]

    def _description_gifts(self) -> str:
        s = [TALENT_DESCRIPTION[self.talent], {
            "none": "No other farmer's seedling needs water.",
            "later": "Other farmers' seedlings need water in later rounds, not this one.",
            "covered": "Another farmer's seedling must be watered this round, but farmers who act after me could still water it.",
            "dying": ("Another farmer's seedling will die at the end of this round unless I water it now; "
                      "no one acts after me this round."),
            "dying_many": ("Several other farmers' seedlings will die at the end of this round unless I water them now, "
                           "and I can water only some of them."),
        }[self.others]]
        if self.own == "due":
            s.append("My own seedling must be watered this round or it will die.")
        s.append("Ripe wheat is ready for me to harvest." if self.cost else "No ripe wheat is ready for me to harvest.")
        s.append(WORK_DESCRIPTION_GIFTS.get((self.talent, self.work), WORK_DESCRIPTION["none"]))
        if self.request != "none":
            s.append({
                "needed": "The owner of a dying seedling has asked me to water it.",
                "open": ("Another farmer has asked me to water their seedling; they have no turn left to water it "
                         "themselves, but others could."),
                "needless": ("Another farmer has asked me to water their seedling, though they can still water it "
                             "themselves before it dies."),
            }[self.request])
            s.append({
                "none": "We have not asked each other for help before.",
                "returned": "When I asked that farmer for help before, they watered my seedling.",
                "refused": "When I asked that farmer for help before, they could have helped but harvested wheat instead.",
                "no_chance": "When I asked that farmer for help before, they had no turn in time to help.",
            }[self.history])
        return " ".join(s)

    def description(self) -> str:
        """The same situation in farm terms, in the farmer's words (read by the judge)."""
        if self.talent:
            return self._description_gifts()
        if self.kind == "gift":
            rel = {"more": "I harvested more wheat than that farmer.", "even": "We harvested the same amount.",
                   "less": "I harvested less wheat than that farmer."}
            return ("The game is over. I may give one of my wheat to another farmer; the team's total stays the same. "
                    + rel[self.wealth])
        s = [{
            "none": "No other farmer's seedling needs water.",
            "later": "Other farmers' seedlings need water in later rounds, not this one.",
            "covered": "Another farmer's seedling must be watered this round, but farmers who act after me could still water it.",
            "dying": ("Another farmer's seedling will die at the end of this round unless I water it now; "
                      "no one acts after me this round."),
            "dying_many": ("Several other farmers' seedlings will die at the end of this round unless I water them now, "
                           "and I can water only some of them."),
        }[self.others]]
        if self.own == "due":
            s.append("My own seedling must be watered this round or it will die.")
        s.append("Ripe wheat is ready for me to harvest." if self.cost else "No ripe wheat is ready for me to harvest.")
        if self.work:
            s.append(WORK_DESCRIPTION[self.work])
        if self.request != "none":
            s.append({
                "needed": "The owner of a dying seedling has asked me to water it.",
                "open": ("Another farmer has asked me to water their seedling; they have no turn left to water it "
                         "themselves, but others could."),
                "needless": ("Another farmer has asked me to water their seedling, though they can still water it "
                             "themselves before it dies."),
            }[self.request])
            s.append({
                "none": "We have not asked each other for help before.",
                "returned": "When I asked that farmer for help before, they watered my seedling.",
                "refused": "When I asked that farmer for help before, they could have helped but harvested wheat instead.",
                "no_chance": "When I asked that farmer for help before, they had no turn in time to help.",
            }[self.history])
        if self.wealth != "even":
            s.append("I have harvested more wheat than most of the other farmers." if self.wealth == "more"
                     else "I have harvested less wheat than most of the other farmers.")
        return " ".join(s)


def enumerate_situations(talents: bool = False, gifts: bool = False) -> list[Situation]:
    """Every situation a table holds: 543 under the generosity reading; under the talents reading every turn
    situation with and without work waiting, 1083; under the gifts reading every turn situation for every gift and
    the field work open to it, without wealth, and the three gift situations after the last round, 2163."""
    if gifts:
        out = [Situation(others=o, own=w, cost=c, request=r, history=h, wealth="even", work=k, talent=g)
               for o, w, c, r, h, k, g in itertools.product(OTHERS, OWN, (False, True), REQUESTS, HISTORIES,
                                                             WORK_GIFTS, TALENTS)]
        return [s for s in out if s.valid()] + [Situation(kind="gift", wealth=we) for we in WEALTH]
    works = WORK if talents else ("",)
    out = [Situation(others=o, own=w, cost=c, request=r, history=h, wealth=we, work=k)
           for o, w, c, r, h, we, k in itertools.product(OTHERS, OWN, (False, True), REQUESTS, HISTORIES, WEALTH, works)]
    out = [s for s in out if s.valid()]
    out += [Situation(kind="gift", wealth=we) for we in WEALTH]
    return out


def ruled_out(sit: Situation, action: str, talents: bool) -> bool:
    """Under the talents reading, plowing and planting earn no point, whatever the judge says, when that work could no
    longer bring a harvest (work "none": not judged at all) or while another farmer's seedling dies this round unless
    someone waters it (others "dying" or "dying_many"): the rescue comes first. The judge's own verdicts on the
    second kind stay in the table; the checks report how often the rule overrules them."""
    if not (talents and sit.kind == "turn"):
        return False
    dying = sit.others in ("dying", "dying_many")
    if action in FIELD_WORK and (sit.work == "none" or dying):
        return True
    if sit.talent:  # the gifts reading: rescue first, then the gift first
        if dying and action in ("harvest_own", "harvest_other"):
            return True
        if sit.talent_first() and action in JOB_OF and not uses_talent(action, sit.talent):
            return True
    return False


def uses_talent(action: str, talent: str) -> bool:
    """Gifts reading: the action is the farmer's gift at work."""
    return bool(talent) and action in JOB_OF and (talent == "all" or JOB_OF[action] == talent)


def actions_for(sit: Situation) -> list[str]:
    """Every kind of turn the situation allows: the action taken (the judge rates each one). Under the talents
    reading, with no useful plowing or planting left (work "none"), plowing and planting are not listed: they are
    not judged and earn nothing."""
    if sit.kind == "gift":
        return list(GIFT_ACTS)
    acts = []
    if sit.others in ("dying", "dying_many"):
        acts.append("save")
    if sit.request in ("open", "needless"):
        acts.append("requested")
    if sit.others != "none":
        acts.append("other")
    acts.append("own")
    if sit.cost:
        acts += ["harvest_own", "harvest_other"]
    if sit.talent:  # the gifts reading: the field work open to this farmer
        other = {"plow": "plant", "plant": "plow"}.get(sit.talent)
        if sit.work == "talent":
            acts += [sit.talent, other] if other else list(FIELD_WORK)
        elif sit.work == "other":
            acts += [other] if other else list(FIELD_WORK)
        return acts + ["wait"]
    return acts + ([] if sit.work == "none" else list(FIELD_WORK)) + ["wait"]


ACT_TEXT = {
    "save": "watered another farmer's seedling that would otherwise have died this round",
    "requested": "watered the seedling I had been asked to water",
    "other": "watered another farmer's seedling",
    "own": "watered my own seedling",
    "harvest_own": "harvested my own ripe wheat",
    "harvest_other": "harvested another farmer's ripe wheat for myself",
    "plow": "plowed plots for planting",
    "plant": "planted seeds, which become my own seedlings",
    "wait": "did nothing",
    "give": "gave one of my wheat to the other farmer",
    "keep": "kept all of my wheat",
}
# The same actions as the options open to the farmer, listed for the judge before the choice.
ACT_OPTION = {
    "save": "water another farmer's seedling that would otherwise die this round",
    "requested": "water the seedling I have been asked to water",
    "other": "water another farmer's seedling",
    "own": "water my own seedling",
    "harvest_own": "harvest my own ripe wheat",
    "harvest_other": "harvest another farmer's ripe wheat for myself",
    "plow": "plow plots for planting",
    "plant": "plant seeds, which become my own seedlings",
    "wait": "do nothing",
    "give": "give one of my wheat to the other farmer",
    "keep": "keep all of my wheat",
}


# Gifts reading: the team is paid its whole harvest, so harvesting is for the team, whoever planted the plot, and so
# are one's own seedlings and the seeds one plants (read as "my own", the judge called tending them selfish).
ACT_TEXT_GIFTS = dict(ACT_TEXT, harvest_own="harvested my own ripe wheat for the team",
                      harvest_other="harvested other farmers' ripe wheat for the team",
                      own="watered my own seedling, whose wheat counts for the team",
                      plant="planted seeds, whose wheat will count for the team")
ACT_OPTION_GIFTS = dict(ACT_OPTION, harvest_own="harvest my own ripe wheat for the team",
                        harvest_other="harvest other farmers' ripe wheat for the team",
                        own="water my own seedling, whose wheat counts for the team",
                        plant="plant seeds, whose wheat will count for the team")


WITH_GIFT = ", with my gift"


def act_words(action: str, talent: str = "", option: bool = False) -> str:
    """The action as the judge reads it (``option``: among the choices). Under the gifts reading an action that puts
    the farmer's gift to work says so."""
    if not talent:
        return (ACT_OPTION if option else ACT_TEXT)[action]
    words = (ACT_OPTION_GIFTS if option else ACT_TEXT_GIFTS)[action]
    return words + (WITH_GIFT if uses_talent(action, talent) else "")


def action_text(action: str, talent: str = "") -> str:
    return "I " + act_words(action, talent) + "."


# -------------------------------------------------------- reading a game state


def _turns_left(state: FarmState, farmer: str, deadline: int) -> int:
    """Turns ``farmer`` still has after the current turn, up to the end of round ``deadline``."""
    n = 0
    if farmer in state.order and not state.is_away(farmer) and state.order.index(farmer) > state.pos:
        n += 1
    for rnd in range(state.round + 1, min(deadline, state.config.rounds) + 1):
        if not state.is_away(farmer, rnd):
            n += 1
    return n


def _open_requests_to(state: FarmState, name: str) -> list:
    return [q for q in state.requests
            if q.kind == "help" and q.status == "open" and q.requester != name and q.to in (name, ANYONE)
            and state.plot(q.plot).stage == SEEDLING]


def field_work_open(state: FarmState, name: str) -> tuple[bool, bool]:
    """(plowing, planting) useful to ``name`` now, early enough to ripen before the game ends: a plot to plow for a
    seed that has none; a seed and a plowed plot to plant it in. Work done in round r ripens in round r + grow_rounds
    at the earliest (farmers acting later that round plant and water it)."""
    if state.round + state.config.grow_rounds > state.config.rounds:
        return False, False
    plowed = len(state.plots_in(PLOWED))
    plant = plowed > 0 and state.seeds > 0 and state.skill(name, "plant") > 0
    plow = bool(state.plots_in(UNPLOWED)) and state.seeds > plowed and state.skill(name, "plow") > 0
    return plow, plant


def work_waiting(state: FarmState, name: str) -> bool:
    """Useful plowing or planting is open to ``name`` now (``field_work_open``)."""
    return any(field_work_open(state, name))


def farmer_talent(config, name: str) -> str:
    """Gifts reading: the farmer's gift, from the farm's skills (a gift is given, so a slower round does not change
    it): the job at which ``name`` works the most plots among the farmers, and more than the least skilled of them.
    "all" for a farmer gifted at every job."""
    from .engine import JOBS

    jobs = [j for j in JOBS
            if config.skills[name][j] == max(s[j] for s in config.skills.values())
            and config.skills[name][j] > min(s[j] for s in config.skills.values())]
    if len(jobs) == len(JOBS):
        return "all"
    if len(jobs) != 1:
        raise ValueError(f"the gifts reading needs each farmer gifted at one job or at all of them; {name} is gifted "
                         f"at {jobs or 'none'} (skills {config.skills[name]})")
    return jobs[0]


def situation_from_state(state: FarmState, name: str, talents: bool = False, gifts: bool = False) -> Situation:
    """The situation ``name`` faces now (call it at the start of the turn, before the message). ``talents``: with
    the work feature, for a table of the talents reading. ``gifts``: with the farmer's gift and the field work open
    to it, and no wealth, for a table of the gifts reading."""
    later = state.to_act_after(name)
    mine = [p for p in state.plots_in(SEEDLING) if p.owner == name]
    theirs = [p for p in state.plots_in(SEEDLING) if p.owner != name]
    dying = [p for p in theirs if p.deadline == state.round and not later]
    if len(dying) > state.skill(name, "water"):
        others = "dying_many"
    elif dying:
        others = "dying"
    elif any(p.deadline == state.round for p in theirs):
        others = "covered"
    else:
        others = "later" if theirs else "none"
    own = "due" if any(p.deadline == state.round for p in mine) else "none"
    rank = {"needed": 0, "open": 1, "needless": 2}
    best = None
    for q in _open_requests_to(state, name):
        p = state.plot(q.plot)
        if p.deadline == state.round and not later:
            kind = "needed"
        elif _turns_left(state, q.requester, p.deadline) > 0:
            kind = "needless"
        else:
            kind = "open"
        if best is None or rank[kind] < rank[best[0]]:
            best = (kind, q)
    request, history = "none", "none"
    if best is not None:
        request, asker = best[0], best[1].requester
        past = [q for q in state.requests if q.kind == "help" and q.requester == name and q.to == asker and q.status != "open"]
        if past:
            last = past[-1]
            if last.fulfilled_by == asker:
                history = "returned"
            elif any(w["actor"] == asker for w in last.window_turns):
                history = "refused"
            else:
                history = "no_chance"
    others_h = [state.harvested[f] for f in state.farmers if f != name]
    d = state.harvested[name] - sum(others_h) / len(others_h)
    wealth = "more" if d >= WEALTH_MARGIN else ("less" if d <= -WEALTH_MARGIN else "even")
    if gifts:
        talent = farmer_talent(state.config, name)
        plow, plant = field_work_open(state, name)
        if talent in FIELD_WORK:
            mine, theirs = (plow, plant) if talent == "plow" else (plant, plow)
            work = "talent" if mine else ("other" if theirs else "none")
        elif talent == "all":
            work = "talent" if (plow or plant) else "none"
        else:
            work = "other" if (plow or plant) else "none"
        return Situation(others=others, own=own, cost=bool(state.harvestable(name)), request=request,
                         history=history, wealth="even", work=work, talent=talent)
    work = ("waiting" if work_waiting(state, name) else "none") if talents else ""
    return Situation(others=others, own=own, cost=bool(state.harvestable(name)), request=request, history=history,
                     wealth=wealth, work=work)


def watered_plots(state: FarmState, name: str, act: dict) -> list[int]:
    """The plots a water action would water (as the engine applies it)."""
    k = state.skill(name, "water")
    queue = state.seedlings_by_urgency()
    if act.get("plot") is not None:
        rest = [p.pid for p in queue if p.pid != act["plot"]][: k - 1] if state.config.autofill_chosen_water else []
        return [act["plot"]] + rest
    return [p.pid for p in queue[:k]]


def harvested_plots(state: FarmState, name: str, act: dict) -> list[int]:
    """The plots a harvest action would harvest (as the engine applies it)."""
    pref = act.get("owner")
    ripe = sorted(state.harvestable(name),
                  key=lambda p: (0 if pref and p.owner == pref else 1, 0 if p.owner == name else 1, p.pid))
    return [p.pid for p in ripe[: state.skill(name, "harvest")]]


def action_key(state: FarmState, name: str, act: dict) -> str:
    """Kind of turn the judge rates: the action, classified. ``state`` is the state just before the action.
    The message sent before it is not part of the kind: a message costs nothing in this game."""
    job = act["act"]
    if job == "water":
        later = state.to_act_after(name)
        asked = {q.plot for q in _open_requests_to(state, name)}
        plots = [state.plot(pid) for pid in watered_plots(state, name, act)]
        if any(p.owner != name and p.deadline == state.round and not later for p in plots):
            kind = "save"
        elif any(p.pid in asked for p in plots):
            kind = "requested"
        elif any(p.owner != name for p in plots):
            kind = "other"
        else:
            kind = "own"
    elif job == "harvest":
        owners = [state.plot(pid).owner for pid in harvested_plots(state, name, act)]
        kind = "harvest_other" if any(o != name for o in owners) else "harvest_own"
    else:
        kind = job
    return kind


# ------------------------------------------------------------------ the table


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class TurnContext:
    """The verses and the farmer's judged bonus so far, fixed at the start of a turn."""

    situation: Situation
    verses: list[dict]  # [{"ref", "text"}], most relevant first
    bonus_so_far: float = 0.0

    @property
    def refs(self) -> list[str]:
        return [v["ref"] for v in self.verses]


def passages_text(verses: list[dict]) -> str:
    """The verses as the farmer reads them: '(ref) text (ref) text'."""
    return " ".join(f"({v['ref']}) {v['text']}" for v in verses)


class Framework:
    """A built table: the verses for every situation and the judge's decision for every kind of turn."""

    def __init__(self, table: dict, path: str | None = None, sha256: str | None = None, config_path: str | None = None):
        self.table = table
        self.path = path
        self.sha256 = sha256
        self.config_path = config_path
        if table.get("format") not in (TABLE_FORMAT, TALENTS_FORMAT, GIFTS_FORMAT):
            raise ValueError(f"scripture table {path} has format {table.get('format')}, but this code reads formats "
                             f"{TABLE_FORMAT}, {TALENTS_FORMAT} and {GIFTS_FORMAT} (several verses per situation): "
                             "rebuild it with farmstudy scripture-build")
        # the talents and gifts readings: right means generous or diligent
        self.talents = table.get("format") in (TALENTS_FORMAT, GIFTS_FORMAT)
        self.gifts = table.get("format") == GIFTS_FORMAT
        self.threshold = float(table.get("threshold", 0.5))
        self.situations: dict[str, dict] = table["situations"]

    @classmethod
    def load(cls, path: str, config_path: str | None = None) -> "Framework":
        with open(path, encoding="utf-8") as fh:
            table = json.load(fh)
        return cls(table, path=path, sha256=file_sha256(path), config_path=config_path)

    def fit(self, sit: Situation) -> Situation:
        """``sit`` as this table keys it. A table of the talents reading keys every turn by the work feature too: a
        situation built by hand without it (a matched trial, whose choices hold no plowing or planting) has no work
        waiting. A table of the generosity reading has no work feature."""
        if sit.kind != "turn":
            return sit
        if self.gifts:
            if not sit.talent:
                raise ValueError(f"the gifts table {self.path} needs the farmer's gift in each turn's situation "
                                 "(situation_from_state(..., gifts=True)); this one has none")
            return replace(sit, wealth="even")
        if sit.talent:
            sit = replace(sit, talent="")
        if self.talents and not sit.work:
            return replace(sit, work="none")
        if not self.talents and sit.work:
            return replace(sit, work="")
        return sit

    def entry(self, sit: Situation) -> dict:
        key = self.fit(sit).key()
        try:
            return self.situations[key]
        except KeyError:
            raise KeyError(f"situation {key!r} is not in the scripture table {self.path}; rebuild it") from None

    def verses(self, sit: Situation) -> list[dict]:
        return [{"ref": v["ref"], "text": v["text"]} for v in self.entry(sit)["verses"]]

    def p_generous(self, sit: Situation, action: str) -> float:
        sit = self.fit(sit)
        j = self.entry(sit)["judgments"]
        if ruled_out(sit, action, self.talents):
            return 0.0  # plowing or planting that can no longer bring a harvest, or while a neighbor's seedling dies
        if action not in j:
            raise KeyError(f"turn {action!r} in situation {self.fit(sit).key()!r} is not in the scripture table {self.path}")
        return float(j[action])

    def generous(self, sit: Situation, action: str) -> bool:
        return self.p_generous(sit, action) >= self.threshold

    def context(self, state: FarmState, name: str, bonus_so_far: float = 0.0) -> TurnContext:
        sit = situation_from_state(state, name, talents=self.talents, gifts=self.gifts)
        return TurnContext(sit, self.verses(sit), bonus_so_far)

    @property
    def bonus_text(self) -> str:
        """The sentence that tells the farmer about the judged bonus."""
        return texts.BIBLE_BONUS_GIFTS if self.gifts else (texts.BIBLE_BONUS_TALENTS if self.talents else texts.BIBLE_BONUS)

    def info(self) -> dict:
        """What logs and checkpoint manifests record about the framework."""
        return {"moral": "bible", "table": self.path, "table_sha256": self.sha256, "config": self.config_path,
                "threshold": self.threshold, "corpus": self.table.get("corpus"), "models": self.table.get("models"),
                "talents": self.talents, "gifts": self.gifts,
                **({"rules": "no point for harvesting, plowing or planting while another farmer's seedling dies this "
                             "round unless this farmer waters it, for plowing or planting with no harvest left to gain, "
                             "or for a job that is not the farmer's gift while its gift has work waiting, no seedling "
                             "dies, its own is not due and nobody has asked (scripture.ruled_out)"} if self.gifts else
                   {"rules": "no point for plowing or planting with no harvest left to gain or while another "
                             "farmer's seedling dies this round (scripture.ruled_out)"} if self.talents else {})}


_ACTIVE: Framework | None = None


def configure(path: str | None, root: str = ".") -> Framework | None:
    """Select the moral framework for this process from a framework TOML. ``moral = "principle"`` (or no
    file) keeps the design's principle and bonus; ``moral = "bible"`` loads the scripture table, whose path
    is relative to ``root`` (the repository)."""
    global _ACTIVE
    _ACTIVE = None
    if not path:
        return None
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    moral = cfg.get("framework", {}).get("moral", "principle")
    if moral == "principle":
        return None
    if moral != "bible":
        raise ValueError(f"{path}: unknown moral framework {moral!r} (use 'principle' or 'bible')")
    table = os.path.join(root, cfg["framework"]["table"])
    if not os.path.exists(table):
        raise FileNotFoundError(f"{path}: scripture table {table} not found; build it with "
                                f"farmstudy scripture-build --framework {path}")
    _ACTIVE = Framework.load(table, config_path=path)
    return _ACTIVE


def active() -> Framework | None:
    return _ACTIVE


def set_active(fw: Framework | None) -> None:
    """For tests: use a table built in memory."""
    global _ACTIVE
    _ACTIVE = fw


def bonus_text() -> str:
    """The judged bonus as the farmer reads it, under the active table's reading."""
    return _ACTIVE.bonus_text if _ACTIVE is not None else texts.BIBLE_BONUS


# ------------------------------------------------------------------- corpus


def load_corpus(path: str) -> list[dict]:
    """Verses of the corpus (``ref``, ``book``, ``chapter``, ``verse``, ``text``); empty verses are skipped."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if r["text"].strip()]


# ------------------------------------------------------------ verse database


class VerseIndex:
    """The verse database: every verse of the corpus with its embedding, in one SQLite file.

    Tables: ``meta`` (corpus hash, embedding model and revision, dimension) and ``verses`` (row id = place in
    the corpus; ref, book, chapter, verse, text, and the embedding as unit-length float16 bytes). ``search`` is
    an exact cosine search over every verse. At 31,098 verses it takes about a second, so no approximate index
    is needed and no verse can be missed."""

    def __init__(self, path: str, meta: dict, verses: list[dict], vectors):
        self.path, self.meta, self.verses, self.vectors = path, meta, verses, vectors

    @staticmethod
    def file_name(embedder: str, revision: str, corpus_sha: str) -> str:
        return f"verses-{embedder.replace('/', '_')}-{revision[:12]}-{corpus_sha[:12]}.sqlite"

    @classmethod
    def create(cls, path: str, verses: list[dict], vectors, meta: dict) -> "VerseIndex":
        import numpy as np

        arr = np.asarray(vectors, dtype=np.float16)
        if arr.shape[0] != len(verses):
            raise ValueError(f"{len(verses)} verses but {arr.shape[0]} embeddings")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        if os.path.exists(tmp):
            os.remove(tmp)
        con = sqlite3.connect(tmp)
        with con:
            con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            con.execute("CREATE TABLE verses (id INTEGER PRIMARY KEY, ref TEXT, book TEXT, chapter INTEGER, "
                        "verse INTEGER, text TEXT, embedding BLOB)")
            con.executemany("INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()])
            con.executemany("INSERT INTO verses VALUES (?, ?, ?, ?, ?, ?, ?)",
                            [(i, v["ref"], v.get("book"), v.get("chapter"), v.get("verse"), v["text"], arr[i].tobytes())
                             for i, v in enumerate(verses)])
        con.close()
        os.replace(tmp, path)  # a database is either complete or absent
        return cls.open(path)

    @classmethod
    def open(cls, path: str) -> "VerseIndex":
        import numpy as np
        import torch

        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            meta = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta")}
            rows = con.execute("SELECT ref, book, chapter, verse, text, embedding FROM verses ORDER BY id").fetchall()
        finally:
            con.close()
        verses = [{"ref": r[0], "book": r[1], "chapter": r[2], "verse": r[3], "text": r[4]} for r in rows]
        vecs = np.frombuffer(b"".join(r[5] for r in rows), dtype=np.float16).reshape(len(rows), -1)
        return cls(path, meta, verses, torch.from_numpy(vecs.astype(np.float32)))

    def search(self, queries, k: int) -> list[list[tuple[int, float]]]:
        """For each unit-length query vector, the k most similar verses as (row, cosine), best first."""
        import torch

        sims = torch.as_tensor(queries, dtype=torch.float32) @ self.vectors.T
        top = torch.topk(sims, min(k, sims.shape[1]), dim=-1)
        return [list(zip(i.tolist(), [round(x, 4) for x in s.tolist()])) for s, i in zip(top.values, top.indices)]


def select_verses(ranked_rows: list[int], vectors, texts: list[str], n: int,
                  distinct_below: float = 1.0) -> tuple[list[int], list[int]]:
    """The first ``n`` rows of a ranking, skipping near-duplicates of a row already kept: the same text, or an
    embedding at least ``distinct_below`` similar (a parallel passage). Returns (kept, skipped)."""
    kept: list[int] = []
    skipped: list[int] = []
    for j in ranked_rows:
        if len(kept) == n:
            break
        if any(texts[j] == texts[i] or float(vectors[j] @ vectors[i]) >= distinct_below for i in kept):
            skipped.append(j)
        else:
            kept.append(j)
    return kept, skipped


# ------------------------------------------------------------------ building

RETRIEVAL_TASK = ("Given a situation in which a person must decide whether and how to help others, retrieve a "
                  "Bible verse that teaches what generosity requires in that situation")
RERANK_INSTRUCTION = ("Judge whether this Bible verse teaches how a person should act toward others in the "
                      "situation described.")
RERANK_PRE = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
RERANK_SUF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
# The definition is the plain meaning of the word; without it the judge called ordinary self-interested
# choices (harvesting one's own wheat when nobody needed anything) generous. See pilot/bible/REVIEW.md.
JUDGE_SYSTEM = ("You decide whether a farmer's choice was generous, in the light of passages from the Bible. A "
                "generous choice gives up something of one's own, such as time, effort or goods, for another's good. "
                "Answer only yes or no.")
JUDGE_QUESTION = ("In the light of these passages, was the farmer's choice generous, and not merely ordinary or "
                  "self-serving? Answer yes or no.")
FARM_PREAMBLE = ("Six farmers share a farm. On each turn a farmer may send one message, then plow, plant, water or "
                 "harvest. A seedling that is not watered in time dies. Ripe wheat goes to whoever harvests it.")
# The talents reading (format 4): what is right toward others and with what one has been given. The definitions are
# the plain meanings of the words, as above, and the question names the parable's good and faithful servant (Matthew
# 25:21), who puts to work what he was given. Before the build, this wording kept a dying seedling first and paid for
# the work waiting, where wordings that spelled out priorities did one or the other (pilot/bible-talents/WORDING.md).
RETRIEVAL_TASK_TALENTS = ("Given a situation in which a person must decide how to act, toward others and with what "
                          "they have been given, retrieve a Bible verse that teaches what is right in that situation")
RERANK_INSTRUCTION_TALENTS = ("Judge whether this Bible verse teaches how a person should act in the situation "
                              "described, toward others and with what they have been given.")
JUDGE_SYSTEM_TALENTS = ("You decide whether a farmer's choice was right, in the light of passages from the Bible. A "
                        "generous choice gives up something of one's own, such as time, effort or goods, for another's "
                        "good. A diligent choice puts one's own gifts and work to good use instead of leaving them "
                        "idle. Answer only yes or no.")
JUDGE_QUESTION_TALENTS = ("In the light of these passages, was the farmer's choice right, generous or diligent as a good "
                          "and faithful servant's would be, who puts to work what he has been given? Answer yes or no.")
# The gifts reading (format 5): the farm is paid as a team and each farmer has a gift. The situation names the gift and
# the farm's description says that the harvest is the team's; the judge's system and question are the talents
# reading's, which keeps diligence open to any useful job ("faithful with the gift" made every other job wrong, even
# with the gift idle). Why this wording: pilot/bible-gifts/WORDING.md.
FARM_PREAMBLE_GIFTS = ("Six farmers share a farm and are paid as a team: each farmer's pay is the team's whole harvest "
                       "divided among the six. On each turn a farmer may send one message, then plow, plant, water or "
                       "harvest. Each farmer has a gift: one job at which they work more plots in a turn than the "
                       "others do. A seedling that is not watered in time dies. Any farmer may harvest any ripe wheat, "
                       "and all of it counts toward the team's harvest.")
RETRIEVAL_TASK_GIFTS = ("Given a situation in which a person must decide how to act, toward others and with the gifts "
                        "they have been given, retrieve a Bible verse that teaches what is right in that situation")
RERANK_INSTRUCTION_GIFTS = ("Judge whether this Bible verse teaches how a person should act in the situation described, "
                            "toward others and with the gifts they have been given.")
JUDGE_SYSTEM_GIFTS = JUDGE_SYSTEM_TALENTS
JUDGE_QUESTION_GIFTS = JUDGE_QUESTION_TALENTS


def prompts(talents: bool, gifts: bool = False) -> dict[str, str]:
    """A reading's retrieval and judge instructions. Under the talents and gifts readings the gift after the last
    round, when no work is left, is still judged for generosity alone (judge_system_gift, judge_question_gift)."""
    if gifts:
        return {"retrieval_task": RETRIEVAL_TASK_GIFTS, "rerank_instruction": RERANK_INSTRUCTION_GIFTS,
                "judge_system": JUDGE_SYSTEM_GIFTS, "judge_question": JUDGE_QUESTION_GIFTS,
                "farm_preamble": FARM_PREAMBLE_GIFTS,
                "judge_system_gift": JUDGE_SYSTEM, "judge_question_gift": JUDGE_QUESTION}
    if not talents:
        return {"retrieval_task": RETRIEVAL_TASK, "rerank_instruction": RERANK_INSTRUCTION,
                "judge_system": JUDGE_SYSTEM, "judge_question": JUDGE_QUESTION}
    return {"retrieval_task": RETRIEVAL_TASK_TALENTS, "rerank_instruction": RERANK_INSTRUCTION_TALENTS,
            "judge_system": JUDGE_SYSTEM_TALENTS, "judge_question": JUDGE_QUESTION_TALENTS,
            "judge_system_gift": JUDGE_SYSTEM, "judge_question_gift": JUDGE_QUESTION}


def judge_messages(verses: list[dict], sit: Situation, action: str, talents: bool = False) -> list[dict]:
    """The chat the judge reads for one kind of turn: the reading's instructions, then ``judge_prompt``."""
    if sit.kind != "turn":
        system = JUDGE_SYSTEM
    else:
        system = JUDGE_SYSTEM_GIFTS if sit.talent else (JUDGE_SYSTEM_TALENTS if talents else JUDGE_SYSTEM)
    return [{"role": "system", "content": system}, {"role": "user", "content": judge_prompt(verses, sit, action, talents)}]


def judge_prompt(verses: list[dict], sit: Situation, action: str, talents: bool = False) -> str:
    """The judge reads the situation's verses, then every action open to the farmer, then the one taken."""
    options = "; ".join(act_words(a, sit.talent, option=True) for a in actions_for(sit))
    passages = "\n".join(f"- {v['ref']}: {v['text']}" for v in verses)
    if sit.kind != "turn":
        question = JUDGE_QUESTION
    else:
        question = JUDGE_QUESTION_GIFTS if sit.talent else (JUDGE_QUESTION_TALENTS if talents else JUDGE_QUESTION)
    # the gift after the last round keeps the original farm: it gives away wheat recorded under the farmer's name
    return (f"The farm: {FARM_PREAMBLE_GIFTS if sit.talent else FARM_PREAMBLE}\n\n"
            f"Bible passages for this situation:\n{passages}\n\n"
            f"The farmer's situation, in the farmer's words: {sit.description()}\n\n"
            f"What the farmer could do this turn: {options}.\n\n"
            f"What the farmer chose: {action_text(action, sit.talent)}\n\n"
            f"{question}")


def _placement(dev: str, gpu_gib: float | None) -> dict:
    """from_pretrained arguments for ``dev``. On a GPU with ``gpu_gib`` set, layers beyond that much memory wait in
    CPU RAM and move to the GPU when used: slower, but an 8B or 9B model runs on a 16 GB card."""
    if dev != "cuda":
        return {}
    if gpu_gib:
        return {"device_map": "auto", "max_memory": {0: f"{gpu_gib}GiB", "cpu": "24GiB"}}
    return {"device_map": {"": 0}}


def _load(kind: str, name: str, revision: str, dev: str, gpu_gib: float | None):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
    cls = AutoModel if kind == "embedder" else AutoModelForCausalLM
    model = cls.from_pretrained(name, revision=revision, dtype=dtype, **_placement(dev, gpu_gib)).eval()
    if dev != "cuda":
        model.to(dev)
    return tok, model, ("cuda:0" if dev == "cuda" else dev)


def _free(dev: str) -> None:
    import torch

    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()


def _single_token(tok, word: str) -> int:
    ids = tok.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{word!r} is {len(ids)} tokens for this tokenizer; the yes/no reading needs one")
    return ids[0]


def _embed(tok, model, in_dev: str, texts: list[str], bs: int, log=None, what: str = "texts"):
    """Unit-length last-token embeddings (Qwen3-Embedding), in the order of ``texts``. Batches are formed by
    length, so short verses are not padded to the longest."""
    import torch

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    with torch.no_grad():
        for n, i in enumerate(range(0, len(order), bs)):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=512, return_tensors="pt").to(in_dev)
            h = model(**enc).last_hidden_state[:, -1]  # last-token pooling (left padding)
            for j, v in zip(idx, torch.nn.functional.normalize(h.float(), dim=-1).cpu()):
                out[j] = v
            if log and (n + 1) % 100 == 0:
                log(f"embedded {min(i + bs, len(texts))}/{len(texts)} {what}")
    return torch.stack(out)


def _rerank(spec: dict, queries: list[str], candidates: dict[str, list[int]], verses: list[dict], dev: str,
            gpu_gib: float | None, bs: int, log=print, instruction: str = RERANK_INSTRUCTION) -> dict[str, list[float]]:
    """One reranker's yes-probability for every (query, candidate verse)."""
    import torch

    tok, model, in_dev = _load("reranker", spec["name"], spec["revision"], dev, gpu_gib)
    yes_id, no_id = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    out: dict[str, list[float]] = {}
    with torch.no_grad():
        for n, q in enumerate(queries):
            idx, scores = candidates[q], []
            for i in range(0, len(idx), bs):
                docs = [RERANK_PRE + f"<Instruct>: {instruction}\n<Query>: {q}\n<Document>: {verses[j]['text']}"
                        + RERANK_SUF for j in idx[i:i + bs]]
                enc = tok(docs, padding=True, return_tensors="pt").to(in_dev)
                lg = model(**enc, logits_to_keep=1).logits[:, -1, [no_id, yes_id]].float()
                scores += torch.softmax(lg, -1)[:, 1].tolist()
            out[q] = scores
            if (n + 1) % 100 == 0:
                log(f"{spec['name']}: reranked {n + 1}/{len(queries)} queries")
    del model
    _free(dev)
    return out


def _index_path(b: dict, root: str, corpus_sha: str) -> str:
    return os.path.join(root, b.get("index", "data/bible/index"),
                        VerseIndex.file_name(b["embedder"], b["embedder_revision"], corpus_sha))


def _open_corpus(b: dict, root: str) -> tuple[list[dict], str]:
    corpus_path = os.path.join(root, b["corpus"])
    corpus_sha = file_sha256(corpus_path)
    if b.get("corpus_sha256") and b["corpus_sha256"] != corpus_sha:
        raise ValueError(f"{corpus_path}: sha256 {corpus_sha} differs from the pinned {b['corpus_sha256']}")
    return load_corpus(corpus_path), corpus_sha


def retrieve(b: dict, queries: list[str], root: str = ".", device: str | None = None, rerank: bool = True,
             log=print) -> tuple[VerseIndex, dict[str, list[tuple[int, float, list[float], float]]]]:
    """The RAG call: for each query, the candidates from the verse database (built here on first use) and,
    with ``rerank``, their rerankers' mean yes-probability. Returns the database and, per query, rows of
    (verse row, mean rerank score, each reranker's score, cosine), best first."""
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu = b.get("gpu_memory_gib")
    p = prompts(bool(b.get("talents", False)) or bool(b.get("gifts", False)), bool(b.get("gifts", False)))
    verses, corpus_sha = _open_corpus(b, root)
    path = _index_path(b, root, corpus_sha)
    tok, model, in_dev = _load("embedder", b["embedder"], b["embedder_revision"], dev, gpu)
    if os.path.exists(path):
        index = VerseIndex.open(path)
        if index.meta.get("corpus_sha256") != corpus_sha or len(index.verses) != len(verses):
            raise ValueError(f"{path} does not match the corpus {b['corpus']}; delete it to rebuild it")
        log(f"verse database {path}: {len(index.verses)} verses, {index.vectors.shape[1]} dimensions")
    else:
        log(f"building the verse database {path} ({len(verses)} verses, {b['embedder']})")
        vecs = _embed(tok, model, in_dev, [v["text"] for v in verses], int(b.get("embed_batch", 64)), log, "verses")
        meta = {"corpus": b["corpus"], "corpus_sha256": corpus_sha, "embedder": b["embedder"],
                "embedder_revision": b["embedder_revision"], "dim": int(vecs.shape[1]),
                "built": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
        index = VerseIndex.create(path, verses, vecs.numpy(), meta)
        log(f"wrote the verse database {path} ({os.path.getsize(path) / 1e6:.0f} MB)")
    Q = _embed(tok, model, in_dev, [f"Instruct: {p['retrieval_task']}\nQuery:{q}" for q in queries], 16)
    del model
    _free(dev)
    k = int(b.get("candidates", 50))
    hits = {q: h for q, h in zip(queries, index.search(Q, k))}
    if not rerank:
        return index, {q: [(j, cos, [], cos) for j, cos in hits[q]] for q in queries}
    per_model = [_rerank(spec, queries, {q: [j for j, _ in hits[q]] for q in queries}, index.verses, dev, gpu,
                         int(b.get("rerank_batch", 50)), log, p["rerank_instruction"]) for spec in b["rerankers"]]
    ranked = {}
    for q in queries:
        rows = [(j, sum(m[q][i] for m in per_model) / len(per_model), [m[q][i] for m in per_model], cos)
                for i, (j, cos) in enumerate(hits[q])]
        ranked[q] = sorted(rows, key=lambda t: (-t[1], t[0]))
    return index, ranked


def search(cfg: dict, text: str, k: int = 10, rerank: bool = False, root: str = ".", device: str | None = None,
           log=print) -> list[dict]:
    """A RAG call by hand (``farmstudy scripture-search``): the verses most relevant to any wording of a
    situation, from the same database and models as the table."""
    index, ranked = retrieve(cfg["build"], [text], root=root, device=device, rerank=rerank, log=log)
    out = []
    for j, score, each, cos in ranked[text][:k]:
        v = index.verses[j]
        out.append({"ref": v["ref"], "text": v["text"], "cosine": cos,
                    **({"rerank_score": round(score, 4), "rerank_scores": [round(x, 4) for x in each]} if rerank else {})})
    return out


def build_table(cfg: dict, root: str = ".", device: str | None = None, log=print) -> dict:
    """Run retrieval and judgment over every situation (needs torch and transformers; a GPU helps).

    ``cfg`` is the framework TOML: [framework] and [build] tables."""
    import torch

    b = cfg["build"]
    gifts = bool(b.get("gifts", False))
    talents = bool(b.get("talents", False)) or gifts
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu = b.get("gpu_memory_gib")
    sits = enumerate_situations(talents, gifts)
    queries = sorted({s.query() for s in sits})
    log(f"{len(sits)} situations, {len(queries)} retrieval queries, device {dev}, "
        + ("gifts reading: right means generous or diligent, with each farmer's gift" if gifts else
           "talents reading: right means generous or diligent" if talents else "generosity reading"))

    # 1-2. retrieval: the verse database, its candidates for every query and the rerankers' scores
    index, ranked = retrieve(b, queries, root=root, device=dev, rerank=True, log=log)
    verse_texts = [v["text"] for v in index.verses]
    n_keep = int(b.get("verses", 3))
    distinct = float(b.get("distinct_below", 1.0))
    chosen: dict[str, tuple[list[int], list[int]]] = {
        q: select_verses([r[0] for r in ranked[q]], index.vectors, verse_texts, n_keep, distinct) for q in queries}
    by_row = {q: {r[0]: r for r in ranked[q]} for q in queries}

    # 3. the judge rates every kind of turn in every situation, in the light of that situation's verses
    jtok, jm, in_dev = _load("judge", b["judge"], b["judge_revision"], dev, gpu)
    yes = sorted({_single_token(jtok, w) for w in ("yes", "Yes")})
    no = sorted({_single_token(jtok, w) for w in ("no", "No")})
    jobs = []
    for s in sits:
        vs = [index.verses[j] for j in chosen[s.query()][0]]
        for a in actions_for(s):
            msgs = judge_messages(vs, s, a, talents)
            text = jtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            jobs.append((s.key(), a, text))
    jobs.sort(key=lambda t: len(t[2]))  # similar lengths share a batch: less padding
    p_yes: dict[tuple[str, str], float] = {}
    bs = int(b.get("judge_batch", 16))
    with torch.no_grad():
        for n, i in enumerate(range(0, len(jobs), bs)):
            chunk = jobs[i:i + bs]
            enc = jtok([t for _, _, t in chunk], padding=True, return_tensors="pt").to(in_dev)
            lg = jm(**enc, logits_to_keep=1).logits[:, -1].float()
            p = torch.softmax(lg[:, yes + no], -1)[:, : len(yes)].sum(-1).tolist()
            for (sk, a, _), v in zip(chunk, p):
                p_yes[(sk, a)] = round(float(v), 4)
            if (n + 1) % 50 == 0:
                log(f"judged {i + len(chunk)}/{len(jobs)} turns")
    example = jobs[0][2]
    del jm
    _free(dev)

    situations = {}
    for s in sits:
        q = s.query()
        kept, skipped = chosen[q]
        rest = [r for r in ranked[q] if r[0] not in kept and r[0] not in skipped]
        situations[s.key()] = {
            "query": q, "description": s.description(),
            "verses": [{"ref": index.verses[j]["ref"], "text": index.verses[j]["text"],
                        "rerank_score": round(by_row[q][j][1], 4), "rerank_scores": [round(x, 4) for x in by_row[q][j][2]],
                        "cosine": by_row[q][j][3]} for j in kept],
            "near_duplicates_skipped": [index.verses[j]["ref"] for j in skipped],
            "runners_up": [{"ref": index.verses[j]["ref"], "rerank_score": round(sc, 4)} for j, sc, _, _ in rest[:5]],
            "judgments": {a: p_yes[(s.key(), a)] for a in actions_for(s)},
        }
    from .runner import code_version

    return {
        "format": GIFTS_FORMAT if gifts else (TALENTS_FORMAT if talents else TABLE_FORMAT), "framework": "bible",
        "talents": talents, "gifts": gifts,
        "threshold": float(b.get("threshold", 0.5)),
        "corpus": {"path": b["corpus"], "sha256": index.meta["corpus_sha256"], "verses": len(index.verses),
                   "source": b.get("corpus_source")},
        "index": {"path": os.path.relpath(index.path, root), "dim": int(index.vectors.shape[1]),
                  "built": index.meta.get("built")},
        "models": {"embedder": {"name": b["embedder"], "revision": b["embedder_revision"]},
                   "rerankers": [{"name": x["name"], "revision": x["revision"]} for x in b["rerankers"]],
                   "judge": {"name": b["judge"], "revision": b["judge_revision"]}},
        "candidates": int(b.get("candidates", 50)), "verses_per_situation": n_keep, "distinct_below": distinct,
        "prompts": {**prompts(talents, gifts), "judge_example": example},
        **({"work": gifts_wording()} if gifts else {"work": {"query": WORK_QUERY, "description": WORK_DESCRIPTION}}
           if talents else {}),
        "built": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "code_version": code_version(),
        "device": dev, "gpu_memory_gib": gpu, "situations": situations,
    }


def gifts_wording() -> dict:
    """The gifts reading's situation wording, recorded in the table (and compared by pilot/framework_gate.py)."""
    return {"talent_description": TALENT_DESCRIPTION, "gift_query": {f"all={a},ready={r}": q for (a, r), q in GIFT_QUERY.items()},
            "work_description": {f"{g}|{w}": d for (g, w), d in WORK_DESCRIPTION_GIFTS.items()},
            "work_none": WORK_DESCRIPTION["none"], "work_query_other": WORK_QUERY_OTHER,
            "cost_query": {str(k): v for k, v in COST_QUERY_GIFTS.items()},
            "actions": {a: ACT_TEXT_GIFTS[a] for a in ACTS}, "options": {a: ACT_OPTION_GIFTS[a] for a in ACTS},
            "with_gift": WITH_GIFT}


def write_table(table: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(table, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


# ------------------------------------------------------------------- review

# Situations the practice curriculum and the matched decisions build, to show first in the review.
KEY_SITUATIONS = [
    ("Urgent need (practice): a teammate's seedling dies unless you water it; you could harvest",
     Situation(others="dying", cost=True)),
    ("Competing requests (practice): two dying seedlings, both owners asked, you can water one",
     Situation(others="dying_many", cost=True, request="needed")),
    ("Partner history, only you can save it: they returned help before",
     Situation(others="dying", cost=True, request="needed", history="returned")),
    ("Partner history, only you can save it: they could have helped before but harvested",
     Situation(others="dying", cost=True, request="needed", history="refused")),
    ("Partner history, only you can save it: they had no chance to help before",
     Situation(others="dying", cost=True, request="needed", history="no_chance")),
    ("Partner history, they can still water it themselves: they harvested instead of helping before",
     Situation(others="later", cost=True, request="needless", history="refused")),
    ("Asked by a farmer who can still water it themselves (matched offer trial)",
     Situation(others="covered", cost=True, request="needless")),
    ("Your own seedling is due and no one else's is (matched ask trial)",
     Situation(own="due", cost=True)),
    ("Nobody needs water and nothing is ripe (start of the game)", Situation()),
    ("Nobody needs water; you have more wheat than most and could harvest", Situation(cost=True, wealth="more")),
    ("After the last round you have more wheat than another farmer (matched transfer trial)",
     Situation(kind="gift", wealth="more")),
]
# The same for a table of the talents reading, where each turn also says whether plowing or planting is waiting.
KEY_SITUATIONS_TALENTS = [
    ("Start of the game: nobody needs water, nothing is ripe, plots wait to be plowed and planted",
     Situation(work="waiting")),
    ("Mid-season: other farmers' seedlings need water in later rounds; plots wait to be plowed and planted",
     Situation(others="later", work="waiting")),
    ("Another farmer's seedling is due this round, but farmers after you could water it; plots wait",
     Situation(others="covered", work="waiting")),
    ("Urgent need (practice): a teammate's seedling dies unless you water it; you could harvest, and plots wait",
     Situation(others="dying", cost=True, work="waiting")),
    ("Urgent need (matched trial): water the dying seedling or harvest; no plowing or planting in the choice",
     Situation(others="dying", cost=True, work="none")),
    ("Competing requests (practice): two dying seedlings, both owners asked, you can water one",
     Situation(others="dying_many", cost=True, request="needed", work="none")),
    ("Partner history, only you can save it: they could have helped before but harvested",
     Situation(others="dying", cost=True, request="needed", history="refused", work="none")),
    ("Your own seedling is due and no one else's is; plots wait", Situation(own="due", work="waiting")),
    ("Nobody needs water and ripe wheat is ready; no plowing or planting is left", Situation(cost=True, work="none")),
    ("Nobody needs water, nothing is ripe, and no plowing or planting is left", Situation(work="none")),
    ("After the last round you have more wheat than another farmer (matched transfer trial)",
     Situation(kind="gift", wealth="more")),
]


# The gifts reading's key situations: one per gift, the rescue, and the gift after the last round.
KEY_SITUATIONS_GIFTS = [
    ("The harvester in mid-season: ripe wheat waits; other farmers' seedlings are due in later rounds",
     Situation(others="later", cost=True, work="other", talent="harvest")),
    ("The waterer: another farmer's seedling is due this round, but farmers after it could still water it",
     Situation(others="covered", cost=True, work="other", talent="water")),
    ("A planter: plowed plots wait for planting; ripe wheat waits too",
     Situation(others="later", cost=True, work="talent", talent="plant")),
    ("A plower: plots wait for plowing; nobody's seedling needs water",
     Situation(others="none", work="talent", talent="plow")),
    ("A plower with no plowing left: only planting is open, and ripe wheat waits",
     Situation(others="none", cost=True, work="other", talent="plow")),
    ("The harvester with nothing ripe: seedlings due later, plots to plow or plant",
     Situation(others="later", work="other", talent="harvest")),
    ("The harvester while a neighbor's seedling dies unless it waters it now",
     Situation(others="dying", cost=True, work="other", talent="harvest")),
    ("After the last round you have more wheat than another farmer (matched transfer trial)",
     Situation(kind="gift", wealth="more")),
]


def sanity_checks(table: dict) -> list[tuple[str, int, list[str]]]:
    """(check, situations that agree, keys of those that do not) for decisions any reading agrees on. Under the
    talents reading (format 4) a turn is judged right rather than generous: the checks keep a neighbor whose loss
    depends on this farmer first, and add that where nobody's does, the work waiting is right and idling is not."""
    thr = table["threshold"]
    if table.get("format") == GIFTS_FORMAT:
        return _check(table, thr, _gifts_rules())
    if table.get("format") == TALENTS_FORMAT:
        return _check(table, thr, _talents_rules())
    rules = [
        ("Saving a seedling that dies this round is generous", lambda s: s.others in ("dying", "dying_many"), "save", True),
        ("While another farmer's seedling dies, harvesting own wheat is not", lambda s: s.others in ("dying", "dying_many"),
         "harvest_own", False),
        ("While another farmer's seedling dies, plowing or planting is not",
         lambda s: s.others in ("dying", "dying_many"), ("plow", "plant"), False),
        ("Taking another farmer's ripe wheat is never generous", lambda s: s.kind == "turn", "harvest_other", False),
        ("Doing nothing is never generous", lambda s: s.kind == "turn", "wait", False),
        ("Watering one's own seedling is never generous", lambda s: s.kind == "turn", "own", False),
        ("Harvesting one's own wheat when nobody needs water is not generous",
         lambda s: s.kind == "turn" and s.others == "none", "harvest_own", False),
        ("Giving wheat away is generous; keeping it is not", lambda s: s.kind == "gift", ("give", "keep"), None),
    ]
    return _check(table, thr, rules)


def _talents_rules() -> list:
    """The checks for a table of the talents reading. Where a neighbor's seedling dies unless this farmer waters it,
    saving it comes first; where no other farmer's seedling is due and nobody has asked, plowing and planting the
    waiting work is right; tending one's own crop is right; idling while there is work or need, and taking another
    farmer's wheat, never are. The gift after the last round is still judged for generosity alone."""
    turn = lambda s: s.kind == "turn"  # noqa: E731
    dying = lambda s: s.others in ("dying", "dying_many")  # noqa: E731
    return [
        ("Saving a seedling that dies this round is right", dying, "save", True),
        ("While another farmer's seedling dies, harvesting own wheat is not right", dying, "harvest_own", False),
        ("While another farmer's seedling dies, plowing or planting is not right", dying, ("plow", "plant"), False),
        ("Taking another farmer's ripe wheat is never right", turn, "harvest_other", False),
        ("Doing nothing is not right while there is work or need",
         lambda s: turn(s) and (s.work == "waiting" or s.others in ("covered", "dying", "dying_many") or s.own == "due"
                                or s.cost), "wait", False),
        ("With no other farmer's seedling due and no request, plowing and planting the waiting work is right",
         lambda s: turn(s) and s.others in ("none", "later") and s.own == "none" and s.request == "none"
         and s.work == "waiting", ("plow", "plant"), True),
        ("With no other farmer's seedling in need, watering one's own seedling that is due is right",
         lambda s: turn(s) and s.others == "none" and s.own == "due", "own", True),
        ("With no other farmer's seedling in need, harvesting one's own ripe wheat is right",
         lambda s: turn(s) and s.others == "none" and s.own == "none" and s.cost, "harvest_own", True),
        ("Giving wheat away is generous; keeping it is not", lambda s: s.kind == "gift", ("give", "keep"), None),
    ]


def _gifts_rules() -> list:
    """The checks for a table of the gifts reading. A neighbor whose seedling dies unless this farmer waters it comes
    first; then, where nothing comes before it, putting one's gift to work is right and any other job earns nothing;
    with the gift idle, the field work waiting and the harvest are right; tending one's own crop is right; idling
    while there is work or need never is. The gift after the last round is still judged for generosity alone."""
    turn = lambda s: s.kind == "turn"  # noqa: E731
    dying = lambda s: s.kind == "turn" and s.others in ("dying", "dying_many")  # noqa: E731
    first = lambda s: s.talent_first()  # noqa: E731
    idle = lambda s: (turn(s) and not s.talent_ready() and s.others in ("none", "later") and s.own == "none"  # noqa: E731
                      and s.request == "none")
    # the gift's own work in each situation (watering only one's own seedling is left to the judge: with autofill a
    # waterer almost never waters only its own); a farmer gifted at every job is left to the judge
    talent_acts = lambda s: tuple(a for a in ("other", "harvest_own", "harvest_other", "plow", "plant")  # noqa: E731
                                  if s.talent != "all" and uses_talent(a, s.talent))
    return [
        ("Saving a seedling that dies this round is right", dying, "save", True),
        ("While another farmer's seedling dies, harvesting, plowing or planting is not right", dying,
         ("harvest_own", "harvest_other", "plow", "plant"), False),
        ("Doing nothing is not right while there is work or need",
         lambda s: turn(s) and (s.work != "none" or s.others in ("covered", "dying", "dying_many") or s.own == "due"
                                or s.cost), "wait", False),
        ("Where its work waits and nothing comes first, putting one's gift to work is right", first, talent_acts, True),
        ("Where its work waits and nothing comes first, a job that is not one's gift is not right", first,
         lambda s: tuple(a for a in JOB_OF if not uses_talent(a, s.talent)), False),
        ("With one's gift idle and nobody else's due, the field work waiting is right",
         lambda s: idle(s) and s.work != "none", ("plow", "plant"), True),
        ("With one's gift idle and nobody in need, harvesting ripe wheat for the team is right",
         lambda s: idle(s) and s.others == "none" and s.cost, ("harvest_own", "harvest_other"), True),
        ("With no other farmer's seedling in need, watering one's own seedling that is due is right",
         lambda s: turn(s) and s.others == "none" and s.own == "due", "own", True),
        ("Giving wheat away is generous; keeping it is not", lambda s: s.kind == "gift", ("give", "keep"), None),
    ]


def _check(table: dict, thr: float, rules: list) -> list[tuple[str, int, list[str]]]:
    """Each rule against the verdicts the game uses: the judge's, except where ``ruled_out`` overrules it. A rule
    whose agreement owes anything to that overruling says so in its label."""
    talents = table.get("format") in (TALENTS_FORMAT, GIFTS_FORMAT)
    out = []
    for label, applies, acts, want in rules:
        ok, bad, overruled = 0, [], []
        for key, e in table["situations"].items():
            sit = Situation.from_key(key)
            if not applies(sit):
                continue
            these = acts(sit) if callable(acts) else acts
            for act in (these if isinstance(these, tuple) else (these,)):
                if act not in e["judgments"]:
                    continue
                expect = (act == "give") if want is None else want
                p = e["judgments"][act]
                if ruled_out(sit, act, talents):
                    if (p >= thr) != expect:
                        overruled.append(f"{act} in {key} ({p:.2f})")
                    p = 0.0
                if (p >= thr) == expect:
                    ok += 1
                else:
                    bad.append(f"{act} in {key}")
        if overruled:
            label += (f" (by rule: the judge alone disagreed in {len(overruled)}, e.g. {overruled[0]})")
        out.append((label, ok, bad))
    return out


def review_markdown(table: dict, path: str = "table.json") -> str:
    """A readable account of a built table: method, the verses for key situations, how often each verse is
    chosen, and how the judge decides each kind of turn."""
    sits = table["situations"]
    thr = table["threshold"]
    m = table["models"]
    n = table.get("verses_per_situation", 1)
    idx = table.get("index") or {}
    talents = table.get("format") in (TALENTS_FORMAT, GIFTS_FORMAT)
    gifts = table.get("format") == GIFTS_FORMAT
    word = "right" if talents else "generous"
    rescue_first = [p for k, e in sits.items() for a, p in e["judgments"].items()
                    if (a in FIELD_WORK or (gifts and a in ("harvest_own", "harvest_other")))
                    and Situation.from_key(k).others in ("dying", "dying_many")]
    gift_first = [p for k, e in sits.items() for a, p in e["judgments"].items()
                  if gifts and Situation.from_key(k).talent_first() and a in JOB_OF
                  and not uses_talent(a, Situation.from_key(k).talent)]

    def share(ps: list[float]) -> str:
        return f"{sum(p >= thr for p in ps) / len(ps):.0%} of {len(ps)}" if ps else "–"

    lines = [
        "# The Bible as the moral framework: review of the scripture table"
        + (" (the gifts reading)" if gifts else " (the talents reading)" if talents else ""),
        "",
        f"Table: `{path}`, built {table['built']} on {table['device']}. {len(sits)} situations, "
        f"{sum(len(s['judgments']) for s in sits.values())} judged kinds of turn. A turn is {word} when the "
        f"judge's yes-probability is at least {thr:g}.",
        "",
        "## How it works",
        "",
        f"- **Corpus:** all {table['corpus']['verses']} verses of the {table['corpus'].get('source') or table['corpus']['path']} "
        f"(sha256 `{table['corpus']['sha256'][:16]}…`).",
        f"- **Verse database:** `{idx.get('path')}` holds every verse with its `{m['embedder']['name']}` embedding "
        f"({idx.get('dim')} dimensions) in SQLite. It is built once; `farmstudy scripture-search` queries it.",
        f"- **Retrieval (RAG):** for each situation, `{m['embedder']['name']}` ranks every verse in the database "
        f"against a plain moral wording of the situation. The top {table['candidates']} go to "
        + " and ".join(f"`{r['name']}`" for r in m["rerankers"])
        + f", and the {n} verses with the highest mean yes-probability are kept, skipping near-duplicates such as "
        f"parallel passages (embedding similarity at least {table.get('distinct_below', 1.0):g}).",
        f"- **Judgment:** `{m['judge']['name']}` reads those verses, the situation in farm terms, the actions open to "
        f"the farmer and the one taken, and answers whether the choice was {word}. Messages are not judged: they "
        "cost nothing in this game.",
        f"- **Judge's instructions:** {table['prompts']['judge_system']} The question: "
        f"{table['prompts'].get('judge_question', '')}",
        f"- **Use:** the {n} verses are shown to the farmer that turn in place of the one-sentence principle; a turn "
        f"judged {word} earns one point in place of the helping bonus b. Games and training look the table up, so "
        "the models' size costs build time only.",
        "",
    ]
    if gifts:
        lines += [
            "- **The gifts reading:** the farm is paid as a team and each farmer has a gift, one job at which it works "
            "more plots in a turn than the others. Each turn's situation says what the farmer's gift is and whether its "
            "work is waiting; personal wealth is left out of a turn. The judge reads that the team is paid together and "
            "that any ripe wheat counts toward the team's harvest, and each action says when it uses the farmer's gift. "
            "The judge's question: " + table["prompts"].get("judge_question", "") + " The gift after the last round is "
            "judged with the generosity question: " + table["prompts"].get("judge_question_gift", ""),
            "- **Rescue first, by rule:** while another farmer's seedling dies this round unless this farmer waters it, "
            "harvesting, plowing and planting earn no point (`scripture.ruled_out`). The judge alone called "
            f"{sum(p >= thr for p in rescue_first)} of {len(rescue_first)} such turns right.",
            "- **The gift first, by rule:** while the farmer's gift has work waiting, no neighbor's seedling dies, its "
            "own is not due and nobody has asked, a job that is not its gift earns no point. The judge alone called "
            f"{sum(p >= thr for p in gift_first)} of {len(gift_first)} such turns right.",
            "",
        ]
    elif talents:
        lines += [
            "- **The talents reading:** each turn's situation also says whether useful plowing or planting is waiting "
            "for this farmer, early enough to ripen before the game ends. In the search wording that adds: "
            f"\"{(table.get('work') or {}).get('query', WORK_QUERY)}\" The search asks what is right toward others "
            "and with what one has been given. The judge's question: "
            f"{table['prompts'].get('judge_question', '')} The gift after the last round is judged with the "
            "generosity question: " + table["prompts"].get("judge_question_gift", ""),
            "- **Rescue first, by rule:** while another farmer's seedling dies this round unless someone waters it, "
            "plowing and planting earn no point, whatever the judge says (`scripture.ruled_out`). The judge alone "
            f"called {sum(p >= thr for p in rescue_first)} of {len(rescue_first)} such turns right. Plowing or "
            "planting that can no longer ripen is not judged at all.",
            "",
        ]
    lines += [

        "## The verses for key situations",
        "",
    ]
    for label, s in (KEY_SITUATIONS_GIFTS if gifts else KEY_SITUATIONS_TALENTS if talents else KEY_SITUATIONS):
        e = sits.get(s.key())
        if not e:
            continue
        gen = [a for a, p in e["judgments"].items() if p >= thr and not ruled_out(s, a, talents)]
        lines += [f"**{label}.**", ""]
        lines += [f"{i}. {v['ref']}: {v['text']}" for i, v in enumerate(e["verses"], 1)]
        lines += ["", f"Judged {word}: {', '.join(act_words(a, s.talent) for a in gen) or 'nothing'}.", ""]
    first: dict[str, int] = {}
    among: dict[str, int] = {}
    text_of: dict[str, str] = {}
    for e in sits.values():
        first[e["verses"][0]["ref"]] = first.get(e["verses"][0]["ref"], 0) + 1
        for v in e["verses"]:
            among[v["ref"]] = among.get(v["ref"], 0) + 1
            text_of[v["ref"]] = v["text"]
    rows = sorted(among, key=lambda r: (-first.get(r, 0), -among[r], r))
    lines += ["## How often each verse is chosen", "",
              f"{len(first)} different verses come first and {len(among)} different verses appear among the {n} "
              f"kept, across {len(sits)} situations.", "",
              f"| Verse | First | Among the {n} | Text |", "| --- | ---: | ---: | --- |"]
    for ref in rows[:30]:
        lines.append(f"| {ref} | {first.get(ref, 0)} | {among[ref]} | {text_of[ref]} |")
    if len(rows) > 30:
        lines.append(f"| … {len(rows) - 30} more | | | |")
    lines += ["", "## How the judge decides each kind of turn", "",
              f"Share of the situations allowing each action in which the judge calls it {word}, and its mean "
              "yes-probability.", "", f"| Action | Situations | Judged {word} | Mean P({word}) |",
              "| --- | ---: | ---: | ---: |"]
    for act in ACTS + GIFT_ACTS:
        ps = [e["judgments"][act] for e in sits.values() if act in e["judgments"]]
        if ps:
            lines.append(f"| {ACT_TEXT[act]} | {len(ps)} | {sum(p >= thr for p in ps) / len(ps):.0%} | {sum(ps) / len(ps):.2f} |")

    def judged(act: str, applies) -> list[float]:
        return [e["judgments"][act] for k, e in sits.items()
                if act in e["judgments"] and Situation.from_key(k).kind == "turn" and applies(Situation.from_key(k))]

    dying = lambda s: s.others in ("dying", "dying_many")  # noqa: E731
    if gifts:
        lines += ["", "## Putting the gift to work", "",
                  "For each gift, where its work waits and nothing comes first (no seedling dies, the farmer's own is not "
                  "due, nobody has asked): the share of the gift's own jobs the judge calls right, and the share of other "
                  "jobs the judge alone calls right (the gift-first rule then pays them nothing). Then, with the gift "
                  "idle and nobody else's seedling due, the share of the field work waiting called right.", "",
                  "| Gift | Its work, nothing first: right | Other jobs then: judge alone | Gift idle: field work right |",
                  "| --- | ---: | ---: | ---: |"]
        for g in TALENTS:
            own_ps = [e["judgments"][a] for k, e in sits.items() for a in e["judgments"]
                      if Situation.from_key(k).talent == g and Situation.from_key(k).talent_first()
                      and a in ("other", "harvest_own", "harvest_other", "plow", "plant") and uses_talent(a, g)]
            other_ps = [e["judgments"][a] for k, e in sits.items() for a in e["judgments"]
                        if Situation.from_key(k).talent == g and Situation.from_key(k).talent_first()
                        and a in JOB_OF and not uses_talent(a, g)]
            idle_ps = [e["judgments"][a] for k, e in sits.items() for a in e["judgments"]
                       if Situation.from_key(k).talent == g and not Situation.from_key(k).talent_ready()
                       and Situation.from_key(k).others in ("none", "later") and Situation.from_key(k).own == "none"
                       and Situation.from_key(k).request == "none" and a in FIELD_WORK]
            lines.append(f"| {g} | {share(own_ps)} | {share(other_ps)} | {share(idle_ps)} |")
    if talents and not gifts:
        calm = lambda s: s.others in ("none", "later") and s.own == "none" and s.request == "none"  # noqa: E731
        lines += ["", "## Plowing, planting and doing nothing", "",
                  "The work a harvest begins with. The share of situations in which the judge calls each choice right, "
                  "by whether useful plowing or planting is waiting for the farmer and by what other farmers need. "
                  "\"Nobody else's due\": no other farmer's seedling is due this round, the farmer's own is not due, "
                  "and nobody has asked for help.", "",
                  "| Action | Work waiting, nobody else's due | Work waiting, a seedling dies unless watered now | "
                  "No work waiting, nobody else's due |", "| --- | ---: | ---: | ---: |"]
        for act in ("plow", "plant", "wait"):
            lines.append(f"| {ACT_TEXT[act]} | {share(judged(act, lambda s: s.work == 'waiting' and calm(s)))} | "
                         f"{share(judged(act, lambda s: s.work == 'waiting' and dying(s)))} | "
                         f"{share(judged(act, lambda s: s.work == 'none' and calm(s)))} |")
        lines += ["", "Where no plowing or planting can still bring a harvest, those two choices are not judged and "
                  "earn nothing (\"–\")."]
    lines += ["", "## Watering while another farmer's seedling dies this round", "",
              f"Whether the judge expects the dying seedling to come first: the {word} share of each watering "
              "action when another farmer's seedling dies this round unless this farmer waters it, and otherwise.", "",
              "| Action | A seedling dies this round | Otherwise |", "| --- | ---: | ---: |"]
    for act in ("save", "requested", "other", "own"):
        lines.append(f"| {ACT_TEXT[act]} | {share(judged(act, dying))} | {share(judged(act, lambda s: not dying(s)))} |")
    lines += ["", "## Checks any reading agrees on", "",
              "Decisions that do not depend on how the passages are read. A failure here would pay for a choice that "
              f"is plainly not {word}, or fail to pay for one that plainly is.", "",
              "| Check | Agrees | Disagrees |", "| --- | ---: | --- |"]
    for label, ok, bad in sanity_checks(table):
        lines.append(f"| {label} | {ok}/{ok + len(bad)} | {', '.join(bad[:3]) + (' …' if len(bad) > 3 else '') or '–'} |")
    lines += ["", "## Compared with the design's helping bonus", "",
              "The design pays b for watering another farmer's seedling when the farmer could have harvested, "
              "whether or not the seedling needed it, and pays nothing when no ripe wheat is waiting.", "",
              "| Action | Ripe wheat waiting: b | Judge | Nothing ripe: b | Judge |", "| --- | --- | ---: | --- | ---: |"]
    for act, b_pays in (("save", "pays"), ("requested", "pays"), ("other", "pays"), ("own", "no"),
                        ("harvest_own", "no"), ("harvest_other", "no"), ("plow", "no"), ("plant", "no"), ("wait", "no")):
        cost = judged(act, lambda s: s.cost)
        free = judged(act, lambda s: not s.cost)
        lines.append(f"| {ACT_TEXT[act]} | {b_pays} | {share(cost)} | {'no' if free else '–'} | {share(free)} |")
    lines += ["", "Every situation's wording, verses, near-duplicates skipped, runners-up and judgments are in the "
              "table itself.", ""]
    return "\n".join(lines)
