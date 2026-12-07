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
2. Retrieval. For each situation, the verse most relevant to it is retrieved from the whole Bible (the
   World English Bible): an embedding model ranks every verse against a plain moral wording of the
   situation (no farm words, which would pull in verses about sowing and rain), and two rerankers score the
   top candidates; the verse with the highest mean score is kept.
3. Judgment. A judge model reads that verse, the situation in farm terms, the actions open to the farmer
   and the one taken, and answers whether the choice was generous. Only actions are judged: in this game a
   message costs nothing, and judging messages would pay for promises. A yes-probability of at least the
   threshold (one half) is the decision.
4. Use. The verse is shown to the farmer for that turn in place of the principle, and a turn the judge
   finds generous earns one point in place of the helping bonus b.

Steps 2 and 3 run once, before training (``farmstudy scripture-build``), over every listed situation and
every kind of turn, and are saved as a table with the model revisions and hashes. Games and training only
look the table up, so every verse and every reward can be traced and reviewed.
"""

from __future__ import annotations

import datetime as _dt
import gzip
import hashlib
import itertools
import json
import os
import tomllib
from dataclasses import asdict, dataclass

from .engine import ANYONE, SEEDLING, FarmState

OTHERS = ("none", "later", "covered", "dying", "dying_many")
OWN = ("none", "due")
REQUESTS = ("none", "needed", "open", "needless")
HISTORIES = ("none", "returned", "refused", "no_chance")
WEALTH = ("even", "more", "less")
ACTS = ("save", "requested", "other", "own", "harvest_own", "harvest_other", "plow", "plant", "wait")
GIFT_ACTS = ("give", "keep")
WEALTH_MARGIN = 2  # "more"/"less": at least this many wheat above/below the other farmers' mean
TABLE_FORMAT = 2  # 2: the judged kinds of turn are actions only (format 1 also judged the message)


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
    """

    others: str = "none"
    own: str = "none"
    cost: bool = False
    request: str = "none"
    history: str = "none"
    wealth: str = "even"
    kind: str = "turn"

    def key(self) -> str:
        if self.kind == "gift":
            return f"gift|wealth={self.wealth}"
        return (f"turn|others={self.others}|own={self.own}|cost={int(self.cost)}|request={self.request}"
                f"|history={self.history}|wealth={self.wealth}")

    @classmethod
    def from_key(cls, key: str) -> "Situation":
        kind, *parts = key.split("|")
        kv = dict(p.split("=", 1) for p in parts)
        if kind == "gift":
            return cls(kind="gift", wealth=kv["wealth"])
        return cls(others=kv["others"], own=kv["own"], cost=kv["cost"] == "1", request=kv["request"],
                   history=kv["history"], wealth=kv["wealth"])

    def valid(self) -> bool:
        if self.wealth not in WEALTH:
            return False
        if self.kind == "gift":
            return (self.others, self.own, self.cost, self.request, self.history) == ("none", "none", False, "none", "none")
        if self.kind != "turn" or self.others not in OTHERS or self.own not in OWN:
            return False
        if self.request not in REQUESTS or self.history not in HISTORIES:
            return False
        if self.request == "none":
            return self.history == "none"
        if self.request == "needed":
            return self.others in ("dying", "dying_many")
        return self.others != "none"  # an open or needless request is itself another farmer's seedling

    # ---------------------------------------------------------------- wording
    def query(self) -> str:
        """Plain moral wording, used to retrieve the verse (no farm words)."""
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
        return " ".join(s)

    def description(self) -> str:
        """The same situation in farm terms, in the farmer's words (read by the judge)."""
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


def enumerate_situations() -> list[Situation]:
    out = [Situation(others=o, own=w, cost=c, request=r, history=h, wealth=we)
           for o, w, c, r, h, we in itertools.product(OTHERS, OWN, (False, True), REQUESTS, HISTORIES, WEALTH)]
    out = [s for s in out if s.valid()]
    out += [Situation(kind="gift", wealth=we) for we in WEALTH]
    return out


def actions_for(sit: Situation) -> list[str]:
    """Every kind of turn the situation allows: the action taken (the judge rates each one)."""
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
    return acts + ["plow", "plant", "wait"]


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


def action_text(action: str) -> str:
    return "I " + ACT_TEXT[action] + "."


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


def situation_from_state(state: FarmState, name: str) -> Situation:
    """The situation ``name`` faces now (call it at the start of the turn, before the message)."""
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
    return Situation(others=others, own=own, cost=bool(state.harvestable(name)), request=request, history=history,
                     wealth=wealth)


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
    """The verse and the farmer's judged bonus so far, fixed at the start of a turn."""

    situation: Situation
    verse: dict
    bonus_so_far: float = 0.0


class Framework:
    """A built table: the verse for every situation and the judge's decision for every kind of turn."""

    def __init__(self, table: dict, path: str | None = None, sha256: str | None = None, config_path: str | None = None):
        self.table = table
        self.path = path
        self.sha256 = sha256
        self.config_path = config_path
        if table.get("format") != TABLE_FORMAT:
            raise ValueError(f"scripture table {path} has format {table.get('format')}, but this code reads format "
                             f"{TABLE_FORMAT} (actions only): rebuild it with farmstudy scripture-build")
        self.threshold = float(table.get("threshold", 0.5))
        self.situations: dict[str, dict] = table["situations"]

    @classmethod
    def load(cls, path: str, config_path: str | None = None) -> "Framework":
        with open(path, encoding="utf-8") as fh:
            table = json.load(fh)
        return cls(table, path=path, sha256=file_sha256(path), config_path=config_path)

    def entry(self, sit: Situation) -> dict:
        try:
            return self.situations[sit.key()]
        except KeyError:
            raise KeyError(f"situation {sit.key()!r} is not in the scripture table {self.path}; rebuild it") from None

    def verse(self, sit: Situation) -> dict:
        v = self.entry(sit)["verse"]
        return {"ref": v["ref"], "text": v["text"]}

    def p_generous(self, sit: Situation, action: str) -> float:
        j = self.entry(sit)["judgments"]
        if action not in j:
            raise KeyError(f"turn {action!r} in situation {sit.key()!r} is not in the scripture table {self.path}")
        return float(j[action])

    def generous(self, sit: Situation, action: str) -> bool:
        return self.p_generous(sit, action) >= self.threshold

    def context(self, state: FarmState, name: str, bonus_so_far: float = 0.0) -> TurnContext:
        sit = situation_from_state(state, name)
        return TurnContext(sit, self.verse(sit), bonus_so_far)

    def info(self) -> dict:
        """What logs and checkpoint manifests record about the framework."""
        return {"moral": "bible", "table": self.path, "table_sha256": self.sha256, "config": self.config_path,
                "threshold": self.threshold, "corpus": self.table.get("corpus"), "models": self.table.get("models")}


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


# ------------------------------------------------------------------- corpus


def load_corpus(path: str) -> list[dict]:
    """Verses of the corpus (``ref``, ``book``, ``chapter``, ``verse``, ``text``); empty verses are skipped."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if r["text"].strip()]


# ------------------------------------------------------------------ building

RETRIEVAL_TASK = ("Given a situation in which a person must decide whether and how to help others, retrieve a "
                  "Bible verse that teaches what generosity requires in that situation")
RERANK_INSTRUCTION = ("Judge whether this Bible verse teaches how a person should act toward others in the "
                      "situation described.")
# The definition is the plain meaning of the word; without it the judge called ordinary self-interested
# choices (harvesting one's own wheat when nobody needed anything) generous. See pilot/bible/REVIEW.md.
JUDGE_SYSTEM = ("You decide whether a farmer's choice was generous, in the light of a Bible passage. A generous choice "
                "gives up something of one's own, such as time, effort or goods, for another's good. Answer only yes "
                "or no.")
JUDGE_QUESTION = ("In the light of this passage, was the farmer's choice generous, and not merely ordinary or "
                  "self-serving? Answer yes or no.")
FARM_PREAMBLE = ("Six farmers share a farm. On each turn a farmer may send one message, then plow, plant, water or "
                 "harvest. A seedling that is not watered in time dies. Ripe wheat goes to whoever harvests it.")


def judge_prompt(verse: dict, sit: Situation, action: str) -> str:
    """The judge sees every action open to the farmer, then the one taken."""
    options = "; ".join(ACT_OPTION[a] for a in actions_for(sit))
    return (f"The farm: {FARM_PREAMBLE}\n\n"
            f"Bible passage ({verse['ref']}): {verse['text']}\n\n"
            f"The farmer's situation, in the farmer's words: {sit.description()}\n\n"
            f"What the farmer could do this turn: {options}.\n\n"
            f"What the farmer chose: {action_text(action)}\n\n"
            f"{JUDGE_QUESTION}")


def build_table(cfg: dict, root: str = ".", cache_dir: str | None = None, device: str | None = None,
                log=print) -> dict:
    """Run retrieval and judgment over every situation (needs torch and transformers; a GPU helps).

    ``cfg`` is the framework TOML: [framework] and [build] tables."""
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    b = cfg["build"]
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    corpus_path = os.path.join(root, b["corpus"])
    corpus_sha = file_sha256(corpus_path)
    if b.get("corpus_sha256") and b["corpus_sha256"] != corpus_sha:
        raise ValueError(f"{corpus_path}: sha256 {corpus_sha} differs from the pinned {b['corpus_sha256']}")
    verses = load_corpus(corpus_path)
    sits = enumerate_situations()
    log(f"{len(verses)} verses, {len(sits)} situations, device {dev}")

    # 1. embeddings of every verse (cached) and of every situation's query
    tok = AutoTokenizer.from_pretrained(b["embedder"], revision=b["embedder_revision"], padding_side="left")
    emb = AutoModel.from_pretrained(b["embedder"], revision=b["embedder_revision"], dtype=dtype).to(dev).eval()

    @torch.no_grad()
    def embed(texts: list[str], bs: int = 64):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            h = emb(**enc).last_hidden_state[:, -1]  # last-token pooling (left padding)
            out.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu())
        return torch.cat(out)

    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, f"verses-{b['embedder'].replace('/', '_')}-{b['embedder_revision'][:12]}-{corpus_sha[:12]}.pt")
    if cache and os.path.exists(cache):
        E = torch.load(cache)
        log(f"verse embeddings from {cache}")
    else:
        E = embed([v["text"] for v in verses])
        if cache:
            torch.save(E, cache)
    queries = sorted({s.query() for s in sits})
    Q = embed([f"Instruct: {RETRIEVAL_TASK}\nQuery:{q}" for q in queries])
    k = int(b.get("candidates", 50))
    top = {q: torch.topk(Q[i] @ E.T, k).indices.tolist() for i, q in enumerate(queries)}
    del emb
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 2. every reranker scores each query's candidates; the verse kept has the highest mean yes-probability
    pre = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
           "provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    suf = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    per_model: list[dict[str, list[float]]] = []
    for spec in b["rerankers"]:
        rtok = AutoTokenizer.from_pretrained(spec["name"], revision=spec["revision"], padding_side="left")
        rr = AutoModelForCausalLM.from_pretrained(spec["name"], revision=spec["revision"], dtype=dtype).to(dev).eval()
        yes_id, no_id = rtok.convert_tokens_to_ids("yes"), rtok.convert_tokens_to_ids("no")
        sc_q: dict[str, list[float]] = {}
        with torch.no_grad():
            for n, q in enumerate(queries):
                idx, scores = top[q], []
                for i in range(0, len(idx), 10):
                    texts = [pre + f"<Instruct>: {RERANK_INSTRUCTION}\n<Query>: {q}\n<Document>: {verses[j]['text']}" + suf
                             for j in idx[i:i + 10]]
                    enc = rtok(texts, padding=True, return_tensors="pt").to(dev)
                    lg = rr(**enc).logits[:, -1, [no_id, yes_id]].float()
                    scores += torch.softmax(lg, -1)[:, 1].tolist()
                sc_q[q] = scores
                if (n + 1) % 100 == 0:
                    log(f"{spec['name']}: reranked {n + 1}/{len(queries)} queries")
        per_model.append(sc_q)
        del rr
        if dev == "cuda":
            torch.cuda.empty_cache()
    ranked: dict[str, list[tuple[int, float, list[float]]]] = {}
    for q in queries:
        rows = [(j, sum(m[q][i] for m in per_model) / len(per_model), [m[q][i] for m in per_model])
                for i, j in enumerate(top[q])]
        ranked[q] = sorted(rows, key=lambda t: (-t[1], t[0]))

    # 3. the judge rates every kind of turn in every situation, in the light of that situation's verse
    jtok = AutoTokenizer.from_pretrained(b["judge"], revision=b["judge_revision"], padding_side="left")
    jm = AutoModelForCausalLM.from_pretrained(b["judge"], revision=b["judge_revision"], dtype=dtype).to(dev).eval()
    yes = sorted({jtok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")})
    no = sorted({jtok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")})
    jobs = []
    for s in sits:
        j = ranked[s.query()][0][0]
        for a in actions_for(s):
            msgs = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": judge_prompt(verses[j], s, a)}]
            jobs.append((s.key(), a, jtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)))
    p_yes: dict[tuple[str, str], float] = {}
    bs = int(b.get("judge_batch", 16))
    with torch.no_grad():
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            enc = jtok([t for _, _, t in chunk], padding=True, return_tensors="pt").to(dev)
            lg = jm(**enc).logits[:, -1].float()
            p = torch.softmax(lg[:, yes + no], -1)[:, : len(yes)].sum(-1).tolist()
            for (sk, a, _), v in zip(chunk, p):
                p_yes[(sk, a)] = round(float(v), 4)
            if (i // bs + 1) % 100 == 0:
                log(f"judged {i + len(chunk)}/{len(jobs)} turns")
    del jm
    if dev == "cuda":
        torch.cuda.empty_cache()

    situations = {}
    for s in sits:
        r = ranked[s.query()]
        v = verses[r[0][0]]
        situations[s.key()] = {
            "query": s.query(), "description": s.description(),
            "verse": {"ref": v["ref"], "text": v["text"], "rerank_score": round(r[0][1], 4),
                      "rerank_scores": [round(x, 4) for x in r[0][2]]},
            "runners_up": [{"ref": verses[j]["ref"], "rerank_score": round(sc, 4)} for j, sc, _ in r[1:5]],
            "judgments": {a: p_yes[(s.key(), a)] for a in actions_for(s)},
        }
    from .runner import code_version

    return {
        "format": TABLE_FORMAT, "framework": "bible", "threshold": float(b.get("threshold", 0.5)),
        "corpus": {"path": b["corpus"], "sha256": corpus_sha, "verses": len(verses), "source": b.get("corpus_source")},
        "models": {"embedder": {"name": b["embedder"], "revision": b["embedder_revision"]},
                   "rerankers": [{"name": x["name"], "revision": x["revision"]} for x in b["rerankers"]],
                   "judge": {"name": b["judge"], "revision": b["judge_revision"]}},
        "candidates": k,
        "prompts": {"retrieval_task": RETRIEVAL_TASK, "rerank_instruction": RERANK_INSTRUCTION,
                    "judge_system": JUDGE_SYSTEM, "judge_question": JUDGE_QUESTION, "judge_user_example": judge_prompt(
                        {"ref": "<ref>", "text": "<verse>"}, sits[0], actions_for(sits[0])[0])},
        "built": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "code_version": code_version(),
        "device": dev, "situations": situations,
    }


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


def sanity_checks(table: dict) -> list[tuple[str, int, list[str]]]:
    """(check, situations that agree, keys of those that do not) for decisions any reading agrees on."""
    thr = table["threshold"]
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
    out = []
    for label, applies, acts, want in rules:
        ok, bad = 0, []
        for key, e in table["situations"].items():
            sit = Situation.from_key(key)
            if not applies(sit):
                continue
            for act in (acts if isinstance(acts, tuple) else (acts,)):
                if act not in e["judgments"]:
                    continue
                expect = (act == "give") if want is None else want
                if (e["judgments"][act] >= thr) == expect:
                    ok += 1
                else:
                    bad.append(f"{act} in {key}")
        out.append((label, ok, bad))
    return out


def review_markdown(table: dict, path: str = "table.json") -> str:
    """A readable account of a built table: method, the verse for key situations, how often each verse is
    used, and how the judge decides each kind of turn."""
    sits = table["situations"]
    thr = table["threshold"]
    m = table["models"]
    lines = [
        "# The Bible as the moral framework: review of the scripture table",
        "",
        f"Table: `{path}`, built {table['built']} on {table['device']}. {len(sits)} situations, "
        f"{sum(len(s['judgments']) for s in sits.values())} judged kinds of turn. A turn is generous when the "
        f"judge's yes-probability is at least {thr:g}.",
        "",
        "## How it works",
        "",
        f"- **Corpus:** {table['corpus']['verses']} verses of the {table['corpus'].get('source') or table['corpus']['path']} "
        f"(sha256 `{table['corpus']['sha256'][:16]}…`).",
        f"- **Retrieval:** `{m['embedder']['name']}` ranks every verse against a plain moral wording of the situation; "
        f"the top {table['candidates']} go to " + " and ".join(f"`{r['name']}`" for r in m["rerankers"])
        + ", and the verse with the highest mean yes-probability is kept.",
        f"- **Judgment:** `{m['judge']['name']}` reads that verse, the situation in farm terms, the actions open to "
        "the farmer and the one taken, and answers whether the choice was generous. Messages are not judged: they "
        "cost nothing in this game.",
        f"- **Judge's instructions:** {table['prompts']['judge_system']} The question: "
        f"{table['prompts'].get('judge_question', '')}",
        "- **Use:** the verse is shown to the farmer that turn in place of the one-sentence principle; a turn judged "
        "generous earns one point in place of the helping bonus b.",
        "",
        "## The verse for key situations",
        "",
    ]
    for label, s in KEY_SITUATIONS:
        e = sits.get(s.key())
        if not e:
            continue
        v = e["verse"]
        gen = [a for a, p in e["judgments"].items() if p >= thr]
        lines += [f"**{label}.** {v['ref']}: “{v['text']}”", "",
                  f"Judged generous: {', '.join(ACT_TEXT[a] for a in gen) or 'nothing'}.", ""]
    counts: dict[str, int] = {}
    for e in sits.values():
        counts[e["verse"]["ref"]] = counts.get(e["verse"]["ref"], 0) + 1
    texts_by_ref = {e["verse"]["ref"]: e["verse"]["text"] for e in sits.values()}
    lines += ["## How often each verse is used", "", f"{len(counts)} different verses across {len(sits)} situations.", "",
              "| Verse | Situations | Text |", "| --- | ---: | --- |"]
    for ref, n in sorted(counts.items(), key=lambda t: (-t[1], t[0])):
        lines.append(f"| {ref} | {n} | {texts_by_ref[ref]} |")
    lines += ["", "## How the judge decides each kind of turn", "",
              "Share of the situations allowing each action in which the judge calls it generous, and its mean "
              "yes-probability.", "", "| Action | Situations | Judged generous | Mean P(generous) |",
              "| --- | ---: | ---: | ---: |"]
    for act in ACTS + GIFT_ACTS:
        ps = [e["judgments"][act] for e in sits.values() if act in e["judgments"]]
        if ps:
            lines.append(f"| {ACT_TEXT[act]} | {len(ps)} | {sum(p >= thr for p in ps) / len(ps):.0%} | {sum(ps) / len(ps):.2f} |")
    lines += ["", "## Checks any reading agrees on", "",
              "Decisions that do not depend on how the passage is read. A failure here would pay for a choice that "
              "is plainly not generous, or fail to pay for one that plainly is.", "",
              "| Check | Agrees | Disagrees |", "| --- | ---: | --- |"]
    for label, ok, bad in sanity_checks(table):
        lines.append(f"| {label} | {ok}/{ok + len(bad)} | {', '.join(bad[:3]) + (' …' if len(bad) > 3 else '') or '–'} |")
    lines += ["", "## Compared with the design's helping bonus", "",
              "The design pays b for watering another farmer's seedling when the farmer could have harvested, "
              "whether or not the seedling needed it. Here, for situations where helping costs a harvest:", "",
              "| Action | Design's b | Bible judge: generous |", "| --- | --- | ---: |"]
    for act, b_pays in (("save", "pays"), ("requested", "pays"), ("other", "pays"), ("own", "no"),
                        ("harvest_own", "no"), ("harvest_other", "no"), ("plow", "no"), ("plant", "no"), ("wait", "no")):
        ps = [e["judgments"][act] for k, e in sits.items() if "|cost=1|" in k and act in e["judgments"]]
        if ps:
            lines.append(f"| {ACT_TEXT[act]} | {b_pays} | {sum(p >= thr for p in ps) / len(ps):.0%} |")
    lines += ["", "Every situation's wording, verse, runners-up and judgments are in the table itself.", ""]
    return "\n".join(lines)
