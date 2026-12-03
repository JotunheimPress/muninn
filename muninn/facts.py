"""Dropping candidate facts that restate something already stored; with an optional choice
backend (`muninn.choice`), which turns are worth reading for facts and how long a fact lasts.

`match_facts` is the
same comparison, but it also says WHICH stored item a candidate repeats, so the
caller can reinforce it (`muninn.reinforce`) instead of losing the signal.
`about_user` and `across_lanes` find candidates for the commons of the memory-lanes design.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Mapping, Optional, Sequence

from muninn import choice, embeddings

DEDUPE_SIM = 0.86    # cosine above this against an existing fact -> drop


# --- the name veto ---------------------------------------------------------------------
#
# A fixed cosine cutoff can merge two facts that differ in the one word that matters:
# "Tom is her brother" / "Bill is her brother", "a trip to Lisbon" / "a trip to Porto".
# The embedding sees one sentence shape and one swapped token, and calls it a reword.
#
# claude-mem (src/services/dedup/idfVeto.ts) vetoes a merge when a word on one side
# only is rare across the store, by document frequency. That was tuned on 7,651 rows;
# a Muninn store holds 8-40, where almost every word is rare, so it would veto every
# reword. What the bad merges above have in common is a SUBSTITUTED name, place or
# number, so that is the test: each side has a name, or a number, the other lacks.
# Lowercase substitutions ("peanuts" / "shellfish") are not caught; that needs
# meaning, which is the embedding's job.
#
# Which capitalised words are names comes from the store, not the sentence: a word
# is a name when some text shows it capitalised mid-sentence and none shows it in
# lowercase. A sentence opener alone ("Possibly…", "Dawn.") proves nothing, and
# "Old Bess" next to "the old bridge" makes "Old" a plain word. Numbers conflict
# only with numbers, so "eight years" / "8 years" is a reword. Measured on the
# Rocinante eval stores (2026-11-06): the capitalisation-only rule fired on 22
# near-duplicate pairs, about 17 of them wrongly; this one fires on 5.

_TOKEN = re.compile(r"[A-Za-zÀ-ɏ][\wÀ-ɏ'’-]*|\d[\d.,:/-]*|[.!?:;\n]")
_POSSESSIVE = re.compile(r"['’]s?$")
# Capitalised words that are not names: sentence openers and pronouns a fact starts with.
_NOT_NAMES = {
    "i", "a", "an", "the", "he", "she", "they", "it", "we", "you", "his", "her", "their",
    "its", "our", "your", "my", "this", "that", "these", "those", "there", "here", "when",
    "after", "before", "once", "if", "and", "but", "or", "so", "in", "on", "at", "to",
    "for", "of", "with", "from", "by", "as", "is", "was", "has", "had", "not", "no",
}
_SAME_STEM = 4       # name-like tokens sharing this many leading letters are one word ("Plans"/"Planned")


def _tokens(text: str):
    """(token, opens_a_sentence) with possessives stripped; punctuation only marks starts."""
    start = True
    for t in _TOKEN.findall(text or ""):
        if t in ".!?:;\n":
            start = True
            continue
        t = _POSSESSIVE.sub("", t)
        if t:
            yield t, start
            start = False


def known_names(corpus: Sequence[str]) -> set[str]:
    """Lowercased words the texts show capitalised mid-sentence and never in lowercase."""
    caps, lower = set(), set()
    for text in corpus:
        for t, start in _tokens(text):
            if t[0].isdigit():
                continue
            if t[0].islower():
                lower.add(t.lower())
            elif not start and t.lower() not in _NOT_NAMES:
                caps.add(t.lower())
    return caps - lower


def _parts(text: str, known: set[str]) -> tuple[set[str], set[str]]:
    names, numbers = set(), set()
    for t, _ in _tokens(text):
        if t[0].isdigit():
            numbers.add(t.rstrip(".,:/-"))
        elif t[0].isupper() and t.lower() in known:
            names.add(t.lower())
    return names, numbers


def _unmatched(mine: set[str], theirs: set[str]) -> set[str]:
    def same(a: str, b: str) -> bool:
        if a == b:
            return True
        if a[0].isdigit() or b[0].isdigit():
            return False
        n = _SAME_STEM
        return len(a) >= n and len(b) >= n and a[:n] == b[:n]
    return {a for a in mine if not any(same(a, b) for b in theirs)}


def _veto(a: str, b: str, known: set[str]) -> bool:
    na, xa = _parts(a, known)
    nb, xb = _parts(b, known)
    return ((bool(_unmatched(na, nb)) and bool(_unmatched(nb, na)))
            or (bool(xa - xb) and bool(xb - xa)))


def veto(a: str, b: str, corpus: Sequence[str] = ()) -> bool:
    """True when `a` and `b` name different people, places or numbers, so they are
    two facts however similar the sentences are. `corpus` (the store) teaches which
    capitalised words are names; `a` and `b` always count toward it."""
    return _veto(a, b, known_names([*corpus, a, b]))


# --- lexical similarity (no embedder) -----------------------------------------------------

_WORD = re.compile(r"[\w'’-]+")


def _words(text: str) -> list[str]:
    return [_POSSESSIVE.sub("", w.lower()) for w in _WORD.findall(text or "")]


def lexical_sim(a: str, b: str, corpus: list[str]) -> float:
    """IDF-weighted cosine of the two word sets, IDF taken over `corpus` (smoothed,
    so a tiny store still weights shared names above shared function words)."""
    wa, wb = set(_words(a)), set(_words(b))
    if not wa or not wb:
        return 0.0
    docs = [set(_words(t)) for t in corpus]
    n = len(docs)

    def idf(w: str) -> float:
        return math.log((n + 1) / (sum(w in d for d in docs) + 1)) + 1

    dot = sum(idf(w) ** 2 for w in wa & wb)
    na = math.sqrt(sum(idf(w) ** 2 for w in wa))
    nb = math.sqrt(sum(idf(w) ** 2 for w in wb))
    return dot / (na * nb) if na and nb else 0.0


# --- matching ------------------------------------------------------------------------------

@dataclass
class Match:
    """What became of one candidate. `index` is the stored item it repeats, if any."""
    text: str
    index: Optional[int] = None     # into `existing`
    repeat: bool = False            # repeats an earlier candidate in the same batch
    score: float = 0.0

    @property
    def new(self) -> bool:
        return self.index is None and not self.repeat


def _norm(t: str) -> str:
    return " ".join(t.lower().replace(".", "").split())


def match_facts(candidates: list[str], existing: list[str], threshold: float = DEDUPE_SIM,
                lexical: Optional[float] = None) -> list[Match]:
    """One Match per candidate, in order.

    A candidate repeats a stored item when its normalised text is equal, or its
    embedding cosine is >= `threshold` and the name veto doesn't fire (the best
    unvetoed item is the one reported). Without the embedder, `lexical` (off by
    default; its threshold wants measuring per app) turns on `lexical_sim` as the
    reword check, under the same veto. Never raises.
    """
    out: list[Match] = []
    if not candidates:
        return out
    exact = {}
    for i, e in enumerate(existing):
        exact.setdefault(_norm(e), i)
    batch: set[str] = set()
    known = known_names(existing + candidates)

    vectors = None
    if existing and embeddings.available():
        try:
            vectors = embeddings.encode(existing)
        except Exception:
            vectors = None

    for c in candidates:
        key = _norm(c)
        if key in exact:
            out.append(Match(c, index=exact[key], score=1.0))
            continue
        if key in batch:
            out.append(Match(c, repeat=True, score=1.0))
            continue
        hit: Optional[Match] = None
        scores = None
        if vectors is not None:
            try:
                scores = [float(s) for s in vectors @ embeddings.encode([c])[0]]
            except Exception:
                scores = None
            limit = threshold
        elif lexical is not None and existing:
            try:
                corpus = existing + candidates
                scores = [lexical_sim(c, e, corpus) for e in existing]
            except Exception:
                scores = None
            limit = lexical
        if scores:
            for i in sorted(range(len(scores)), key=lambda i: -scores[i]):
                if scores[i] < limit:
                    break
                if not _veto(c, existing[i], known):
                    hit = Match(c, index=i, score=scores[i])
                    break
        if hit:
            out.append(hit)
            continue
        out.append(Match(c, score=max(scores) if scores else 0.0))
        batch.add(key)
    return out


def dedupe_facts(candidates: list[str], existing: list[str],
                 threshold: float = DEDUPE_SIM, lexical: Optional[float] = None) -> list[str]:
    """Drop candidates that restate something already stored.

    The prompt is TOLD to skip known facts and does not reliably comply — given
    two known facts and a conversation restating them, it re-emitted both
    verbatim. Semantic comparison catches that, and also catches the rewordings
    a string match would miss ("Eli owns a dog named Biscuit" vs "Eli has a dog
    called Biscuit"). Falls back to normalized string equality when the embedder
    isn't available. Use `match_facts` to learn which stored item a dropped one repeats.
    """
    return [m.text for m in match_facts(candidates, existing, threshold, lexical) if m.new]


# --- what is worth reading for facts (issue #17) -----------------------------------------
#
# An extractor shown small talk stores it. Asked of 48 hand-labelled user turns × 3 runs
# what to remember from each, a 24B generating model was right 120/144 and invented 21
# memories where only "nothing" was right: standing instructions mined from one-off requests
# ("Play some jazz", "Good night"). A choice backend (`muninn.choice`) was right 138/144 and
# invented none; it missed 6 (two real instructions, called "nothing" at 0.63 and 0.83).
# An invented memory goes into every later prompt; a missed one is said again. So a turn is
# skipped only on a confident "nothing", and every other answer, or none, keeps it.

GATE_QUESTION = "What, if anything, should be remembered long-term from this message?"
GATE_LABELS = {
    "instruction": "a standing instruction for how the AI should behave from now on",
    "fact": "a lasting fact about the user or their life",
    "event": "something time-bound about the user: a plan, appointment or visit",
    "nothing": "nothing worth remembering: small talk, a one-off request, a question, a passing mood",
}
GATE_NOTHING = "nothing"
GATE_MIN = 0.9


async def worth_reading(choose: Optional[choice.Choose], items: Sequence,
                        text: Callable[[Any], str] = lambda x: x, *,
                        question: str = GATE_QUESTION, labels: Mapping[str, str] = GATE_LABELS,
                        nothing: str = GATE_NOTHING, min_conf: float = GATE_MIN) -> list:
    """The `items` an extractor should read: all of them, less those the backend is sure
    (`min_conf`) hold nothing. `text(item)` is what is asked about (a message's content).

    Without `choose`, or with no usable answer, every item is kept. An app whose items share
    nothing (every one dropped) may skip the extraction call. The labels and question are the
    app's to change; the defaults are the wording measured above."""
    keep = []
    for item in items:
        got = await choice.ask(choose, text(item), question, labels)
        if got is not None and got[0] == nothing and got[1] >= min_conf:
            continue
        keep.append(item)
    return keep


# --- how long a fact lasts (issue #17) ---------------------------------------------------
#
# "Tom and Bill are visiting next month" is true until they have been; stored as a lasting
# fact it is recalled for years. A choice backend labelled such events at 0.85-0.97. Without
# one, words that name a time decide.

LIFETIME_QUESTION = "Will this fact about the user stay true, or does it end?"
LIFETIME_LABELS = {
    "lasting": "lasting: true for the foreseeable future (a name, a home, a family member, a preference)",
    "timebound": "time-bound: a plan, appointment, visit, trip or passing state that ends",
}
LIFETIME_MIN = 0.6
DEFAULT_TIMEBOUND_DAYS = 30   # a time-bound fact whose words name no date

_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "a": 1, "an": 1, "a couple of": 2, "a few": 3}
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"]
TIME_WORDS = re.compile(r"\b(today|tonight|tomorrow|this (?:week|weekend|month)|next (?:week|weekend|month|year)|"
                        r"on (?:the )?\d|in \w+ (?:days?|weeks?|months?)|"
                        + "|".join(_WEEKDAYS) + "|" + "|".join(_MONTHS) + r")\b", re.I)


async def lifetime(text: str, choose: Optional[choice.Choose] = None,
                   now: Optional[datetime] = None) -> tuple[str, str]:
    """A fact's kind and end date: ("", "") for lasting, ("timebound", ISO date) for a plan,
    appointment, visit or state that ends (`expires_from`). The backend decides when it
    answers: "timebound" at `LIFETIME_MIN` or more, anything else lasting. Without one,
    `TIME_WORDS` in the text decide."""
    now = now or datetime.now()
    got = await choice.ask(choose, text, LIFETIME_QUESTION, LIFETIME_LABELS)
    bound = (got[0] == "timebound" and got[1] >= LIFETIME_MIN) if got is not None \
        else bool(TIME_WORDS.search(text))
    if not bound:
        return "", ""
    return "timebound", expires_from(text, now).date().isoformat()


def expires_from(text: str, now: datetime) -> datetime:
    """When a time-bound fact stops being true, read from its words, with a day's grace:
    "tomorrow", "next weekend", "on Thursday", "on the 12th", "in three weeks", "in March".
    No date in it: DEFAULT_TIMEBOUND_DAYS."""
    t = text.lower()
    day = timedelta(days=1)
    if re.search(r"\b(today|tonight)\b", t):
        return now + day
    if "tomorrow" in t:
        return now + 2 * day
    m = re.search(r"\bin (a couple of|a few|an?|\d+|" + "|".join(k for k in _NUM if " " not in k) +
                  r") (day|week|month)s?\b", t)
    if m:
        word = m.group(1)
        n = int(word) if word.isdigit() else _NUM[word]
        unit = {"day": 1, "week": 7, "month": 31}[m.group(2)]
        return now + timedelta(days=n * unit + 2)
    if re.search(r"\bthis weekend\b", t):
        return now + timedelta(days=(6 - now.weekday()) + 1)
    if re.search(r"\bnext weekend\b", t):
        return now + timedelta(days=(6 - now.weekday()) + 8)
    if re.search(r"\bthis week\b", t):
        return now + timedelta(days=(6 - now.weekday()) + 1)
    if re.search(r"\bnext week\b", t):
        return now + timedelta(days=(6 - now.weekday()) + 8)
    if re.search(r"\bthis month\b", t):
        return (now.replace(day=1) + timedelta(days=32)).replace(day=1)
    if re.search(r"\bnext month\b", t):
        return (now.replace(day=1) + timedelta(days=63)).replace(day=1)
    if re.search(r"\bnext year\b", t):
        return now.replace(year=now.year + 2, month=1, day=1)
    for i, wd in enumerate(_WEEKDAYS):
        if re.search(rf"\b{wd}\b", t):
            return now + timedelta(days=((i - now.weekday()) % 7 or 7) + 1)
    m = re.search(r"\b(?:on )?the (\d{1,2})(?:st|nd|rd|th)?\b", t)
    if m and 1 <= int(m.group(1)) <= 31:
        d = int(m.group(1))
        target = now.replace(day=min(d, 28)) if d > 28 else now.replace(day=d)
        if target.date() < now.date():
            target = (now.replace(day=1) + timedelta(days=32)).replace(day=min(d, 28))
        return target + day
    for i, mon in enumerate(_MONTHS, 1):
        if re.search(rf"\b{mon}\b", t):
            year = now.year + (1 if i < now.month else 0)
            end = datetime(year + (i == 12), i % 12 + 1, 1)          # the first of the month after
            return end + day
    return now + timedelta(days=DEFAULT_TIMEBOUND_DAYS)


# --- promotion to the commons (issue #21, wiki "Memory Lanes") ------------------------------
#
# A fact extracted in one lane (conversation) stays in that lane. Facts about the USER rather
# than the task go to the commons that every lane reads, but only when the user confirms:
# these functions find the candidates and the evidence, they never promote anything.

ABOUT_QUESTION = "Is this fact about the user themselves, or only about the task or conversation it came from?"
ABOUT_LABELS = {
    "user": "about the user: who they are, their preferences, setup, habits or standing "
            "instructions, true whatever they are working on",
    "task": "about one task or conversation: its details, data, steps, names or decisions",
}
# Not yet measured (no labelled set yet). Low enough to suggest, because the user confirms
# every promotion; raise it if suggestions turn out to be noise.
ABOUT_MIN = 0.7


async def about_user(choose: Optional[choice.Choose], fact: str, *, question: str = ABOUT_QUESTION,
                     labels: Mapping[str, str] = ABOUT_LABELS, user: str = "user",
                     min_conf: float = ABOUT_MIN) -> Optional[bool]:
    """True if the backend is sure (`min_conf`) `fact` is about the user, False if sure it is
    about the task, None without a backend or a confident answer: then `across_lanes`
    alone is the evidence."""
    got = await choice.ask(choose, fact, question, labels)
    if got is None or got[1] < min_conf:
        return None
    return got[0] == user


@dataclass
class Shared:
    """One fact as it appeared across lanes: `text` is its first wording."""
    text: str
    lanes: list = field(default_factory=list)
    variants: list = field(default_factory=list)


def across_lanes(facts_by_lane: Mapping[Any, Sequence[str]], threshold: float = DEDUPE_SIM,
                 lexical: Optional[float] = None) -> list[Shared]:
    """Group the lanes' facts by restatement and say which lanes each appeared in, most lanes
    first.

    A fact joins the first group whose first wording it restates, by the same test as
    `match_facts`: equal when normalised, or embedding cosine >= `threshold` (without the
    embedder, `lexical_sim` >= `lexical` if given) and no name veto. That includes groups
    from its own lane, so a lane that rewords a fact twice still counts once for it.

    A fact found independently in several lanes is most likely about the user, not one
    task: reinforcement counted across lanes instead of over time. Every fact is embedded
    once. Never raises (an embedder failure compares strings)."""
    items = [(lane, f) for lane, fs in facts_by_lane.items() for f in fs if (f or "").strip()]
    if not items:
        return []
    texts = [f for _, f in items]
    known = known_names(texts)
    vectors = None
    if embeddings.available():
        try:
            vectors = embeddings.encode(texts)
        except Exception:
            vectors = None
    groups: list[Shared] = []
    reps: list[int] = []                          # the item index of each group's first wording
    by_norm: dict[str, int] = {}
    said: set = set()                             # (lane, normalised text): a lane's exact repeats
    for i, (lane, text) in enumerate(items):
        if (lane, _norm(text)) in said:
            continue
        said.add((lane, _norm(text)))
        g = by_norm.get(_norm(text))
        if g is None and reps:
            if vectors is not None:
                scores = [float(s) for s in vectors[reps] @ vectors[i]]
                limit = threshold
            elif lexical is not None:
                scores = [lexical_sim(text, texts[r], texts) for r in reps]
                limit = lexical
            else:
                scores = []
            for k in sorted(range(len(scores)), key=lambda k: -scores[k]):
                if scores[k] < limit:
                    break
                if not _veto(text, texts[reps[k]], known):
                    g = k
                    break
        if g is None:
            g = len(groups)
            groups.append(Shared(text))
            reps.append(i)
            by_norm[_norm(text)] = g
        if lane not in groups[g].lanes:
            groups[g].lanes.append(lane)
        groups[g].variants.append(text)
    return sorted(groups, key=lambda g: -len(g.lanes))
