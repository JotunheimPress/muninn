"""Dropping candidate facts that restate something already stored.

Moved from Pantheon's services/memory.py (`_dedupe_facts`). `match_facts` is the
same comparison, but it also says WHICH stored item a candidate repeats, so the
caller can reinforce it (`muninn.reinforce`) instead of losing the signal.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional, Sequence

from muninn import embeddings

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
