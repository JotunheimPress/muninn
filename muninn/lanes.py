"""Memory lanes: recall within a conversation and the ones bridged to it (issue #21).

The design is on the wiki page "Memory Lanes". Each conversation is a lane; a turn has one
home lane; lanes are walled unless bridged; a bridge is two-way unless made one-way and
reaches one hop; a bridge carries the other lane's summary and state always, and recall over
its turns when the gate passes. Crossing a boundary needs a yes, so nothing here links lanes
or promotes facts: `related` only ranks candidates, with evidence, for the app to suggest.

The app keeps lanes, bridges and rejected suggestions. Muninn needs only a convention on
recall entries: a `lane` key (the lane id) and, for role-play, `witnesses` (who was there).
An entry without `lane` belongs to no lane and is never read through these filters, so a
wall can't leak through an untagged entry. An entry without `witnesses` is known to anyone
who may read its lane (a task tool's turns, a world fact).

Everything is best effort, as in `recall`: no embedder, a missing index or any error gives
an empty result, never an exception into the chat turn.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

from muninn import names as N
from muninn import recall, rolling

Where = Callable[[dict], bool]


# --- bridges -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Bridge:
    """A link between two lanes. Two-way by default; with `two_way=False`, `reader` reads
    `source` and not the other way round (a reference lane)."""
    reader: str
    source: str
    two_way: bool = True


def reach(lane: str, bridges: Iterable[Bridge]) -> list[str]:
    """The lanes `lane` may read through its bridges: one hop only, in bridge order.

    A–B and B–C bridged does not let A read C. Otherwise a few links would quietly join
    everything, which is the bleed walls exist to stop."""
    out: list[str] = []
    for b in bridges:
        other = None
        if b.reader == lane:
            other = b.source
        elif b.two_way and b.source == lane:
            other = b.reader
        if other is not None and other != lane and other not in out:
            out.append(other)
    return out


# --- recall --------------------------------------------------------------------------------

def where(own: str, bridged: Iterable[str] = (), witness: Optional[str] = None) -> Where:
    """A `where` for `recall.index_search`: entries of `own` and the `bridged` lanes only,
    and, with `witness`, only those the witness saw (an entry with no `witnesses` key was
    seen by everyone who may read its lane)."""
    readable = {own, *bridged}

    def ok(meta: dict) -> bool:
        if meta.get("lane") not in readable:
            return False
        if witness is not None and "witnesses" in meta:
            try:
                return witness in meta["witnesses"]
            except TypeError:
                return False
        return True
    return ok


def search(path, query: str, own: str, bridged: Iterable[str] = (), witness: Optional[str] = None,
           top_k: int = recall.RECALL_TOP_K) -> list[dict]:
    """`recall.index_search` over `own` and its bridged lanes, own-lane hits first (each
    group still best first), so `recall_block` spends the budget on this lane before others.
    The gate's median is taken over the readable entries only."""
    hits = recall.index_search(path, query, top_k, where=where(own, bridged, witness))
    return sorted(hits, key=lambda h: h.get("lane") != own)


# --- the bridged lanes' summary and state --------------------------------------------------

@dataclass
class LaneView:
    """What a bridge carries from one lane: its title, its summary (notes, optionally ending
    in a "Where things stand:" line) and its state. `state` defaults to the summary's stand."""
    title: str
    summary: str = ""
    state: str = ""


BRIDGE_HEADER = "From related conversations:"


def bridge_block(lanes: Sequence[LaneView], budget_chars: int, header: str = BRIDGE_HEADER) -> str:
    """The bridged lanes as one prompt block within `budget_chars`, or "".

    Give `lanes` in priority order (most recently active first). Every lane's title and
    state go in first, as many as fit; the room left then goes to each lane's newest notes,
    in lane order. Borrow the budget from the long-term block, as recall does: a bridge
    must not grow the prompt."""
    if not lanes or budget_chars <= len(header) + 1:
        return ""
    left = budget_chars - len(header)
    parts: list[tuple[str, list[str]]] = []
    for lane in lanes:
        notes, stand = rolling.split(lane.summary)
        state = (lane.state or stand or "").strip()
        head = f"[{lane.title.strip()}]" + (f" Where things stand: {state}" if state else "")
        if len(head) + 1 > left:
            continue
        left -= len(head) + 1
        parts.append((head, notes))
    if not parts:
        return ""
    chosen: list[list[str]] = []
    for _head, notes in parts:
        keep: list[str] = []
        for note in reversed(notes):
            line = note if note.lstrip().startswith("-") else f"- {note.strip()}"
            if len(line) + 1 > left:
                break
            keep.append(line)
            left -= len(line) + 1
        chosen.append(keep[::-1])
    lines = [header]
    for (head, _notes), keep in zip(parts, chosen):
        lines.append(head)
        lines.extend(keep)
    return "\n".join(lines)


# --- suggesting bridges --------------------------------------------------------------------
#
# A bridge joins whole lanes, so its bar is higher than recall's. Each of a lane's own
# entries is asked, as a query, of the other lanes; the query's best gated hit (the usual
# margin gate) is a vote for that hit's lane. Two lanes are suggested only when the votes go
# BOTH ways: at least RELATED_MIN_SHARE of A's queries land in B, and of B's in A.
#
# Why mutual: a lane with nothing related still lands every query somewhere. Measured with
# BGE-small int8 on tests/lanes_cases.py (10 lanes of 6 turns, 4 related pairs, task and
# role-play topics): related pairs voted for each other 4-6 of 6 in both directions; the
# strongest false pair was one-sided, tax-return -> deploy-keys 5 of 6 but 1 of 6 back, and
# python-tests -> ansible-deploy 3 but 1 back. Counting every hit instead of the best one
# put unrelated lanes at 4-5 of 6, no different from related ones. A small hand-built set:
# retune with an app's own lanes. tests/test_lanes_calibration.py re-measures it when the
# embedding model is installed.

RELATED_MIN_SHARE = 0.4       # of a lane's queries whose best hit is in the other lane, both ways
RELATED_MIN_QUERIES = 2       # and at least this many, both ways
RELATED_MAX_QUERIES = 12      # a lane's newest entries asked; enough evidence, bounded cost


@dataclass
class Related:
    """A lane worth suggesting as a bridge, and why."""
    lane: str
    share: float                                    # of `lane`'s queries landing in this lane
    back: float                                     # of this lane's queries landing in `lane`
    score: float                                    # mean score of the voting hits
    evidence: list[tuple[str, str, float]] = field(default_factory=list)  # (query, hit, score)
    shared_names: list[str] = field(default_factory=list)


def _queries(meta: list, lane: str, limit: int) -> list[str]:
    return [m.get("text", "") for m in meta
            if m.get("lane") == lane and (m.get("text") or "").strip()][-limit:]


def _votes(path, queries: Sequence[str], skip: set) -> dict:
    """lane -> [(query, hit text, score)] for each query's best gated hit outside `skip`."""
    def others(m: dict) -> bool:
        return "lane" in m and m["lane"] not in skip
    out: dict[str, list] = {}
    for q in queries:
        hits = recall.index_search(path, q, 1, where=others)
        if hits:
            h = hits[0]
            out.setdefault(h["lane"], []).append((q, h.get("text", ""), float(h["score"])))
    return out


def related(path, lane: str, *, exclude: Iterable[str] = (), names: Iterable[tuple[str, str]] = (),
            min_share: float = RELATED_MIN_SHARE, min_queries: int = RELATED_MIN_QUERIES,
            max_queries: int = RELATED_MAX_QUERIES) -> list[Related]:
    """Other lanes in the index at `path` that look related to `lane`, best first.

    `exclude`: lanes not to suggest (already bridged, or a suggestion the user rejected).
    `names`: (key, name) pairs (characters, projects); those named in both lanes are
    reported as `shared_names`, for the suggestion's evidence.

    Ranking only: the app shows the evidence and the user decides. Never raises."""
    try:
        meta = recall.index_meta(path)
        mine = _queries(meta, lane, max_queries)
        if not mine:
            return []
        votes = _votes(path, mine, {lane, *exclude})
        names = list(names)
        out = []
        for other, ev in votes.items():
            share = len(ev) / len(mine)
            if len(ev) < min_queries or share < min_share:
                continue
            theirs = _queries(meta, other, max_queries)
            if not theirs:
                continue
            back_ev = _votes(path, theirs, {other}).get(lane, [])
            back = len(back_ev) / len(theirs)
            if len(back_ev) < min_queries or back < min_share:
                continue
            ev = sorted(ev, key=lambda e: -e[2])
            r = Related(other, share, back, sum(e[2] for e in ev) / len(ev), ev)
            if names:
                in_mine = N.mentioned(" ".join(mine), names)
                in_theirs = set(N.mentioned(" ".join(theirs), names))
                r.shared_names = [k for k in in_mine if k in in_theirs]
            out.append(r)
        return sorted(out, key=lambda r: (-min(r.share, r.back), -r.score))
    except Exception as e:                        # noqa: BLE001 — best effort
        print(f"[lanes] related skipped: {e}", flush=True)
        return []


__all__ = ["Bridge", "reach", "where", "search", "LaneView", "bridge_block", "BRIDGE_HEADER",
           "Related", "related", "RELATED_MIN_SHARE", "RELATED_MIN_QUERIES", "RELATED_MAX_QUERIES"]
