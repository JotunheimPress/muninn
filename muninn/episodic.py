"""What one character remembers about another: notes, and the moments behind a
relationship.

A relationship is numbers (trust 60, tension 10). Without a record of what
moved them, a character "trusts you" without remembering anything that earned
it, and the story has nothing to call back to. Two layers fix that:

  * **moments**: recorded when a single turn moves the relationship sharply, or
    a milestone fires. No model call: what the other person said, and the line
    of the reply about this character. The relationship's "why".
  * **notes**: what this character will remember about the other person, written
    at fold time by the app's own extraction prompt, cleaned and deduped here.

Storage is the app's (a PersonMemory per character pair); this module records,
caps and renders. Like everything in Muninn it never raises into a turn.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from muninn import facts, names, reinforce
from muninn.models import Relationship

MAX_NOTES = 8            # per character pair; oldest go first
NOTE_MAX_CHARS = 160
MAX_MOMENTS = 6          # the strongest are kept when over (newest on a tie)
MOMENT_MIN = 6.0         # |Δaffection| + |Δtrust| + |Δtension| in one turn to count
SAID_MAX_CHARS = 140
SHOWN_MAX_CHARS = 200
RENDER_NOTES = 3         # notes shown in a prompt
RENDER_BUDGET = 480      # characters per character pair in a prompt

_AXES = ("affection", "trust", "tension")


def _now() -> str:
    return datetime.now().isoformat()


class Note(BaseModel):
    text: str
    origin: str = "auto"                  # "auto" (extracted) | "user" (hand-written) | an app's
                                          # own kind, e.g. "quest"; only "auto" is evicted first
    created_at: str = Field(default_factory=_now)
    seen: list[str] = []                  # days a later fold restated it (muninn.reinforce)


class Moment(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)   # so a UI can review and remove one
    at: int = 0                           # message index of the reply
    emotion: str = ""
    delta: dict = {}                      # axis -> change this turn
    said: str = ""                        # what the other person said (the player's line)
    shown: str = ""                       # the reply's line about this character
    milestone: str = ""                   # milestone id, if one fired
    created_at: str = Field(default_factory=_now)

    @property
    def strength(self) -> float:
        return sum(abs(v) for v in self.delta.values())


class PersonMemory(BaseModel):
    """One character's memory of one other person (an NPC of the player)."""
    notes: list[Note] = []
    moments: list[Moment] = []


def axes(rel: Relationship) -> dict:
    return {a: getattr(rel, a) for a in _AXES}


def record_moment(mem: PersonMemory, before: dict, after: Relationship, *, emotion: str,
                  said: str, reply: str, name: str, at: int, milestone: str = "",
                  min_strength: float = MOMENT_MIN) -> Optional[Moment]:
    """Record this turn as a moment if it moved the relationship enough, or a
    milestone fired. Returns the moment, or None."""
    delta = {a: round(getattr(after, a) - before.get(a, 0.0), 2) for a in _AXES}
    strength = sum(abs(v) for v in delta.values())
    if strength < min_strength and not milestone:
        return None
    m = Moment(at=at, emotion=emotion, delta=delta, milestone=milestone,
               said=names.trim(said or "", SAID_MAX_CHARS),
               shown=names.lines_about(reply, name, SHOWN_MAX_CHARS)
               or names.trim(reply, SHOWN_MAX_CHARS))
    mem.moments.append(m)
    if len(mem.moments) > MAX_MOMENTS:
        # Drop the weakest; a milestone counts as strongest. Newest wins a tie.
        ranked = sorted(range(len(mem.moments)),
                        key=lambda i: (bool(mem.moments[i].milestone), mem.moments[i].strength, i))
        drop = set(ranked[:len(mem.moments) - MAX_MOMENTS])
        mem.moments = [x for i, x in enumerate(mem.moments) if i not in drop]
    return m


def add_notes(mem: PersonMemory, candidates: list[str], origin: str = "auto",
              today: Optional[str] = None) -> list[str]:
    """Add new notes (deduped against what is stored, semantically when the embedder
    is there), evicting over MAX_NOTES. Returns what was added.

    A candidate that restates a stored note reinforces it (`muninn.reinforce`), so a
    note that keeps coming up outlasts one said once. Over the cap the weakest auto
    note goes; with nothing reinforced that is the oldest, as before.

    `origin` other than "auto" (a hand-written note, a recorded quest outcome) is only
    evicted when no auto note is left: a fact the app knows for certain must not be
    pushed out by one a model extracted."""
    clean = [" ".join(c.split())[:NOTE_MAX_CHARS] for c in candidates if c and c.strip()]
    new = []
    for m in facts.match_facts(clean, [n.text for n in mem.notes]):
        if m.index is not None:
            note = mem.notes[m.index]
            note.seen = reinforce.seen_add(note.seen, today, created=note.created_at)
        elif m.new:
            mem.notes.append(Note(text=m.text, origin=origin))
            new.append(m.text)
    mem.notes, _ = reinforce.evict(mem.notes, MAX_NOTES, created=lambda n: n.created_at,
                                   seen=lambda n: n.seen, curated=lambda n: n.origin != "auto",
                                   today=today)
    return new


def render(mem: Optional[PersonMemory], name: str, other: str,
           max_notes: int = RENDER_NOTES, budget: int = RENDER_BUDGET) -> str:
    """One compact line for a prompt, or "": the newest notes, then the most recent
    strong moment. Drops whole items to fit `budget`, never cuts one mid-way."""
    if mem is None or (not mem.notes and not mem.moments):
        return ""
    parts = []
    notes = [n.text.rstrip(".") for n in mem.notes[-max_notes:]]
    if notes:
        parts.append(f"{name} remembers about {other}: " + "; ".join(notes) + ".")
    if mem.moments:
        m = mem.moments[-1]
        said = f"{other}: \"{m.said}\" — " if m.said else ""
        parts.append(f"A moment {name} remembers: {said}{m.shown}")
    out = " ".join(parts)
    while len(out) > budget and notes:
        notes.pop(0)                         # the oldest note goes first
        parts[0] = (f"{name} remembers about {other}: " + "; ".join(notes) + ".") if notes else ""
        out = " ".join(p for p in parts if p)
    if len(out) > budget:
        out = parts[0] if parts[0] and len(parts[0]) <= budget else ""
    return out
