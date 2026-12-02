"""Long-term memory as a list that only grows by appending, with a review pass that only deletes.

The old way rewrote the whole long-term summary on every fold, from the previous
summary plus the new transcript. Early material then survived only if the model
kept choosing to copy it, every time, and a rule like "replace what changed"
pushed it towards dropping things. Measured on a companion-app eval: a detail from the
first of three chats was lost in 1 of 3 runs.

Here the two jobs are split, and neither rewrites existing text:

  * **fold** (`append`): the model writes only the NEW bullets for the turns being
    folded. Existing bullets aren't in its output, so it can't drop or reword them.
    Near-duplicates are dropped in code (`muninn.facts.dedupe_facts`).
  * **review** (`review_prompt` + `parse_drops` + `drop`): once a chat is finished,
    the model is shown the numbered list and names the bullets that are no longer
    true (a plan later cancelled) or repeat another bullet. Code deletes exactly
    those. An answer that would delete more than `MAX_DROP_SHARE` of the list is
    ignored, since "1-10" is a broken answer, not a review.

Over `cap`, the oldest bullets go (`append`), or with `Bullet` items the weakest
ones, where a bullet a later fold restated counts as stronger (`append_items`,
`muninn.reinforce`). Callers that keep a recall index can put the
evicted bullets there, so they stay findable when relevant.

The prompts are the app's; this module parses, merges and caps. Never raises.
"""
from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field

from muninn import facts, reinforce

MAX_DROP_SHARE = 0.5      # a review may delete at most this share of the list in one pass

_BULLET = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+")
# Not a bullet: a rule ("---"), or a label the model put above its list ("**New bullets:**").
_NOT_NOTE = re.compile(r"^\W*$|^\W*(?:new|updated|additional)?\s*(?:bullets?|memory|notes)\W*$", re.I)
_NONE = re.compile(r"^\W*(?:none|nothing(?: new)?|no new\b.*)\W*$", re.I)


def bullets(text: str) -> list[str]:
    """The bullet lines of a memory text, without their markers. Blank lines are
    skipped; a line without a marker counts as a bullet too (a user's edit)."""
    out = []
    for line in (text or "").splitlines():
        line = _BULLET.sub("", line).strip()
        if line and not _NOT_NOTE.match(line):
            out.append(line)
    return out


# A note is one short statement about people and events. What a model writes around
# its list on a fold pass, read from the outputs (companion-app eval, 2026-11-05):
NOTE_MAX_CHARS = 200                                   # longer = a reasoning paragraph
_TAG = re.compile(r"</?\s*[a-z_]{2,20}\s*>", re.I)       # "</assinking>", "<think>"
_DIALOGUE = re.compile(r"^[^:\n]{1,40}:\s*[\"“*]")         # 'Mira: "Do you have any pets?"'
_META = re.compile(
    r"\b(?:these are|this is|nothing (?:else |more )?(?:needs|to add|new)|new (?:facts?|information|events)"
    r"|(?:the|these|this) (?:new )?(?:events?|conversation|transcript|statements?|facts?|information) "
    r"(?:contains?|reveals?|shows?|includes?|mentions?|are|is)"
    r"|(?:statements?|facts?|information|things?) (?:about (?:herself|himself|themselves|her|his|their) "
    r"(?:life|lives)|that (?:stay|remain)s? true)"
    r"|needs? to be (?:added|recorded|inferred|interpreted)|previously in the memory"
    r"|explicit(?:ly)? (?:statements?|stated))\b", re.I)


def is_note(line: str) -> bool:
    """A line a fold pass may store: not a tag, a dialogue line, talk about the task
    ("These are all new facts…", "Here are Priya's statements that stay true:"), a
    heading (ends with a colon) or a paragraph."""
    t = line.strip()
    return bool(t) and not (
        len(t) > NOTE_MAX_CHARS or _TAG.search(t) or _DIALOGUE.match(t)
        or _META.search(t) or t.endswith(":"))


def notes(text: str) -> tuple[list[str], list[str]]:
    """(notes, dropped lines) of a fold pass's answer."""
    items = bullets(text)
    return [b for b in items if is_note(b)], [b for b in items if not is_note(b)]


def render(items: list[str]) -> str:
    return "\n".join(f"- {b}" for b in items)


def says_none(answer: str) -> bool:
    """The model answered that there is nothing new: a successful pass, not a failure."""
    lines = [l for l in (answer or "").splitlines() if l.strip()]
    return bool(lines) and all(_NONE.match(_BULLET.sub("", l)) for l in lines)


def append(existing: list[str], new: list[str], cap: int,
           dedupe_sim: float = facts.DEDUPE_SIM) -> tuple[list[str], list[str], list[str]]:
    """(kept list, bullets actually added, bullets evicted for the cap).

    New bullets that restate an existing one are dropped; the oldest bullets go
    once the list passes `cap`."""
    added = facts.dedupe_facts(new, existing, threshold=dedupe_sim)
    merged = existing + added
    over = max(0, len(merged) - cap)
    return merged[over:], added, merged[:over]


class Bullet(BaseModel):
    """One long-term bullet with what `muninn.reinforce` needs. The app stores a list
    of these beside the rendered text; `sync` rebuilds it after a hand edit."""
    text: str
    created_at: str = Field(default_factory=reinforce.day)
    seen: list[str] = []


def sync(text: str, items: list[Bullet], today: Optional[str] = None) -> list[Bullet]:
    """The bullets of `text` as Bullet items, keeping the dates of any stored item with
    the same line. A line added by hand (or stored before items existed) starts today."""
    pool: dict[str, list[Bullet]] = {}
    for b in items or []:
        pool.setdefault(b.text, []).append(b)
    out = []
    for line in bullets(text):
        same = pool.get(line)
        out.append(same.pop(0) if same else Bullet(text=line, created_at=reinforce.day(today)))
    return out


def append_items(existing: list[Bullet], new: list[str], cap: int,
                 dedupe_sim: float = facts.DEDUPE_SIM, today: Optional[str] = None
                 ) -> tuple[list[Bullet], list[str], list[Bullet], list[str]]:
    """(kept, bullets added, bullets evicted, bullets reinforced).

    Like `append`, but a new bullet that restates a stored one marks that one as seen
    today instead of vanishing, and over `cap` the weakest bullet goes. With nothing
    reinforced that is the oldest, so this matches `append` until a repeat happens."""
    items = list(existing)
    added, again = [], []
    for m in facts.match_facts(new, [b.text for b in items], threshold=dedupe_sim):
        if m.index is not None:
            b = items[m.index]
            seen = reinforce.seen_add(b.seen, today, created=b.created_at)
            if seen != b.seen:
                items[m.index] = b.model_copy(update={"seen": seen})
                again.append(b.text)
        elif m.new:
            items.append(Bullet(text=m.text, created_at=reinforce.day(today)))
            added.append(m.text)
    kept, gone = reinforce.evict(items, cap, created=lambda b: b.created_at,
                                 seen=lambda b: b.seen, today=today)
    return kept, added, gone, again


def review_prompt(items: list[str]) -> str:
    """The numbered list, for the app's review instruction to precede."""
    return "\n".join(f"{i}. {b}" for i, b in enumerate(items, 1))


_DELETE_LINE = re.compile(r"^\W*delete\W*:\s*(.*)$", re.I)
_ONLY_NUMBERS = re.compile(r"^[\d\s,;&and–-]+$", re.I)


def parse_drops(answer: str, n: int) -> set[int]:
    """0-based indexes named in a review answer's last "DELETE: 3, 5" line.

    Models reason before answering, and the reasoning is full of bullet numbers,
    including the ones to keep ("1 should go because 5 says the trip is off"):
    reading every number in the text deleted the cancellation along with the plan.
    So only the last DELETE line counts, or an answer that is nothing but numbers.
    Only numbers 1..n count; ranges are read ("2-4"). Empty for NONE, for an answer
    with no such line, or for one that would delete more than MAX_DROP_SHARE."""
    if not answer or n <= 0:
        return set()
    lines = [m.group(1) for m in map(_DELETE_LINE.match, answer.splitlines()) if m]
    if lines:
        answer = lines[-1]
    elif not _ONLY_NUMBERS.match(answer.strip()):
        return set()
    if says_none(answer):
        return set()
    picked: set[int] = set()
    for a, b in re.findall(r"\b(\d{1,3})(?:\s*[-–]\s*(\d{1,3}))?\b", answer):
        lo, hi = int(a), int(b or a)
        for k in range(lo, min(hi, n) + 1):
            if 1 <= k <= n:
                picked.add(k - 1)
    if len(picked) > n * MAX_DROP_SHARE:
        return set()
    return picked


def drop(items: list[str], idx: set[int]) -> tuple[list[str], list[str]]:
    """(kept, dropped)."""
    return ([b for i, b in enumerate(items) if i not in idx],
            [b for i, b in enumerate(items) if i in idx])
