"""Long-term memory as a list that only grows by appending, with a review pass that only deletes.

The old way rewrote the whole long-term summary on every fold, from the previous
summary plus the new transcript. Early material then survived only if the model
kept choosing to copy it, every time, and a rule like "replace what changed"
pushed it towards dropping things. Measured on Pantheon's eval: a detail from the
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

Over `cap`, the oldest bullets go. Callers that keep a recall index can put the
evicted bullets there, so they stay findable when relevant.

The prompts are the app's; this module parses, merges and caps. Never raises.
"""
from __future__ import annotations

import re

from muninn import facts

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


def review_prompt(items: list[str]) -> str:
    """The numbered list, for the app's review instruction to precede."""
    return "\n".join(f"{i}. {b}" for i, b in enumerate(items, 1))


def parse_drops(answer: str, n: int) -> set[int]:
    """0-based indexes named in a review answer ("3, 5", "Drop: 2 and 7", "NONE").

    Only numbers 1..n count; ranges are read ("2-4"). Returns an empty set for
    NONE, for an unreadable answer, or for one that would delete more than
    MAX_DROP_SHARE of the list."""
    if not answer or n <= 0 or says_none(answer):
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
