"""Reinforcement: a memory that keeps coming up outlasts one mentioned once.

Without this, every capped store in Muninn evicts by age: the long-term bullets
(`consolidate`), an NPC's notes (`episodic`) and an app's auto facts. A detail the
user raises in every chat goes exactly when one raised once would, because a
repeat is dropped by dedupe and leaves no trace.

So each item keeps the days it was re-confirmed (`seen`): a dedupe hit adds
today. Strength is ACT-R base-level activation with power-law decay (Anderson &
Schooler), where creation counts as the first sighting:

    strength = ln(1 + age_created^-d + ALPHA * sum(age_seen^-d))      ages in days, >= 1

Decay never deletes anything. Strength only decides which item goes first when a
store is over its cap. With nothing reinforced, strength falls with age, so the
order is the old one: oldest first.

Ported in spirit from claude-mem (thedotmack/claude-mem, Apache-2.0,
src/services/reinforcement/). Two choices kept from it: a second sighting on the
same day does nothing (one long chat can't inflate an item), and the newest
quarter of a store is never evicted for being weak (it hasn't had time to be
seen again). Never raises.
"""
from __future__ import annotations

import math
from datetime import date, datetime
from typing import Callable, Optional, Sequence, TypeVar

DECAY = 0.5          # the canonical ACT-R exponent
# Weight of a re-sighting relative to creation. claude-mem uses 1 (and ships it off);
# at 1 a note made a month ago and restated two days ago (ln(1 + .17 + .71) = .63)
# still loses to a one-off note from today (ln 2 = .69), which is exactly what this
# module exists to prevent. At 2 the repeat wins (.95). A starting point, not a
# measurement: the evals decide it (MEMORY_CORE_PLAN phase 7).
ALPHA = 2.0
MAX_SEEN = 10        # sightings kept per item; older ones add little under the decay
HEAD_SHARE = 0.25    # newest share of a store protected from strength-based eviction

T = TypeVar("T")


def day(when: Optional[datetime | date | str] = None) -> str:
    """`YYYY-MM-DD` for `when` (default: today, local time, as the apps' timestamps are)."""
    if when is None:
        return date.today().isoformat()
    if isinstance(when, str):
        return when[:10]
    return when.isoformat()[:10]


def _age(d: str, today: date) -> int:
    try:
        then = date.fromisoformat(d[:10])
    except (TypeError, ValueError):
        return 1                                  # unreadable date: count it as new, not as ancient
    return max(1, (today - then).days)


def seen_add(seen: Sequence[str], today: Optional[str] = None, created: str = "") -> list[str]:
    """`seen` with today added: unchanged when today is already there or is the creation
    day (`created`), oldest dropped past MAX_SEEN."""
    d = day(today)
    out = [s for s in (seen or []) if isinstance(s, str) and s]
    if d in out or (created and day(created) == d):
        return out
    out.append(d)
    return out[-MAX_SEEN:]


def strength(created: str, seen: Sequence[str] = (), today: Optional[str] = None,
             alpha: float = ALPHA) -> float:
    """ACT-R activation of an item created on `created` and re-seen on the days in `seen`."""
    t = date.fromisoformat(day(today))
    born = day(created) if created else day(today)
    total = _age(born, t) ** -DECAY
    for s in seen or []:
        if isinstance(s, str) and s[:10] != born:     # creation is already counted
            total += alpha * _age(s, t) ** -DECAY
    return math.log(1 + total)


def evict(items: list[T], cap: int, *, created: Callable[[T], str],
          seen: Callable[[T], Sequence[str]], curated: Callable[[T], bool] = lambda _: False,
          today: Optional[str] = None, alpha: float = ALPHA) -> tuple[list[T], list[T]]:
    """(kept, evicted) for a store ordered oldest first, cut to `cap`. Kept order is preserved.

    Goes first, in order: auto items outside the protected newest quarter, weakest
    first (oldest on a tie); then auto items inside it, oldest first; then curated
    items, oldest first. A curated item is never pushed out while an auto one remains.
    """
    over = len(items) - max(0, cap)
    if over <= 0:
        return list(items), []
    head = max(1, math.ceil(len(items) * HEAD_SHARE))
    protected = set(range(len(items) - head, len(items)))
    auto = [i for i in range(len(items)) if not curated(items[i])]

    def power(i: int) -> float:
        try:
            return strength(created(items[i]), seen(items[i]), today, alpha)
        except Exception:
            return 0.0

    order = sorted((i for i in auto if i not in protected), key=lambda i: (power(i), i))
    order += [i for i in auto if i in protected]
    order += [i for i in range(len(items)) if curated(items[i])]
    gone = set(order[:over])
    return ([x for i, x in enumerate(items) if i not in gone],
            [x for i, x in enumerate(items) if i in gone])
