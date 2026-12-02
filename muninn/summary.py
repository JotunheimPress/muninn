"""The rolling summary's closing "Where things stand:" line.

Both apps' rolling summaries are past-tense notes ending in ONE line that starts
"Where things stand:", which tells the model where the verbatim turns pick up
from. Without it, long chats drift back to earlier scenes (measured on
replies returning to earlier places at 4/24 before the line, 1/24 after).

The summary pass is capped (`summary_max_tokens`, 400 by default), and the line
comes LAST, so it is the first thing the cap cuts off, and the cut text, half
sentence included, was stored anyway.

So the line is handled in code rather than trusted to the cap:
  * a pass that hit the cap loses its last, cut-off line;
  * the newest stand line is pulled out of the notes (models also bold it, bullet
    it, or write two) and put back once, at the end;
  * when the pass produced no stand line, `stand_line_prompt` asks for just that
    line, in one short call over the tail of the events just folded.
The summary prompt itself is unchanged.
"""
from __future__ import annotations

import re
from typing import Awaitable, Callable, Optional

STAND_PREFIX = "Where things stand:"
STAND_MAX_TOKENS = 90          # one line; generous so the repair can't be cut itself
STAND_TAIL_CHARS = 2400        # how much of the newest transcript the repair reads

# "Where things stand: …", "- Where things stand: …", "**Where things stand:** …",
# "Where things stand - …". The body is what follows the label.
_STAND = re.compile(
    r"^\s*(?:[-*•]\s+)?(?:\*\*|__)?\s*where things stand\s*(?:\*\*|__)?\s*[:\-–—]?\s*(?:\*\*|__)?\s*(.*)$",
    re.I)
_COMPLETE = re.compile(r"[.!?…\"'”’)\]*]\s*$")


def stand_body(line: str) -> Optional[str]:
    """The text of a stand line, or None if `line` isn't one (or is empty)."""
    m = _STAND.match(line)
    if not m:
        return None
    body = m.group(1).strip().strip("*_").strip()
    return body or None


def finish(text: str, truncated: bool) -> tuple[str, Optional[str]]:
    """Split one summary pass into (notes, stand line body or None).

    `truncated`: the pass stopped at its token cap, so its last line was being
    written when it was cut. That line is dropped unless it visibly ended, and a
    cut-off stand line counts as no stand line at all.
    """
    lines = (text or "").strip().splitlines()
    if truncated and lines and not _COMPLETE.search(lines[-1]):
        lines = lines[:-1]
    stand = None
    notes = []
    for line in lines:
        body = stand_body(line)
        if body is not None:
            stand = body                    # the newest moment wins
        elif not re.match(r"^\s*(?:[-*•]\s+)?(?:\*\*|__)?\s*where things stand\b", line, re.I):
            notes.append(line)              # (an empty "Where things stand:" is dropped too)
    return "\n".join(notes).strip(), stand


def join(notes: str, stand: Optional[str]) -> str:
    """Notes, then exactly one stand line, last."""
    parts = [notes.strip()] if notes and notes.strip() else []
    if stand:
        parts.append(f"{STAND_PREFIX} {stand}")
    return "\n".join(parts)


def stand_line_prompt(transcript: str, who: str) -> str:
    """Ask for the stand line alone, from the newest events. `who` names the
    people it is about: "Mira and Eli" (a companion chat), "Wren" (a story's player)."""
    tail = transcript[-STAND_TAIL_CHARS:]
    if len(transcript) > STAND_TAIL_CHARS:
        tail = tail.split("\n", 1)[-1]      # start on a whole turn
    return (f"These are the latest events of a story:\n\n{tail}\n\n"
            f"Write ONE line that starts \"{STAND_PREFIX}\" saying where {who} "
            f"{'are' if ' and ' in who else 'is'}, who is with them, and what is happening "
            f"at the very end of these events. Past or present tense, plain words, one "
            f"sentence. Output only that line.")


async def repair_stand(generate: Callable[[str, dict], Awaitable[str]],
                       transcript: str, who: str) -> Optional[str]:
    """One short call for a missing stand line. None if it fails: the summary is
    still stored without it, which is what happened before, and the next fold
    tries again."""
    try:
        out = await generate(stand_line_prompt(transcript, who), {
            "max_length": STAND_MAX_TOKENS, "temperature": 0.3, "top_p": 0.9,
            "rep_pen": 1.05})
    except Exception:
        return None
    for line in (out or "").strip().splitlines():
        body = stand_body(line)
        if body:
            return body
    first = (out or "").strip().splitlines()
    # Asked for exactly this line; accept a bare sentence if the label was left off.
    if first and len(first[0]) <= 400 and not first[0].lower().startswith(("i ", "here")):
        return first[0].strip()
    return None
