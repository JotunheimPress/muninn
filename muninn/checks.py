"""Output checks: drop the lines of a memory pass that aren't memory.

`text.strip_reasoning` removes reasoning the model wrapped in tags. These checks
catch what a model writes with no tag at all:

  * talk about the task: "Here is the updated memory:", "*I'll update Jonah's
    memory with Mira…*", "The existing memory already mentions…", "No new
    durable facts.";
  * a whole line in single asterisks: an aside or a pasted roleplay action,
    never a note;
  * the prompt's own rules echoed back ("- Terse bullets, one line each…");
  * the transcript pasted in as memory: "Jonah: Next month we sail the Kestrel…"
    where those exact words are in the conversation being folded.

Each check is a line filter that drops what fails and keeps the rest. A memory
note is about the people and events, in the third person, so every rule here
targets text that is about the *task* or is a *copy* of an input. A pass that
loses every line comes back empty, which callers already treat as a failed
pass: nothing is stored and the next fold retries.

The stand line (muninn.summary) is never touched.
"""
from __future__ import annotations

import re
from typing import Iterable

from muninn.summary import stand_body

# Talk about the task rather than notes about people. Anchored to the start of the
# line (after bullets/asterisks), or to phrases no memory note has a reason to use.
_TASK_START = re.compile(
    r"^\W*(?:"
    r"here(?:'s| is| are)\b.*\b(?:memory|memories|summary|notes|update|bullets?|facts?)\b"
    r"|(?:updated|new|revised|current|existing|final)\s+(?:memory|summary|notes|facts)\b\W*$"
    r"|memory(?:\s+of\s+\w+)?\s*:\s*$"
    r"|(?:let me|let's|okay|ok|alright|note:)\b"
    r"|(?:there (?:are|were|is) )?no (?:(?:new|durable|additional|other|further) )+"
    r"(?:facts?|information|memories|details|changes|updates|events)\b"
    r"|none\W*$|output\s*:"
    r")", re.I)
# First-person task talk ("I'll update…", "I need to condense…"). Off for a story told
# in the first person, where "I promised to return to the inn" is a real note.
_FIRST_PERSON = re.compile(
    r"^\W*(?:i|i'll|i'd|i've|i'm|i will|i need|i should|i must|i won't|now,? i)\b"
    r"|\bI(?:'ll| will| need to| should| must| have to)\s+(?:write|update|rewrite|create|condense"
    r"|summari[sz]e|record|keep|include|fold|format|add|list|extract|note)\b", re.I)
_TASK_ANYWHERE = re.compile(
    r"\b(?:(?:existing|updated|previous|current|durable)\s+memory|this memory|the memory (?:above|below)"
    r"|the prompt|the instructions|as instructed|as requested|bullet points?|terse bullets?"
    r"|(?:update|rewrite|revise|create|condense|format|write)\w*\s+(?:the|this|my|a new)\s+(?:memory|summary|notes)"
    r"|(?:memory|compact|summary) notes)\b",
    re.I)
# A whole line in single asterisks (not **bold**), with or without a bullet.
_ITALIC_LINE = re.compile(r"^\s*(?:[-•]\s*)?\*(?!\*)(?:.*?)(?<!\*)\*\s*[.:]?\s*$")
_SPEAKER_LINE = re.compile(r"^\W*([^:\n]{1,40}?)\s*:\s*(.+)$")
_LABEL = re.compile(r"^([^:\n]{1,40}?):\s", re.M)

_WORD = re.compile(r"[a-z0-9']+")


def _words(s: str) -> list[str]:
    return _WORD.findall(s.lower())


def _norm(s: str) -> str:
    return " ".join(_words(s))


def is_task_talk(line: str, first_person_ok: bool = False) -> bool:
    return bool(_TASK_START.match(line) or _TASK_ANYWHERE.search(line) or _ITALIC_LINE.match(line)
                or (not first_person_ok and _FIRST_PERSON.match(line)))


def _rule_sets(prompt: str) -> list[set]:
    """Word sets of the prompt's rule lines and sentences (≥6 words each)."""
    lines = (prompt or "").splitlines()
    parts = lines + [s for l in lines for s in re.split(r"(?<=[.!?])\s+", l)]
    return [set(_words(s)) for s in parts if len(_words(s)) >= 6]


def _echoes(line: str, rules: list[set]) -> bool:
    w = set(_words(line))
    if len(w) < 6:
        return False
    return any(len(w & r) / len(w | r) >= 0.6 for r in rules)


def _pasted(line: str, speakers: set, transcript_norm: str) -> bool:
    m = _SPEAKER_LINE.match(line)
    if not m or m.group(1).strip().lower() not in speakers:
        return False
    body = _norm(m.group(2))
    return len(body) >= 20 and body[:80] in transcript_norm


def clean_memory(text: str, *, transcript: str = "", prompt: str = "",
                 speakers: Iterable[str] = (),
                 first_person_ok: bool = False) -> tuple[str, list[str]]:
    """(kept text, dropped lines). `transcript` is the conversation the pass read,
    with "Name: text" lines (speakers are read from its labels, plus `speakers`);
    `prompt` is the instruction it was given, whose rules must not come back.
    `first_person_ok`: the story is told in the first person (a story app's player)."""
    rules = _rule_sets(prompt)
    names = {s.strip().lower() for s in speakers if s and s.strip()}
    names |= {m.group(1).strip().lower() for m in _LABEL.finditer(transcript or "")}
    tnorm = _norm(transcript or "")

    kept, dropped = [], []
    for line in (text or "").splitlines():
        if not line.strip() or stand_body(line) is not None:
            kept.append(line)
            continue
        if (is_task_talk(line, first_person_ok) or _echoes(line, rules)
                or _pasted(line, names, tnorm)):
            dropped.append(line)
        else:
            kept.append(line)
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return out, dropped


def keep_facts(candidates: list[str], *, prompt: str = "") -> list[str]:
    """Candidate facts that are facts: not task talk, not the prompt echoed back."""
    rules = _rule_sets(prompt)
    return [c for c in candidates if not is_task_talk(c) and not _echoes(c, rules)]
