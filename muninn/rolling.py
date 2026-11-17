"""A rolling summary that can't lose the story: append notes, condense the oldest.

The first summary design rewrote the whole summary on every fold ("Existing memory" + new
events -> "Updated memory") under one token cap. Two ways that loses the story, both
measured on Whimsy's campaign "The Merlin Legacy" (companion#94, #96):

* **The cap.** Once the rewritten summary filled the cap, each fold spent it re-copying the
  old notes and dropped the new events; only the "Where things stand" line stayed current.
  Replayed over 5 folds it filled by the third.
* **One bad pass replaces everything.** A model that read the prompt as more story stored new
  narration as the summary, and everything before it was gone.

So here:

* **Append.** A pass writes notes for the NEW events only, with the notes so far shown for
  context; its lines are added after the old ones (exact repeats dropped). The stand line is
  replaced (muninn.summary keeps exactly one, last).
* **Condense the oldest.** When the notes pass `budget_tokens`, one pass rewrites the oldest
  part (the lines beyond the newest `keep_share` of the budget) into fewer lines. The newest
  notes are never touched, so what just happened keeps its detail.
* **One gate for every pass** (`check`): empty, story-shaped (transcript labels or `[Name]`
  speaker tags), the prompt echoed, a condense that grew. A refused pass changes nothing; the
  caller keeps its old summary and its turns stay verbatim until the next try.
* **Notes that name someone nobody mentioned are dropped** (`ungrounded`, companion#96 A4):
  every name-like word in a note must be in what the pass read (the transcript, the notes so
  far) or in `known` (the app's cast). The Merlin Legacy's summary called Draconia "Draco
  Malfoy", a name from the books the model knows, not from the story. A wrong fact made of
  real names ("the Hat chose Gryffindor") gets through: this checks names, not facts.

Callers pass a `generate_full(prompt, params) -> (text, truncated)`, as `summary.repair_stand`
takes a `generate`. Nothing here stores anything.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Iterable, List, Optional, Tuple

from muninn import summary as S
from muninn.checks import clean_memory
from muninn.context import tokens

GenerateFull = Callable[[str, dict], Awaitable[Tuple[str, bool]]]

PASS_MAX_TOKENS = 450         # one append pass: notes for one transcript chunk + the stand line
CONDENSE_MAX_TOKENS = 600
KEEP_SHARE = 0.5              # of the budget, the newest notes a condense never touches
CONDENSE_TARGET = 0.4         # condensed part: at most this share of what it replaces
STORY_MAX_SHARE = 0.5         # more transcript-shaped lines than this: story, not notes
PARAMS = {"temperature": 0.5, "top_p": 0.9, "rep_pen": 1.05}

# Past tense leads, with a contrast: named only mid-list ("Past tense; one short line
# each…"), Cydonia wrote 4 of 9 one-fold chat summaries with present-tense notes ("Mira
# takes the warning seriously…") that the old chat prompt, which opened with the tense,
# mostly didn't (companion eval, 2026-11-17). The contrast uses pronouns, not names: a
# name in an example can end up in a note.
APPEND_PROMPT = (
    "You keep the memory of {what} as short notes in the past tense. Below are the notes "
    "so far, then new events. Write notes for the NEW events only: what happened, facts "
    "established, how {who} stand with each other, promises, and unresolved threads. "
    "Don't repeat anything the notes so far already say. Every note in the past tense "
    "(\"she agreed\", not \"she agrees\"); one short line each, starting with \"- \"; "
    "no headings; no quotes from the story; never continue the story. Then ONE line that "
    "starts \"Where things stand:\" saying where {who} are, who is with them, and what is "
    "happening at the last moment covered."
)
CONDENSE_PROMPT = (
    "These are the oldest notes from the memory of {what}. Rewrite them shorter, in at most "
    "{lines} lines: keep every name, fact, promise, discovery and unresolved thread that "
    "could matter later; merge notes about the same thing; drop repetition and minor "
    "moments. Past tense; one short line each, starting with \"- \"; no headings. Write only "
    "the notes."
)


@dataclass
class Result:
    summary: Optional[str]                       # the new summary, or None: keep the old one
    refused: List[str] = field(default_factory=list)   # why passes were refused
    condensed: bool = False
    ungrounded: List[str] = field(default_factory=list)  # notes dropped for naming strangers


def split(summary: str) -> Tuple[List[str], Optional[str]]:
    """(note lines, stand line body) of a stored summary."""
    notes, stand = S.finish(summary or "", False)
    return [l for l in notes.splitlines() if l.strip()], stand


def is_story(text: str, speakers: Iterable[str] = ()) -> bool:
    """Most lines open like a transcript: `Narration:`/`Narrator:`/`<speaker>:` or a
    `[Name]` speaker tag, markdown emphasis aside. Notes are "- " lines. The four broken
    Merlin Legacy summaries were 100% such lines; good passes 0%."""
    lines = [l for l in (text or "").splitlines()
             if l.strip() and S.stand_body(l.strip().lstrip("-*_ ")) is None]
    if not lines:
        return False
    names = ["narration", "narrator"] + [re.escape(s.lower()) for s in speakers if s and s.strip()]
    pat = re.compile(r"^[\s*_]*(?:(?:" + "|".join(names) + r")[\s*_]*:|\[[^\]\n]{1,60}\])", re.I)
    return sum(bool(pat.match(l)) for l in lines) / len(lines) > STORY_MAX_SHARE


def check(text: str, *, transcript: str = "", prompt: str = "",
          speakers: Iterable[str] = ()) -> Tuple[Optional[str], str]:
    """(cleaned text, "") or (None, why). The gate every pass goes through."""
    if not (text or "").strip():
        return None, "empty"
    if is_story(text, speakers):
        return None, "story, not notes"
    kept, _ = clean_memory(text, transcript=transcript, prompt=prompt, speakers=list(speakers))
    lines, stand = split(kept)
    if not lines and stand is None:
        return None, "nothing left after cleaning"
    return kept, ""


_WORD = re.compile(r"[A-Za-zÀ-ɏ][\wÀ-ɏ'’-]*")
_NOT_NAMES = {
    "i", "a", "an", "the", "he", "she", "they", "it", "we", "you", "his", "her", "their", "its",
    "our", "your", "my", "this", "that", "these", "those", "there", "here", "when", "after",
    "before", "once", "if", "and", "but", "or", "so", "in", "on", "at", "to", "for", "of", "with",
    "from", "by", "as", "is", "was", "has", "had", "not", "no", "where", "who", "while", "then",
    "both", "each", "all", "mr", "mrs", "ms", "miss", "professor", "lord", "lady", "sir",
}


def vocabulary(texts: Iterable[str]) -> set:
    """Every word in the texts, lowercased, possessives off: what a note may name."""
    out = set()
    for t in texts:
        for w in _WORD.findall(t or ""):
            out.add(re.sub(r"['’]s?$", "", w).lower())
    return out


_FORMS = ("s", "es", "n", "ns", "an", "ans")     # America/American(s), Weasley/Weasleys
_ADJ = ("ian", "ians", "ean", "eans", "ish", "ese", "an", "ans")  # Avalonian, Parisian, Japanese
_VERB_LIKE = re.compile(r"(?:s|ed|ing|ly)$")     # "Asks Brian…", "Watched Draconia…"
_IRREGULAR = frozenset("""saw met told heard felt knew found gave took left made kept thought
    became began brought caught got held lost ran sat said spoke stood taught understood wrote
    went came fought sent chose drew led let read meant paid put sought sold shook struck swore
    threw woke wore won see meet tell hear feel know find give take""".split())  # "Saw Brian…"


def _known(word: str, vocab: set) -> bool:
    """In `vocab` as it is or with a plural or nationality ending either way: not a near
    spelling ("Draco" is not "Draconia")."""
    w = word.lower()
    if w in vocab:
        return True
    if any(w.endswith(f) and w[:-len(f)] in vocab for f in _FORMS):
        return True
    for f in _ADJ:                              # an adjective made from a known place or people
        stem = w[:-len(f)]
        if w.endswith(f) and len(stem) >= 3 and (stem in vocab or stem + "e" in vocab):
            return True                         # ...dropping a final e: Rome/Roman, Europe/European
    return any(w + f in vocab for f in _FORMS)


def ungrounded(line: str, vocab: set) -> List[str]:
    """Name-like words in a note that `vocab` doesn't have: capitalised mid-sentence, or
    opening a sentence when the next word is capitalised too (a full name, "Draco Malfoy")
    and it doesn't read as a verb ("Asks Brian…"). A hyphenated word counts by its
    capitalised parts ("Muggle-born"). On The Merlin Legacy's stored and replayed summaries
    and notes (435 lines) these rules flag 10, every one a "Draco", and nothing else; a
    first version also flagged "America", "Muggle-born" and "Asks Brian". The limit: one
    unknown name opening a sentence ("Ron nods…") reads like any opening word, so it passes."""
    body = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line)
    out = []
    for sentence in re.split(r"(?<=[.!?:])\s+|\s+[—–]\s+", body):   # a ";" goes on
        words = [re.sub(r"['’]s?$", "", w) for w in _WORD.findall(sentence)]
        for i, w in enumerate(words):
            if len(w) < 2 or not w[0].isupper() or w.lower() in _NOT_NAMES:
                continue
            if i == 0 and (not (len(words) > 1 and words[1][:1].isupper()) or _VERB_LIKE.search(w.lower()) or w.lower() in _IRREGULAR):
                continue                    # an ordinary word opening the sentence
            parts = [p for p in w.split("-") if p[:1].isupper()]
            if parts and all(_known(p, vocab) for p in parts):
                continue
            out.append(w)
    return out


def grounded_lines(text: str, vocab: set) -> Tuple[str, List[str]]:
    """(text without notes that name someone not in `vocab`, the dropped notes). The stand
    line is kept: a stand line naming no one known is still the newest moment."""
    kept, dropped = [], []
    for line in (text or "").splitlines():
        if line.strip() and S.stand_body(line.strip().lstrip("-*_ ")) is None and ungrounded(line, vocab):
            dropped.append(line)
        else:
            kept.append(line)
    return "\n".join(kept), dropped


def _norm(line: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", line.lower()))


def _as_note(line: str) -> str:
    """One stored line: "- " in front, whatever bullet the model used."""
    body = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
    return f"- {body}" if body else ""


def append_prompt(notes: List[str], transcript: str, what: str, who: str) -> str:
    so_far = "\n".join(notes) if notes else "(none yet)"
    return (APPEND_PROMPT.format(what=what, who=who)
            + f"\n\nNotes so far:\n{so_far}\n\nNew events:\n{transcript}\n\nNotes for the new events:")


async def condense(generate_full: GenerateFull, notes: List[str], budget_tokens: int,
                   what: str) -> Tuple[Optional[List[str]], str]:
    """The notes with their oldest part rewritten shorter, or (None, why)."""
    keep, used = [], 0
    for line in reversed(notes):                  # the newest KEEP_SHARE of the budget stays
        if used + tokens(line) > budget_tokens * KEEP_SHARE:
            break
        keep.insert(0, line)
        used += tokens(line)
    old = notes[:len(notes) - len(keep)]
    if len(old) < 2:
        return None, "nothing old enough to condense"
    target = max(2, int(len(old) * CONDENSE_TARGET))
    prompt = CONDENSE_PROMPT.format(what=what, lines=target) + "\n\nNotes:\n" + "\n".join(old) + "\n\nShorter notes:"
    try:
        text, truncated = await generate_full(prompt, {"max_length": CONDENSE_MAX_TOKENS, **PARAMS})
    except Exception as exc:                      # noqa: BLE001 — best effort
        return None, f"condense failed: {exc}"
    text, _ = S.finish(text, truncated)
    kept, why = check(text, prompt=CONDENSE_PROMPT)   # the rules, not the notes it was given
    if kept is None:
        return None, f"condense: {why}"
    kept, invented = grounded_lines(kept, vocabulary(old))
    short = [n for n in (_as_note(l) for l in split(kept)[0]) if n]
    if invented and not short:
        return None, "condense: named people the notes don't"
    if not short or tokens("\n".join(short)) >= tokens("\n".join(old)):
        return None, "condense: not shorter"
    return short + keep, ""


async def fold(generate_full: GenerateFull, summary: str, transcript: str, *, what: str, who: str,
               speakers: Iterable[str] = (), known: Iterable[str] = (), budget_tokens: int = 1600,
               max_tokens: int = PASS_MAX_TOKENS,
               repair: Optional[Callable[[str, dict], Awaitable[str]]] = None) -> Result:
    """Fold one transcript chunk into `summary`. `what`: "this role-playing campaign";
    `who`: the people the stand line is about; `speakers`: the transcript's labels and
    names (for the gate and clean_memory). `known`: other names a note may use (the cast,
    the world); with the transcript and the notes so far, anything else named drops that
    note. `repair`: a plain generate for a missing stand line (summary.repair_stand).
    Result.summary None = keep the old summary."""
    out = Result(summary=None)
    speakers = list(speakers)
    notes, old_stand = split(summary)
    prompt = append_prompt(notes, transcript, what, who)
    try:
        text, truncated = await generate_full(prompt, {"max_length": max_tokens, **PARAMS})
    except Exception as exc:                      # noqa: BLE001 — best effort
        out.refused.append(f"failed: {exc}")
        return out
    kept, why = check(text, transcript=transcript, prompt=APPEND_PROMPT, speakers=speakers)
    if kept is None:
        out.refused.append(why)
        return out
    new_text, stand = S.finish(kept, truncated)
    vocab = vocabulary([transcript, *notes, *speakers, *known, who])
    new_text, out.ungrounded = grounded_lines(new_text, vocab)
    seen = {_norm(n) for n in notes}
    for line in new_text.splitlines():
        note = _as_note(line)
        if note and _norm(note) not in seen and not re.match(r"^- *(notes?|new events)\b.*:$", note, re.I):
            notes.append(note)
            seen.add(_norm(note))
    if stand is None and repair is not None:
        stand = await S.repair_stand(repair, transcript, who)
    stand = stand or old_stand
    if tokens("\n".join(notes)) > budget_tokens:
        shorter, why = await condense(generate_full, notes, budget_tokens, what)
        if shorter is None:
            out.refused.append(why)               # kept as is: over budget until a later try
        else:
            notes, out.condensed = shorter, True
    out.summary = S.join("\n".join(notes), stand)
    return out
