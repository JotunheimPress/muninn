"""Finding characters in text by name.

Whole words only, so "Al" is not found in "also" or "Alder", and titles are
skipped, so "Gareth" finds "Sir Gareth" and "Ashcombe" finds "Lord Ashcombe".
Substring matching (Rhapsode's first presence check) matched short names inside
ordinary words and missed two-word names written in part.
"""
from __future__ import annotations

import re
from typing import Iterable

TITLES = {"sir", "lord", "lady", "dame", "master", "mistress", "captain", "brother",
          "sister", "father", "mother", "king", "queen", "prince", "princess", "doctor",
          "dr", "old", "young", "the", "of"}

# Titles that also work as "the <title>" for the one person holding them: "the
# captain" is Captain Imra. Honorifics like Sir or Dame don't ("the sir").
ROLE_TITLES = {"captain", "lord", "lady", "king", "queen", "prince", "princess", "doctor",
               "master", "mistress", "abbot", "abbess", "magistrate", "sergeant", "commander",
               "general", "baron", "baroness", "duke", "duchess", "count", "countess", "chief"}

_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+['\"’”]*|\n|$)")


def pattern(name: str) -> re.Pattern:
    """Whole-word match for the full name, any untitled part of it of 3+ letters, and
    "the <title>" when the name starts with a role title ("the captain")."""
    words = re.findall(r"[\w'-]+", name)
    parts = [w for w in words if w.lower() not in TITLES and w.lower() not in ROLE_TITLES
             and len(w) >= 3]
    alts = [re.escape(name)] + [re.escape(w) for w in parts]
    if words and words[0].lower() in ROLE_TITLES and len(words) > 1:
        alts.append(r"the\s+" + re.escape(words[0]))
    # Apostrophes are boundaries: a name right after an opening quote ('Ivo, …) or
    # with a possessive (Ivo's eyes) must match. Treating ' as part of a word missed
    # both, which dropped a confession from the witness's own memory.
    return re.compile(r"(?<![\w-])(?:" + "|".join(alts) + r")(?![\w-])", re.I)


def mentioned(text: str, names: Iterable[tuple[str, str]]) -> list[str]:
    """Keys of the (key, name) pairs named in `text`, in order of first mention."""
    found = []
    for key, name in names:
        if not name:
            continue
        m = pattern(name).search(text or "")
        if m:
            found.append((m.start(), key))
    return [k for _, k in sorted(found)]


def lines_about(text: str, name: str, max_chars: int = 200) -> str:
    """The first sentence of `text` that names `name` (with the one after it if it
    fits), trimmed to `max_chars`; "" if the name isn't there."""
    pat = pattern(name)
    sents = [m.group(0).strip() for m in _SENTENCE.finditer(text or "") if m.group(0).strip()]
    for i, s in enumerate(sents):
        if pat.search(s):
            out = s
            if i + 1 < len(sents) and len(out) + 1 + len(sents[i + 1]) <= max_chars:
                out += " " + sents[i + 1]
            return trim(out, max_chars)
    return ""


def trim(s: str, n: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0].rstrip(",;:") + " …"
