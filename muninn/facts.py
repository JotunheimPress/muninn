"""Dropping candidate facts that restate something already stored.

Moved from Pantheon's services/memory.py (`_dedupe_facts`).
"""
from __future__ import annotations

from muninn import embeddings

DEDUPE_SIM = 0.86    # cosine above this against an existing fact -> drop


def dedupe_facts(candidates: list[str], existing: list[str],
                 threshold: float = DEDUPE_SIM) -> list[str]:
    """Drop candidates that restate something already stored.

    The prompt is TOLD to skip known facts and does not reliably comply — given
    two known facts and a conversation restating them, it re-emitted both
    verbatim. Semantic comparison catches that, and also catches the rewordings
    a string match would miss ("Eli owns a dog named Biscuit" vs "Eli has a dog
    called Biscuit"). Falls back to normalized string equality when the embedder
    isn't available.
    """
    out: list[str] = []
    if not candidates:
        return out
    norm = lambda t: " ".join(t.lower().replace(".", "").split())
    seen = {norm(e) for e in existing}

    vectors = None
    if existing and embeddings.available():
        try:
            vectors = embeddings.encode(existing)
        except Exception:
            vectors = None

    for c in candidates:
        if norm(c) in seen:
            continue
        if vectors is not None:
            try:
                if float((vectors @ embeddings.encode([c])[0]).max()) >= threshold:
                    continue
            except Exception:
                pass
        out.append(c)
        seen.add(norm(c))
    return out
