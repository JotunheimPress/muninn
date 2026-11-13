"""Semantic recall: an embedding index per scope, and a conservative relevance gate.

Moved from Pantheon's services/memory.py. Index files are `.vec.npz` (vectors +
JSON meta), deliberately not `.json`, so nothing globbing for JSON models ever
mistakes one for a record.
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np

from muninn import embeddings


# ---------------------------------------------------------------------------
# Semantic recall (MEMORY_PLAN Phase 4)
# ---------------------------------------------------------------------------
# The long-term summary above is lossy by design — it keeps what matters in
# general and drops specifics. This recovers the specifics: past turns and facts
# are embedded once, and the turn the user just typed retrieves the few that
# actually relate to it.
#
# Layered ON TOP of the long-term store rather than replacing it, and sharing its character
# budget rather than adding to it, so enabling recall can't silently double the
# memory footprint of every prompt.
#
# Everything here is best-effort: no embedding model baked in, an onnxruntime
# failure, a corrupt index — all degrade to "no recall block" and leave the chat
# turn untouched. Never raise into the hot path.

RECALL_TOP_K = 4
RECALL_MAX_VECTORS = 2000      # per pairing; ~3 MB at 384 dims, oldest turns evicted first
RECALL_MAX_CHARS = 240         # per stored entry, so one long turn can't dominate

# Recall shares LONGTERM_BUDGET_CHARS rather than adding to it, but long-term goes
# on filling that budget as facts accumulate — which left recall exactly nothing
# in precisely the mature pairings it exists to serve, the opposite of the point.
# So long-term yields this slice, and ONLY on a turn where recall actually
# retrieved something: ~2 full-length snippets, or 3-4 typical ones, against a
# long-term block that still has 1800 of its 2400 characters. The margin gate is
# conservative, so most turns retrieve nothing and long-term keeps all 2400.
RECALL_RESERVE_CHARS = 600

# Relevance gate. BGE's absolute cosine scores are NOT calibrated — measured on a
# companion-shaped corpus, "hello" scored 0.541 while the genuinely relevant
# "what can't I eat?" scored 0.523, so any fixed floor either lets greetings
# through or drops real hits. What DOES separate them is the margin between the
# best hit and the median hit: relevant queries scored >= 0.114 above median,
# irrelevant ones <= 0.094. Hence a margin gate, with the raw floor kept only as
# a loose sanity check.
#
# Calibrated on 8 documents and 13 queries — a heuristic, not a validated
# threshold. Retune here if recall starts surfacing noise.
RECALL_MIN_MARGIN = 0.10
RECALL_MIN_SCORE = 0.45
RECALL_MIN_INDEX = 3           # below this the median is too noisy to gate on
RECALL_MIN_QUERY_WORDS = 3     # "hello" / "ok" / "thanks" retrieve nothing
RECALL_MIN_TEXT = 20           # skip trivially short turns ("ok", "sure", "Hey.")


def _index_load(path) -> tuple:
    """Return (vectors (N,D) float32 | None, meta list). Any problem -> empty."""
    try:
        if not path.exists():
            return None, []
        with np.load(path, allow_pickle=False) as z:
            vectors = z["vectors"]
            meta = json.loads(str(z["meta"]))
        if len(meta) != len(vectors):
            return None, []          # torn write -> rebuild from scratch
        return vectors, meta
    except Exception:
        return None, []


def _index_save(path, vectors, meta) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, vectors=vectors.astype(np.float32), meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def index_add(path, entries: list[dict], replace_kind: str = None,
              max_chars: int = RECALL_MAX_CHARS) -> bool:
    """Embed `entries` ([{text, kind, ...}]) and append them to the index at `path`.

    replace_kind: drop every existing entry of that kind first. Facts are
    editable and deletable, so re-indexing them wholesale on save is both
    simpler and more correct than trying to diff them.

    Any other keys on an entry (JSON values: an event id, a seq, who was there)
    are kept in its meta and come back on a hit, for `index_search(where=…)`.
    `max_chars`: the text kept per entry (a campaign paragraph needs more than a
    chat turn's 240).

    Returns True if the index was written. Never raises.
    """
    try:
        if not embeddings.available():
            return False
        entries = [e for e in entries if (e.get("text") or "").strip()]
        vectors, meta = _index_load(path)

        if replace_kind and meta:
            keep = [i for i, m in enumerate(meta) if m.get("kind") != replace_kind]
            meta = [meta[i] for i in keep]
            vectors = vectors[keep] if vectors is not None and keep else None
        if not entries and replace_kind is None:
            return False

        new_meta, new_text = [], []
        for e in entries:
            text = " ".join((e["text"] or "").split())[:max_chars]
            extra = {k: v for k, v in e.items() if k not in ("text", "kind", "created_at")}
            new_meta.append({**extra, "text": text, "kind": e.get("kind", "turn"),
                             "created_at": datetime.now().isoformat()})
            new_text.append(text)

        if new_text:
            fresh = embeddings.encode(new_text)
            vectors = fresh if vectors is None or len(vectors) == 0 else np.vstack([vectors, fresh])
            meta = meta + new_meta

        if vectors is None or len(vectors) == 0:
            path.unlink(missing_ok=True)
            return True

        # Evict oldest TURNS first; curated facts are small and user-owned, so
        # they should never be pushed out by conversation volume.
        if len(meta) > RECALL_MAX_VECTORS:
            over = len(meta) - RECALL_MAX_VECTORS
            drop = [i for i, m in enumerate(meta) if m.get("kind") == "turn"][:over]
            if drop:
                keep = [i for i in range(len(meta)) if i not in set(drop)]
                meta = [meta[i] for i in keep]
                vectors = vectors[keep]

        _index_save(path, vectors, meta)
        return True
    except Exception as e:
        print(f"[recall] index_add skipped: {e}", flush=True)
        return False


def index_search(path, query: str, top_k: int = RECALL_TOP_K, where=None,
                 min_margin: float = None) -> list[dict]:
    """Top-k entries related to `query`, or [] if recall isn't applicable.

    Applicability is deliberately conservative — see RECALL_MIN_MARGIN. A block
    of loosely-related memories injected into every turn would degrade her
    replies, so the default when unsure is to inject nothing.

    `where(meta) -> bool`: only entries it accepts are candidates, and the gate's
    median is taken over them (who may know what: a campaign member recalls only
    what they witnessed). A hit carries its whole meta.
    """
    try:
        if not embeddings.available():
            return []
        if len((query or "").split()) < RECALL_MIN_QUERY_WORDS:
            return []
        vectors, meta = _index_load(path)
        if vectors is None:
            return []
        if where is not None:
            keep = [i for i, m in enumerate(meta) if where(m)]
            vectors, meta = vectors[keep], [meta[i] for i in keep]
        if len(meta) < RECALL_MIN_INDEX:
            return []

        margin = RECALL_MIN_MARGIN if min_margin is None else min_margin
        qv = embeddings.encode([query], is_query=True)[0]
        sims = vectors @ qv
        best = float(sims.max())
        if best < RECALL_MIN_SCORE or best - float(np.median(sims)) < margin:
            return []

        order = np.argsort(-sims)[:top_k]
        return [{**meta[i], "kind": meta[i].get("kind", "turn"), "score": float(sims[i])}
                for i in order if float(sims[i]) >= RECALL_MIN_SCORE]
    except Exception as e:
        print(f"[recall] index_search skipped: {e}", flush=True)
        return []


def index_meta(path) -> list[dict]:
    """Every entry's meta (no vectors): what's indexed already. [] on any problem."""
    return _index_load(path)[1]


def index_drop(path, where) -> int:
    """Remove the entries `where(meta)` accepts. Returns how many. Never raises."""
    try:
        vectors, meta = _index_load(path)
        if vectors is None:
            return 0
        keep = [i for i, m in enumerate(meta) if not where(m)]
        gone = len(meta) - len(keep)
        if gone:
            if keep:
                _index_save(path, vectors[keep], [meta[i] for i in keep])
            else:
                path.unlink(missing_ok=True)
        return gone
    except Exception as e:
        print(f"[recall] index_drop skipped: {e}", flush=True)
        return 0


def recall_block(hits: list[dict], budget_chars: int, already_shown: str = "") -> str:
    """Render retrieved memories as a system-prompt block, or "" if nothing fits.

    `already_shown` is the long-term block that will also be injected this turn;
    anything whose text is already in it is dropped rather than repeated — the
    curated facts are always present, so without this the same sentence would
    appear twice in one prompt.
    """
    if not hits or budget_chars <= 0:
        return ""
    header = "Things from earlier that may be relevant:"
    budget = budget_chars - len(header)
    lines = []
    for h in hits:
        text = h["text"].strip()
        if not text or (already_shown and text in already_shown):
            continue
        line = f"- {text}"
        if len(line) + 1 > budget:
            break
        lines.append(line)
        budget -= len(line) + 1
    return header + "\n" + "\n".join(lines) if lines else ""
