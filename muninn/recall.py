"""Semantic recall: an embedding index per scope, and a conservative relevance gate.

An index is one file per scope, and its suffix
picks the store:

- `.npz` (e.g. `x.vec.npz`): vectors + JSON meta in one numpy file, rewritten whole on
  every change. The original format; every app's existing indexes are in it.
- `.db` (e.g. `x.vec.db`): SQLite, one row per entry. A change touches only its rows, in
  one transaction, so two processes writing the same index can't lose each other's
  entries, and a crash can't tear it. Entries are also in an FTS5 keyword index
  (`index_keyword_search`). Opening a `.db` whose `.npz` sibling exists imports it once
  and removes it, so an app switches by changing the suffix it passes; an `.npz` that
  can't be read is set aside as `x.vec.npz.unreadable`, never deleted. A `.db` file is
  never removed, even when it is empty: another process may be writing to it.

Neither suffix is `.json`, so nothing globbing for JSON models ever mistakes an index for a
record. The search is the same brute-force numpy scan for both: at a few thousand vectors
per scope it takes well under a millisecond, so neither needs a vector database.
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import tempfile
import threading
from datetime import datetime
from pathlib import Path

import numpy as np

from muninn import embeddings


# ---------------------------------------------------------------------------
# Semantic recall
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
# Everything here is best-effort: no embedding model installed, an onnxruntime
# failure, a corrupt index — all degrade to "no recall block" and leave the chat
# turn untouched. Never raise into the hot path.

RECALL_TOP_K = 4
RECALL_MAX_VECTORS = 2000      # per pairing by default; ~3 MB at 384 dims, oldest turns evicted
                               # first. index_add(max_vectors=None) for a scope whose every
                               # entry must stay findable (a campaign's turns).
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
# chat-companion-shaped corpus, "hello" scored 0.541 while the genuinely relevant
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


_CAP = object()                # index_add's max_vectors default: RECALL_MAX_VECTORS, read per call


# ---------------------------------------------------------------------------
# Storage. Every write to one index runs under that index's lock, so two threads of one
# process (a fold and a Memory-modal save, two chats of one pairing) can't each load the
# old index and save over the other's entries. Across processes only a .db is safe:
# SQLite locks the file for each write transaction.
# ---------------------------------------------------------------------------

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock(path) -> threading.Lock:
    key = os.path.abspath(path)
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def _is_db(path) -> bool:
    return Path(path).suffix == ".db"


def _evict(meta: list, limit, kinds) -> list:
    """Indices to drop so `meta` fits `limit`: the oldest of kinds[0] first, then of
    kinds[1], and so on. Kinds not named are never evicted, so the index may stay over."""
    if limit is None or len(meta) <= limit:
        return []
    order = [i for k in kinds for i, m in enumerate(meta) if m.get("kind") == k]
    return order[:len(meta) - limit]


# ---- .npz ------------------------------------------------------------------

def _npz_load(path) -> tuple:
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


def _npz_save(path, vectors, meta) -> None:
    # A temp file of its own per save: with one shared name, two processes saving at
    # once could rename a file the other was still writing.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, vectors=vectors.astype(np.float32), meta=np.array(json.dumps(meta)))
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


# ---- .db -------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,   -- insertion order: "oldest" for eviction
    kind   TEXT NOT NULL,
    text   TEXT NOT NULL,
    meta   TEXT NOT NULL,                       -- the entry's whole meta, as JSON
    vector BLOB NOT NULL                        -- float32
);
"""
_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(text, content='entries', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
    INSERT INTO entries_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


@contextlib.contextmanager
def _db(path, write: bool):
    """A connection to the index at `path`.

    write=True: the caller holds `_lock(path)`. The file is created if needed, its schema
    brought up to date, and an `.npz` sibling imported (`_migrate`).

    write=False: a read-only connection, or None when there is no index. Nothing is ever
    created or written, except that an `.npz` sibling still waiting to be imported is
    imported first, under the lock, as a write would.
    """
    path = Path(path)
    legacy = path.with_suffix(".npz")
    if write:
        con = sqlite3.connect(path, timeout=30, isolation_level=None)
        try:
            _prepare(con)
            if legacy.exists():
                _migrate(con, legacy)
            yield con
        finally:
            con.close()
        return
    if legacy.exists():
        with _lock(path), _db(path, write=True):
            pass
    if not path.exists():
        yield None
        return
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30,
                          isolation_level=None)
    try:
        yield con
    finally:
        con.close()


def _prepare(con) -> None:
    """Create the tables if they are missing. A keyword index created on a table that
    already has rows (the file was first written by an SQLite without FTS5) is filled
    from them, or it would never find those entries."""
    con.executescript(_SCHEMA)
    had_fts = _has_fts(con)
    try:
        con.executescript(_FTS)
    except sqlite3.Error:
        return                       # SQLite without FTS5: no keyword search, recall unaffected
    if not had_fts and not _db_empty(con):
        con.execute("INSERT INTO entries_fts(entries_fts) VALUES ('rebuild')")


def _has_fts(con) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE name='entries_fts'").fetchone() is not None


def _migrate(con, legacy: Path) -> None:
    """Import an `.npz` index into this database, then remove it.

    The `.npz` is renamed away inside the write transaction, so a second process waiting
    on the same lock finds it gone rather than importing it twice; if the commit fails it
    is renamed back. Its entries are added after any already in the database (an app
    still on an older Muninn may have written a new `.npz` since the first import). One
    that can't be read, or whose vectors are another length than the database's, is
    renamed to `<name>.unreadable` or `<name>.unimported` and left for a person to look
    at: it is never deleted unread.
    """
    claimed = legacy.with_name(legacy.name + ".importing")
    con.execute("BEGIN IMMEDIATE")
    try:
        if not legacy.exists():                          # another process got here first
            con.execute("ROLLBACK")
            return
        vectors, meta = _npz_load(legacy)
        aside = None
        if vectors is None or vectors.ndim != 2:
            aside = ".unreadable"
        elif _dim(con) not in (None, vectors.shape[1] * 4):
            aside = ".unimported"
        if aside:
            con.execute("ROLLBACK")
            os.replace(legacy, legacy.with_name(legacy.name + aside))
            print(f"[recall] {legacy} not imported, kept as {legacy.name + aside}", flush=True)
            return
        _insert(con, vectors, meta)
        os.replace(legacy, claimed)
        try:
            con.execute("COMMIT")
        except Exception:
            os.replace(claimed, legacy)
            raise
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    claimed.unlink(missing_ok=True)


def _insert(con, vectors, meta) -> None:
    con.executemany(
        "INSERT INTO entries(kind, text, meta, vector) VALUES (?, ?, ?, ?)",
        [(m.get("kind", "turn"), m.get("text", ""), json.dumps(m),
          np.asarray(v, dtype=np.float32).tobytes()) for v, m in zip(vectors, meta)])


def _dim(con):
    """The vector length (in bytes) the index is searched at: the one most rows have, the
    newest on a tie. None for an empty index. Writes refuse vectors of any other length,
    so a mix only exists in a file written before they did."""
    row = con.execute("SELECT length(vector) AS l FROM entries GROUP BY l "
                      "ORDER BY COUNT(*) DESC, MAX(id) DESC LIMIT 1").fetchone()
    return None if row is None else row[0]


def _rows(con) -> tuple:
    """(ids, vectors (N,D) | None, meta) of every entry of the index's length (`_dim`),
    oldest first."""
    size = _dim(con)
    if size is None:
        return [], None, []
    rows = con.execute("SELECT id, meta, vector FROM entries WHERE length(vector) = ? ORDER BY id",
                       (size,)).fetchall()
    vectors = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(len(rows), -1)
    return [r[0] for r in rows], vectors, [json.loads(r[1]) for r in rows]


def _check_dim(con, fresh) -> None:
    """Refuse to add vectors of another length than the index's: an embedder swapped
    without a rebuild. Mixed in, either the old entries or the new ones would drop out of
    search. The .npz store fails the same way (np.vstack)."""
    size = _dim(con)
    if fresh is not None and size is not None and fresh.shape[1] * 4 != size:
        raise ValueError(f"vectors of {fresh.shape[1]} dims, index has {size // 4}: rebuild it")


def _db_delete(con, ids) -> None:
    con.executemany("DELETE FROM entries WHERE id = ?", [(i,) for i in ids])


def _db_empty(con) -> bool:
    return con.execute("SELECT 1 FROM entries LIMIT 1").fetchone() is None


def _db_exists(path) -> bool:
    """Whether there is an index to change: the .db, or an .npz still to import into it."""
    return path.exists() or path.with_suffix(".npz").exists()


# ---- either ------------------------------------------------------------------

def _index_load(path) -> tuple:
    """Return (vectors (N,D) float32 | None, meta list). Any problem -> empty."""
    path = Path(path)
    if not _is_db(path):
        return _npz_load(path)
    try:
        with _db(path, write=False) as con:
            if con is None:
                return None, []
            _, vectors, meta = _rows(con)
            return vectors, meta
    except Exception:
        return None, []


def _index_save(path, vectors, meta) -> None:
    """Replace the whole index with `vectors` and `meta`."""
    path = Path(path)
    if not _is_db(path):
        _npz_save(path, vectors, meta)
        return
    with _lock(path), _db(path, write=True) as con:
        con.execute("BEGIN IMMEDIATE")
        try:
            con.execute("DELETE FROM entries")
            _insert(con, vectors, meta)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise


def index_add(path, entries: list[dict], replace_kind: str = None,
              max_chars: int = RECALL_MAX_CHARS, max_vectors=_CAP,
              evict_kinds: tuple = ("turn",)) -> bool:
    """Embed `entries` ([{text, kind, ...}]) and append them to the index at `path`.

    replace_kind: drop every existing entry of that kind first. Facts are
    editable and deletable, so re-indexing them wholesale on save is both
    simpler and more correct than trying to diff them.

    Any other keys on an entry (JSON values: an event id, a seq, who was there)
    are kept in its meta and come back on a hit, for `index_search(where=…)`.
    `max_chars`: the text kept per entry (a campaign paragraph needs more than a
    chat turn's 240).

    `max_vectors`: the most entries the index keeps (default RECALL_MAX_VECTORS; None
    keeps everything). Past it the oldest entries of `evict_kinds` go, the first kind
    before the next, and kinds not named never do: curated facts are small and
    user-owned, so they are never pushed out by conversation volume.

    Returns True if the index was written. Never raises.
    """
    path = Path(path)
    limit = RECALL_MAX_VECTORS if max_vectors is _CAP else max_vectors
    try:
        if not embeddings.available():
            return False
        entries = [e for e in entries if (e.get("text") or "").strip()]
        if not entries and replace_kind is None:
            return False

        new_meta, new_text = [], []
        for e in entries:
            text = " ".join((e["text"] or "").split())[:max_chars]
            extra = {k: v for k, v in e.items() if k not in ("text", "kind", "created_at")}
            new_meta.append({**extra, "text": text, "kind": e.get("kind", "turn"),
                             "created_at": datetime.now().isoformat()})
            new_text.append(text)
        # Embedded before the index is locked or opened: the model is the slow part.
        fresh = embeddings.encode(new_text) if new_text else None

        with _lock(path):
            if _is_db(path):
                return _db_add(path, fresh, new_meta, replace_kind, limit, evict_kinds)
            vectors, meta = _npz_load(path)
            if replace_kind and meta:
                keep = [i for i, m in enumerate(meta) if m.get("kind") != replace_kind]
                meta = [meta[i] for i in keep]
                vectors = vectors[keep] if vectors is not None and keep else None
            if fresh is not None:
                vectors = fresh if vectors is None or len(vectors) == 0 else np.vstack([vectors, fresh])
                meta = meta + new_meta
            if vectors is None or len(vectors) == 0:
                path.unlink(missing_ok=True)
                return True
            drop = set(_evict(meta, limit, evict_kinds))
            if drop:
                keep = [i for i in range(len(meta)) if i not in drop]
                meta = [meta[i] for i in keep]
                vectors = vectors[keep]
            _npz_save(path, vectors, meta)
            return True
    except Exception as e:
        print(f"[recall] index_add skipped: {e}", flush=True)
        return False


def _db_add(path, fresh, new_meta, replace_kind, limit, evict_kinds) -> bool:
    with _db(path, write=True) as con:
        con.execute("BEGIN IMMEDIATE")
        try:
            if replace_kind:
                con.execute("DELETE FROM entries WHERE kind = ?", (replace_kind,))
            _check_dim(con, fresh)
            if fresh is not None:
                _insert(con, fresh, new_meta)
            if limit is not None:
                rows = con.execute("SELECT id, kind FROM entries ORDER BY id").fetchall()
                drop = _evict([{"kind": k} for _, k in rows], limit, evict_kinds)
                _db_delete(con, [rows[i][0] for i in drop])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    return True


def passes_gate(sims, min_margin: float = None) -> bool:
    """The relevance gate over one query's scores against the candidate entries: the best
    must clear RECALL_MIN_SCORE and beat the median by the margin (see RECALL_MIN_MARGIN)."""
    if len(sims) < RECALL_MIN_INDEX:
        return False
    margin = RECALL_MIN_MARGIN if min_margin is None else min_margin
    best = float(sims.max())
    return best >= RECALL_MIN_SCORE and best - float(np.median(sims)) >= margin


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

        qv = embeddings.encode([query], is_query=True)[0]
        sims = vectors @ qv
        if not passes_gate(sims, min_margin):
            return []

        order = np.argsort(-sims)[:top_k]
        return [{**meta[i], "kind": meta[i].get("kind", "turn"), "score": float(sims[i])}
                for i in order if float(sims[i]) >= RECALL_MIN_SCORE]
    except Exception as e:
        print(f"[recall] index_search skipped: {e}", flush=True)
        return []


def index_keyword_search(path, query: str, top_k: int = RECALL_TOP_K, where=None) -> list[dict]:
    """Entries sharing words with `query`, best BM25 match first: what embeddings are weakest
    on, names and invented words ("Captain Imra", "the Vael Ridge"). Only a `.db` index has
    the keyword index; an `.npz` one, or SQLite without FTS5, returns [].

    There is no relevance gate here: any shared word is a match. It is the keyword half of
    hybrid recall, for an app to merge with `index_search`
    and gate; it is not wired into any prompt. A hit carries its whole meta and `rank`
    (BM25, lower is better). Never raises.
    """
    try:
        words = [w for w in "".join(c if c.isalnum() else " " for c in (query or "")).split()
                 if len(w) > 1]
        if not words or not _is_db(path):
            return []
        match = " OR ".join('"' + w.replace('"', '""') + '"' for w in words)
        with _db(path, write=False) as con:
            if con is None or not _has_fts(con):
                return []
            rows = con.execute(
                "SELECT e.meta, bm25(entries_fts) AS r FROM entries_fts JOIN entries e ON e.id = entries_fts.rowid "
                "WHERE entries_fts MATCH ? ORDER BY r", (match,)).fetchall()
        out = []
        for meta, rank in rows:
            m = json.loads(meta)
            if where is None or where(m):
                out.append({**m, "kind": m.get("kind", "turn"), "rank": float(rank)})
                if len(out) >= top_k:
                    break
        return out
    except Exception as e:
        print(f"[recall] index_keyword_search skipped: {e}", flush=True)
        return []


def index_meta(path) -> list[dict]:
    """Every entry's meta (no vectors): what's indexed already. [] on any problem."""
    path = Path(path)
    if not _is_db(path):
        return _npz_load(path)[1]
    try:
        with _db(path, write=False) as con:
            if con is None:
                return []
            return [json.loads(r[0]) for r in con.execute(
                "SELECT meta FROM entries WHERE length(vector) = ? ORDER BY id", (_dim(con),))]
    except Exception:
        return []


def index_count(path) -> int:
    """How many entries the index holds. 0 on any problem."""
    path = Path(path)
    if not _is_db(path):
        return len(_npz_load(path)[1])
    try:
        with _db(path, write=False) as con:
            if con is None:
                return 0
            return con.execute("SELECT COUNT(*) FROM entries WHERE length(vector) = ?",
                               (_dim(con),)).fetchone()[0]
    except Exception:
        return 0


def index_trim(path, max_vectors: int, evict_kinds: tuple) -> int:
    """Evict as `index_add` would, without adding: the oldest entries of `evict_kinds`, first
    kind first, until at most `max_vectors` remain. Returns how many went. Never raises."""
    path = Path(path)
    try:
        with _lock(path):
            if _is_db(path):
                if not _db_exists(path):
                    return 0
                with _db(path, write=True) as con:
                    con.execute("BEGIN IMMEDIATE")
                    try:
                        rows = con.execute("SELECT id, kind FROM entries ORDER BY id").fetchall()
                        drop = _evict([{"kind": k} for _, k in rows], max_vectors, evict_kinds)
                        _db_delete(con, [rows[i][0] for i in drop])
                        con.execute("COMMIT")
                    except Exception:
                        con.execute("ROLLBACK")
                        raise
                return len(drop)
            vectors, meta = _npz_load(path)
            drop = set(_evict(meta, max_vectors, evict_kinds))
            if drop:
                keep = [i for i in range(len(meta)) if i not in drop]
                _npz_save(path, vectors[keep], [meta[i] for i in keep])
            return len(drop)
    except Exception as e:
        print(f"[recall] index_trim skipped: {e}", flush=True)
        return 0


def index_drop(path, where) -> int:
    """Remove the entries `where(meta)` accepts. Returns how many. Never raises."""
    path = Path(path)
    try:
        with _lock(path):
            if _is_db(path):
                if not _db_exists(path):
                    return 0
                with _db(path, write=True) as con:
                    con.execute("BEGIN IMMEDIATE")
                    try:
                        gone = [i for i, m in con.execute("SELECT id, meta FROM entries ORDER BY id")
                                if where(json.loads(m))]
                        _db_delete(con, gone)
                        con.execute("COMMIT")
                    except Exception:
                        con.execute("ROLLBACK")
                        raise
                return len(gone)
            vectors, meta = _npz_load(path)
            if vectors is None:
                return 0
            keep = [i for i, m in enumerate(meta) if not where(m)]
            gone = len(meta) - len(keep)
            if gone:
                if keep:
                    _npz_save(path, vectors[keep], [meta[i] for i in keep])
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
