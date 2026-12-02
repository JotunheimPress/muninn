"""The recall index's caps and its two stores (.npz and .db): the same behaviour from both,
a .npz imported into a .db once, keyword search, and writers that can't lose each other's
entries."""
import multiprocessing
import threading

import numpy as np
import pytest

from muninn import embeddings, recall

TOPICS = ["raven", "ferry", "lantern", "tide", "debt", "vault", "sister", "harbour"]


def _vec(text):
    v = np.array([1.0 if t in text.lower() else 0.0 for t in TOPICS] + [0.3], dtype=np.float32)
    return v / np.linalg.norm(v)


def _fake_encode(texts, is_query=False):
    return np.stack([_vec(t) for t in texts])


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    monkeypatch.setattr(embeddings, "available", lambda: True)
    monkeypatch.setattr(embeddings, "encode", _fake_encode)


@pytest.fixture(params=[".vec.npz", ".vec.db"])
def path(request, tmp_path):
    return tmp_path / f"scope{request.param}"


def _turns(n, start=0, kind="turn"):
    return [{"text": f"The {TOPICS[i % 8]} came up, turn {i}", "kind": kind, "seq": i}
            for i in range(start, start + n)]


# ---- the cap ------------------------------------------------------------------

def test_default_cap_evicts_oldest_turns_only(path, monkeypatch):
    monkeypatch.setattr(recall, "RECALL_MAX_VECTORS", 5)
    recall.index_add(path, [{"text": "a curated raven fact", "kind": "fact"}])
    recall.index_add(path, _turns(6))
    meta = recall.index_meta(path)
    assert len(meta) == 5 and meta[0]["kind"] == "fact"
    assert [m["seq"] for m in meta[1:]] == [2, 3, 4, 5]


def test_no_cap_keeps_everything(path, monkeypatch):
    monkeypatch.setattr(recall, "RECALL_MAX_VECTORS", 5)
    recall.index_add(path, _turns(4), max_vectors=None)
    recall.index_add(path, _turns(4, start=4), max_vectors=None)
    assert recall.index_count(path) == 8


def test_evict_kinds_in_order(path):
    recall.index_add(path, _turns(2, kind="episode") + _turns(3, start=2, kind="world"),
                     max_vectors=3, evict_kinds=("world", "episode"))
    assert [m["kind"] for m in recall.index_meta(path)] == ["episode", "episode", "world"]
    assert recall.index_trim(path, 1, ("world", "episode")) == 2
    assert [m["seq"] for m in recall.index_meta(path)] == [1]


# ---- both stores behave the same -------------------------------------------------

def test_add_search_meta_drop(path):
    assert recall.index_add(path, _turns(8))
    assert recall.index_count(path) == 8
    hit = recall.index_search(path, "what about the raven then", 1)[0]
    assert hit["seq"] == 0 and hit["text"].startswith("The raven")
    assert recall.index_drop(path, lambda m: m["seq"] < 3) == 3
    assert [m["seq"] for m in recall.index_meta(path)] == [3, 4, 5, 6, 7]
    assert recall.index_drop(path, lambda m: True) == 5
    assert path.exists() == (path.suffix == ".db")     # an emptied .db stays: another process may use it
    assert recall.index_count(path) == 0 and recall.index_meta(path) == []


def test_replace_kind(path):
    recall.index_add(path, _turns(3) + [{"text": "old ferry fact", "kind": "fact"}])
    recall.index_add(path, [{"text": "new vault fact", "kind": "fact"}], "fact")
    assert [m["text"] for m in recall.index_meta(path) if m["kind"] == "fact"] == ["new vault fact"]
    recall.index_add(path, [], "fact")
    assert all(m["kind"] == "turn" for m in recall.index_meta(path))


def test_missing_index_reads_empty_and_creates_nothing(path):
    assert recall.index_search(path, "what about the raven then") == []
    assert recall.index_meta(path) == [] and recall.index_count(path) == 0
    assert recall.index_drop(path, lambda m: True) == 0
    assert not path.exists()


def test_private_load_and_save_round_trip(path):
    recall.index_add(path, _turns(4))
    vectors, meta = recall._index_load(path)
    recall._index_save(path, vectors[2:], meta[2:])
    assert [m["seq"] for m in recall.index_meta(path)] == [2, 3]


# ---- .npz into .db ------------------------------------------------------------------

def test_npz_is_imported_once_and_removed(tmp_path):
    old = tmp_path / "pair.vec.npz"
    recall.index_add(old, _turns(8) + [{"text": "a raven fact", "kind": "fact", "id": "f1"}])
    before = recall.index_meta(old)
    new = tmp_path / "pair.vec.db"
    assert recall.index_meta(new) == before                 # a read imports it
    assert not old.exists() and new.exists()
    assert recall.index_search(new, "what about the raven then", 1)[0]["seq"] == 0
    recall.index_add(new, _turns(1, start=8))
    assert [m.get("seq") for m in recall.index_meta(new)] == list(range(8)) + [None, 8]


def test_a_torn_npz_is_set_aside_not_deleted(tmp_path):
    old = tmp_path / "pair.vec.npz"
    old.write_bytes(b"not an npz")
    new = tmp_path / "pair.vec.db"
    assert recall.index_count(new) == 0 and not old.exists()
    assert (tmp_path / "pair.vec.npz.unreadable").read_bytes() == b"not an npz"
    assert recall.index_add(new, _turns(2))                  # and the .db works from then on
    assert recall.index_count(new) == 2


def test_an_npz_written_after_the_import_is_added_too(tmp_path):
    new = tmp_path / "pair.vec.db"
    recall.index_add(new, _turns(3))
    old = tmp_path / "pair.vec.npz"                          # an app on an older Muninn
    recall.index_add(old, _turns(2, start=3))
    assert [m["seq"] for m in recall.index_meta(new)] == [0, 1, 2, 3, 4]
    assert not old.exists()


def test_an_npz_of_another_vector_length_is_set_aside(tmp_path):
    new = tmp_path / "pair.vec.db"
    recall.index_add(new, _turns(3))
    old = tmp_path / "pair.vec.npz"
    recall._npz_save(old, np.ones((2, 4), dtype=np.float32), [{"text": "a", "kind": "turn"}] * 2)
    assert recall.index_count(new) == 3
    assert (tmp_path / "pair.vec.npz.unimported").exists() and not old.exists()


def test_import_happens_once_when_processes_race(tmp_path):
    old = tmp_path / "pair.vec.npz"
    recall.index_add(old, _turns(6))
    new = tmp_path / "pair.vec.db"
    ctx = multiprocessing.get_context("fork")
    procs = [ctx.Process(target=recall.index_count, args=(new,)) for _ in range(6)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    assert [m["seq"] for m in recall.index_meta(new)] == list(range(6))


# ---- reads change nothing ----------------------------------------------------------

def test_reads_open_read_only(tmp_path):
    p = tmp_path / "s.vec.db"
    recall.index_add(p, _turns(4))
    p.chmod(0o444)
    try:
        assert recall.index_count(p) == 4 and len(recall.index_meta(p)) == 4
        assert recall.index_search(p, "what about the raven then", 1)[0]["seq"] == 0
    finally:
        p.chmod(0o644)


# ---- an embedder swapped without a rebuild -------------------------------------------

def test_vectors_of_another_length_are_refused(monkeypatch, tmp_path):
    p = tmp_path / "s.vec.db"
    recall.index_add(p, _turns(5))
    monkeypatch.setattr(embeddings, "encode", lambda texts, is_query=False: np.ones((len(texts), 4), np.float32))
    assert not recall.index_add(p, _turns(1, start=5))
    assert recall.index_count(p) == 5 and len(recall.index_meta(p)) == 5


def test_a_mixed_file_is_searched_at_its_majority_length(tmp_path):
    import sqlite3
    p = tmp_path / "s.vec.db"
    recall.index_add(p, _turns(5))
    con = sqlite3.connect(p)                                 # as written before writes checked
    con.execute("INSERT INTO entries(kind, text, meta, vector) VALUES ('turn', 'x', '{}', ?)",
                (np.ones(4, np.float32).tobytes(),))
    con.commit()
    con.close()
    assert recall.index_count(p) == 5
    assert recall.index_search(p, "what about the raven then", 1)[0]["seq"] == 0


# ---- keyword search -----------------------------------------------------------------

def test_keyword_search_finds_names(tmp_path):
    p = tmp_path / "s.vec.db"
    recall.index_add(p, [{"text": "Captain Imra sailed past the Vael Ridge", "kind": "turn", "seq": 1},
                         {"text": "We ate soup by the fire", "kind": "turn", "seq": 2},
                         {"text": "Imra owes the harbour master", "kind": "turn", "seq": 3}])
    hits = recall.index_keyword_search(p, "where is Imra now?")
    assert {h["seq"] for h in hits} == {1, 3}
    assert recall.index_keyword_search(p, "the Vael Ridge", 1)[0]["seq"] == 1
    assert [h["seq"] for h in recall.index_keyword_search(p, "Imra", where=lambda m: m["seq"] > 1)] == [3]
    recall.index_drop(p, lambda m: m["seq"] == 1)
    assert [h["seq"] for h in recall.index_keyword_search(p, "Vael Imra")] == [3]
    assert recall.index_keyword_search(p, "?!") == []


def test_keyword_index_is_filled_when_created_late(tmp_path):
    import sqlite3
    p = tmp_path / "s.vec.db"
    recall.index_add(p, [{"text": "Captain Imra sailed past the Vael Ridge", "kind": "turn", "seq": 1}])
    con = sqlite3.connect(p)                                 # as if first written without FTS5
    con.executescript("DROP TRIGGER entries_ai; DROP TRIGGER entries_ad; DROP TABLE entries_fts;")
    con.close()
    recall.index_add(p, [{"text": "Imra owes the harbour master", "kind": "turn", "seq": 2}])
    assert {h["seq"] for h in recall.index_keyword_search(p, "Imra")} == {1, 2}


def test_keyword_search_needs_a_db(tmp_path):
    p = tmp_path / "s.vec.npz"
    recall.index_add(p, [{"text": "Captain Imra sailed", "kind": "turn"}])
    assert recall.index_keyword_search(p, "Imra") == []


# ---- writers can't lose each other's entries ---------------------------------------

def test_threads_writing_one_index(path):
    def add(i):
        recall.index_add(path, _turns(5, start=i * 5), max_vectors=None)
    threads = [threading.Thread(target=add, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(m["seq"] for m in recall.index_meta(path)) == list(range(40))


def _proc_add(path, i):
    embeddings.available = lambda: True
    embeddings.encode = _fake_encode
    for j in range(5):
        recall.index_add(path, _turns(1, start=i * 5 + j), max_vectors=None)


def test_processes_writing_one_db(tmp_path):
    p = tmp_path / "shared.vec.db"
    ctx = multiprocessing.get_context("fork")
    procs = [ctx.Process(target=_proc_add, args=(p, i)) for i in range(4)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    assert sorted(m["seq"] for m in recall.index_meta(p)) == list(range(20))
