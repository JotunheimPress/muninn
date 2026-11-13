"""Recall entries keep their own fields, search can be limited to some of them, and entries
can be dropped (Whimsy campaigns: a member recalls only turns they witnessed; #96 B5)."""
import numpy as np
import pytest

from muninn import embeddings, recall

TOPICS = ["raven", "ferry", "lantern", "tide", "debt", "vault", "sister", "harbour"]


def _vec(text):
    v = np.array([1.0 if t in text.lower() else 0.0 for t in TOPICS] + [0.3], dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    monkeypatch.setattr(embeddings, "available", lambda: True)
    monkeypatch.setattr(embeddings, "encode", lambda texts, is_query=False: np.stack([_vec(t) for t in texts]))


def _index(tmp_path):
    path = tmp_path / "c.vec.npz"
    entries = [{"text": f"The {t} came up again tonight", "kind": "turn", "seq": i, "who": ["mara"] if i % 2 else ["tom"]}
               for i, t in enumerate(TOPICS)]
    assert recall.index_add(path, entries)
    return path


def test_extra_fields_are_kept_and_returned(tmp_path):
    path = _index(tmp_path)
    meta = recall.index_meta(path)
    assert [m["seq"] for m in meta] == list(range(8)) and meta[0]["who"] == ["tom"]
    hit = recall.index_search(path, "what about the raven then", 1)[0]
    assert hit["seq"] == 0 and hit["who"] == ["tom"] and hit["text"].startswith("The raven")


def test_where_limits_the_candidates(tmp_path):
    path = _index(tmp_path)
    assert recall.index_search(path, "what about the raven then", 1)[0]["seq"] == 0
    mara = lambda m: "mara" in m["who"]   # noqa: E731
    hits = recall.index_search(path, "what about the raven then", 3, where=mara)
    assert all("mara" in h["who"] for h in hits)               # the raven turn was Tom's


def test_too_few_candidates_recall_nothing(tmp_path):
    path = _index(tmp_path)
    assert recall.index_search(path, "what about the raven then", where=lambda m: m["seq"] < 2) == []


def test_max_chars_and_drop(tmp_path):
    path = tmp_path / "c.vec.npz"
    long = "raven " * 100
    recall.index_add(path, [{"text": long, "seq": 1}, {"text": "ferry tide", "seq": 2}], max_chars=500)
    assert len(recall.index_meta(path)[0]["text"]) == 500
    assert recall.index_drop(path, lambda m: m["seq"] == 1) == 1
    assert [m["seq"] for m in recall.index_meta(path)] == [2]
    assert recall.index_drop(path, lambda m: True) == 1 and not path.exists()
    assert recall.index_drop(path, lambda m: True) == 0
