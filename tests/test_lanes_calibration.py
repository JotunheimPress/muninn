"""Re-measures `lanes.related` on tests/lanes_cases.py with the real embedding model.

Skipped unless the model is installed (EMBED_MODEL / EMBED_TOKENIZER): the numbers behind
RELATED_MIN_SHARE come from this set, so a model swap or a threshold change shows up here.
"""
import pytest

from muninn import embeddings, lanes, recall
from lanes_cases import LANES, RELATED

pytestmark = pytest.mark.skipif(not embeddings.available(), reason="embedding model not installed")


def test_related_finds_exactly_the_related_pairs(tmp_path):
    path = tmp_path / "cal.vec.npz"
    entries = [{"text": t, "kind": "turn", "lane": lane} for lane, ts in LANES.items() for t in ts]
    assert recall.index_add(path, entries, max_vectors=None)
    found = {frozenset({lane, r.lane}) for lane in LANES for r in lanes.related(path, lane)}
    assert found == RELATED
