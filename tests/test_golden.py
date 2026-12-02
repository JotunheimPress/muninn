"""Muninn must reproduce, exactly, what the original code produced before the move.

See golden_cases.py. data/golden.json was captured from the app Muninn was
extracted from (pre-move) with the same cases; never regenerate it to make
this pass — a diff here is a behaviour change to decide on deliberately.
"""
import contextlib
import json
import pathlib
from types import SimpleNamespace

import golden_cases
from muninn import context, embeddings, emotion, facts, fold, recall, relationship
from muninn.models import Relationship, RelationshipPreset

DATA = pathlib.Path(__file__).parent / "data" / "golden.json"
_DEFAULT_MAX = recall.RECALL_MAX_VECTORS


@contextlib.contextmanager
def _fake_embedder(fake):
    saved = (embeddings.available, embeddings.encode)
    embeddings.available, embeddings.encode = fake.available, fake.encode
    try:
        yield
    finally:
        embeddings.available, embeddings.encode = saved


def _set_max(n):
    recall.RECALL_MAX_VECTORS = _DEFAULT_MAX if n is None else n


API = SimpleNamespace(
    valence_of=emotion.valence_of, EMOTION_VALENCE=emotion.EMOTION_VALENCE,
    relationship=relationship, Relationship=Relationship, RelationshipPreset=RelationshipPreset,
    context=context,
    fold_chunks=lambda m, s, u, r, b: [list(c) for c in fold.fold_chunks(m, s, u, r, b)],
    fold_budget=fold.fold_budget, FOLD_RESERVE_TOKENS=fold.FOLD_RESERVE_TOKENS,
    fake_embedder=_fake_embedder, dedupe=facts.dedupe_facts,
    index_add=recall.index_add, index_load=recall._index_load, index_search=recall.index_search,
    recall_block=recall.recall_block, set_max_vectors=_set_max,
    recall_consts=lambda: [recall.RECALL_TOP_K, _DEFAULT_MAX, recall.RECALL_MAX_CHARS,
                           recall.RECALL_RESERVE_CHARS, recall.RECALL_MIN_MARGIN, recall.RECALL_MIN_SCORE,
                           recall.RECALL_MIN_INDEX, recall.RECALL_MIN_QUERY_WORDS, recall.RECALL_MIN_TEXT],
)


def _normalise(obj):
    return json.loads(json.dumps(obj, sort_keys=True, default=list))


def test_matches_pre_move_output():
    want = json.loads(DATA.read_text())
    got = _normalise(golden_cases.run(API))
    assert set(got) == set(want)
    for key in want:                      # per section, so a failure names what changed
        assert got[key] == want[key], f"behaviour changed in: {key}"


def test_dedupe_default_threshold_is_unchanged():
    assert facts.DEDUPE_SIM == 0.86


def test_reply_reserve_counts_each_continue_round():
    assert context.reply_reserve(1400, continue_rounds=3) == 1400 + 3 * context.CONTINUE_TOKENS + context.SAFETY_TOKENS
    assert context.reply_reserve(220) == context.reply_reserve(220, continue_rounds=1)
