"""`embeddings.encode` on the installed `tokenizers`, with a tiny vocabulary and a stub session.

`tokenizers` 1.0 replaced `enable_truncation` / `Tokenizer.encode` with a spec that is compiled.
Callers swallow an embedder that raises, so only a test here shows when its API moves again.
"""
import json
import sys
import types

import numpy as np
import pytest

from muninn import embeddings

pytest.importorskip("tokenizers")

VOCAB = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "raven": 4, "castle": 5}
SPEC = {
    "version": "1.0", "truncation": None, "padding": None, "normalizer": None, "decoder": None,
    "added_tokens": [
        {"id": VOCAB[t], "content": t, "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True} for t in ("[PAD]", "[UNK]", "[CLS]", "[SEP]")],
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": {
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                   {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
        "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {t: {"id": t, "ids": [VOCAB[t]], "tokens": [t]} for t in ("[CLS]", "[SEP]")}},
    "model": {"type": "WordLevel", "vocab": VOCAB, "unk_token": "[UNK]"},
}


@pytest.fixture
def fed(tmp_path, monkeypatch):
    """The inputs each `encode` hands the model."""
    feeds = []

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [types.SimpleNamespace(name=n) for n in ("input_ids", "attention_mask")]

        def run(self, _, feed):
            feeds.append(feed)
            return [np.ones((*feed["input_ids"].shape, embeddings.DIM), dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(
        SessionOptions=types.SimpleNamespace, InferenceSession=Session))
    model, tokenizer = tmp_path / "model.onnx", tmp_path / "tokenizer.json"
    model.write_bytes(b"")
    tokenizer.write_text(json.dumps(SPEC))
    monkeypatch.setattr(embeddings, "MODEL_PATH", str(model))
    monkeypatch.setattr(embeddings, "TOKENIZER_PATH", str(tokenizer))
    for name, value in (("_session", None), ("_tokenizer", None), ("_inputs", set())):
        monkeypatch.setattr(embeddings, name, value)
    return feeds


def test_encode_pads_a_batch_to_its_longest_text(fed):
    out = embeddings.encode(["raven", "raven castle"])
    assert out.shape == (2, embeddings.DIM)
    assert fed[0]["input_ids"].tolist() == [[2, 4, 3, 0], [2, 4, 5, 3]]
    assert fed[0]["attention_mask"].tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]


def test_encode_cuts_a_long_text_to_the_model_limit(fed):
    embeddings.encode(["raven " * (embeddings.MAX_TOKENS + 50)])
    ids = fed[0]["input_ids"][0].tolist()
    assert len(ids) == embeddings.MAX_TOKENS
    assert (ids[0], ids[-1]) == (VOCAB["[CLS]"], VOCAB["[SEP]"])
