# Muninn

Shared character memory library (`JotunheimPress/muninn`) used by Whimsy (`../companion`),
Cantinero (`../companion-assistant`) and Rhapsode (`../ai_story_maker`). A library, not a
service: no server, no container, no model of its own. `README.md` has the architecture, the
rules and a table of every module; read it first.

## Structure

- `muninn/` — the package, one module per concern (`context`, `fold`, `recall`, `facts`,
  `reinforce`, `embeddings`, `emotion`, `models`, `relationship`, `names`, `episodic`, `summary`,
  `rolling`, `checks`, `consolidate`, `text`)
- `tests/` — pytest; `tests/data/golden.json` pins the behaviour Pantheon had before the move
  (`test_golden.py`). A diff there is a behaviour change: decide it on purpose, update the golden
  file in the same commit, and say why. Never regenerate it just to pass.

## How to run

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'   # '.[test,embed]' for real embeddings
.venv/bin/python -m pytest -q
```

Apps install it with `pip install -e ../muninn` in development, or pin `MUNINN_REF` in their
Containerfiles. A change here reaches an app only when that pin moves.

## Recall index stores

The index path's suffix picks the store (`muninn/recall.py`):

| Suffix | Store | Notes |
|---|---|---|
| `.npz` | one numpy file, rewritten whole | safe across threads of one process only |
| `.db` | SQLite, a row per entry, FTS5 keyword index | safe across processes; never deleted, even when empty; reads open read-only |

Opening a `.db` imports an `.npz` sibling once. One that can't be read, or has another vector
length, is kept as `x.vec.npz.unreadable` / `.unimported`, never deleted. Vectors of another
length than the index's are refused: swapping the embedding model needs a rebuild.

## Config

| Name | Where | Default | What |
|---|---|---|---|
| `EMBED_MODEL` | env | `/app/models/embed/model.onnx` | BGE-small ONNX model; missing → no recall, string dedupe |
| `EMBED_TOKENIZER` | env | `/app/models/embed/tokenizer.json` | its tokenizer |
| `EMBED_THREADS` | env | `2` | onnxruntime intra-op threads |
| `max_vectors` | `index_add` arg | `RECALL_MAX_VECTORS` (2000) | entries kept per index; `None` = no cap |
| `evict_kinds` | `index_add` arg | `("turn",)` | kinds evicted past the cap, first kind first; others never |
