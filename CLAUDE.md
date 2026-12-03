# Muninn

Character memory library for LLM chat and story apps (`JotunheimPress/muninn`, MIT). A library,
not a service: no server, no container, no model of its own. `README.md` has the architecture, the
rules and a table of every module; read it first.

## Structure

- `muninn/` — the package, one module per concern (`context`, `fold`, `recall`, `facts`,
  `reinforce`, `embeddings`, `emotion`, `models`, `relationship`, `names`, `episodic`, `summary`,
  `rolling`, `checks`, `consolidate`, `text`, `choice`, `lanes`)
- `examples/` — `basic_chat.py` / `memory_chat.py`, the before and after of the wiki page
  "Adding Memory to a Basic Chat"; `tests/test_examples.py` runs them, so keep the page's code in step
- `tests/test_lanes_calibration.py` re-measures `lanes.related` on `tests/lanes_cases.py` with the real
  embedding model (skipped without it); run it after changing the model or `RELATED_*`
- `tests/` — pytest; `tests/data/golden.json` pins the behaviour of the code Muninn was extracted from
  (`test_golden.py`). A diff there is a behaviour change: decide it on purpose, update the golden
  file in the same commit, and say why. Never regenerate it just to pass.

## How to run

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'   # '.[test,embed]' for real embeddings
.venv/bin/python -m pytest -q
```

Apps install it from a checkout (`pip install -e ../muninn`) or pin a release tag
(`muninn @ git+https://github.com/JotunheimPress/muninn@v0.1.0a5`). A change here reaches an app
only when its pin moves.

## Versioning and releases

Alpha, PEP 440 (`0.1.0a1`), policy in README "Versioning". The version is set **only** in
`muninn/__init__.py` (`__version__`); `pyproject.toml` reads it. Every change adds a line to the
`## Unreleased` section of `CHANGELOG.md`; behaviour changes (golden diff, constants, stored
formats) go under **Changed behaviour**. To release:

1. Bump `__version__`, rename `## Unreleased` to `## <version> - <date>` and start a new empty
   `## Unreleased` above it; PR and merge as usual.
2. Tag the merge commit on `main`: `git tag -a v<version> -m "Muninn <version>"` and push the tag.

`tests/test_version.py` fails if the version isn't valid PEP 440, doesn't match the installed
metadata, or has no CHANGELOG entry.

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
