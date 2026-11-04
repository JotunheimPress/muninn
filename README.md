# Muninn

Shared character memory for **Pantheon** (`../companion`) and **Rhapsode** (`../ai_story_maker`).
Named for Odin's raven of memory.

Muninn holds the parts of memory that don't depend on what an app is *about*: how big the
context window is and how a prompt fits it, how a long stretch of turns is split into fold passes,
the semantic recall index and its relevance gate, fact dedupe, the emotion vocabulary, and the
multi-axis relationship engine. What a memory *says* (the fold prompts, what counts as a fact for a
companion vs. an assistant vs. a narrator) stays in each app, and later moves into per-use-case
profiles here. Design and roadmap: `../companion/MEMORY_CORE_PLAN.md`.

## Rules

- **No imports from either app.** The apps import Muninn, never the other way round. Anything an
  app-specific function used to do inline is passed in (e.g. `fold_chunks(..., render=...)`).
- **Behaviour changes are deliberate.** `tests/data/golden.json` is the exact output of
  Pantheon's code before it moved here (relationships, boundary text, context fitting, fold
  splitting, dedupe, recall). `tests/test_golden.py` must reproduce it. A diff there is a prompt or
  pacing change for both apps: decide it on purpose, update the golden file in the same commit,
  and say why in the message. Never regenerate it just to make the test pass.
- **Best-effort.** Nothing in memory may fail a chat turn. No embedding model → no recall and
  string-level dedupe; a corrupt index → empty.
- **Prompt changes are measured, not eyeballed.** Each app has an eval (`companion/eval/…`,
  `ai_story_maker/eval/story_memory`); record the rates with any change that reaches a prompt.

## Modules

| Module | What | From |
|---|---|---|
| `context` | effective window (setting vs backend), token estimate, `fit_history`, fold budget | Pantheon `services/context.py` |
| `fold` | `fold_chunks` (context-sized passes, never truncation), `fold_budget` | Pantheon `services/memory.py` |
| `recall` | `.vec.npz` index per scope, `index_add` / `index_search` (margin gate) / `recall_block` | Pantheon `services/memory.py` |
| `facts` | `dedupe_facts` (embedding cosine, string fallback) | Pantheon `services/memory.py` |
| `embeddings` | BGE-small-en-v1.5 int8, ONNX, CPU; model files from `EMBED_MODEL` / `EMBED_TOKENIZER` | Pantheon `services/embeddings.py` |
| `emotion` | core 8 / full 28 labels, `EMOTION_VALENCE`, `valence_of` | Pantheon `services/expressions.py` |
| `models` | `Relationship`, `RelationshipPreset` (on-disk format: keep fields stable) | Pantheon `models/schema.py` |
| `relationship` | axes, stages, intimacy ladder, `Pronouns`, `descriptor`, `boundary_note`, milestones | Pantheon `services/relationship.py` |
| `summary` | the closing `Where things stand:` line: drop a cut-off last line, keep exactly one stand line last, repair it with one short call when missing | new |
| `checks` | `clean_memory` / `keep_facts`: drop task talk, whole-line italic asides, echoed prompt rules and pasted transcript from a memory pass; the stand line is never touched | new |
| `text` | `strip_reasoning`: the answer only, no reasoning or template tags (used by both apps' `generate_answer`) | new |

The mechanics and the reasons behind every constant are documented in Pantheon's `MEMORY.md`,
`RELATIONSHIP.md` and `PROMPT_BUDGET.md`, and in the comments that moved with the code.

## Using it

This repository is **private** (`JotunheimPress/muninn`), so app images are built from a checkout
next to the app: `../muninn`, passed as `--build-context muninn-src=../muninn` by each app's
`run-podman.sh` and as `additional_contexts` in its `compose.yaml`. `MUNINN_REF` in each
Containerfile records the Muninn commit that app was tested with (and is the fallback clone,
which needs a credential). Host dev:

```bash
uv pip install --python <app>/.venv/bin/python -e ../muninn        # [embed] extra for recall
<app>/.venv/bin/python -m pytest -q ../muninn/tests
```

When an app moves to a newer Muninn, bump its `MUNINN_REF` in the same commit, and push Muninn
first.
