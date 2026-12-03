# Muninn

Character memory for LLM chat and story apps: companions, role-play, interactive fiction, voice
assistants. Named for Odin's raven of memory.

Muninn holds the parts of memory that don't depend on what an app is *about*: how big the
context window is and how a prompt fits it, how a long stretch of turns is split into fold passes,
the semantic recall index and its relevance gate, fact dedupe, the emotion vocabulary, and the
multi-axis relationship engine. What a memory *says* (the fold prompts, what counts as a fact for a
companion vs. an assistant vs. a narrator) stays in each app, and may later move into
per-use-case profiles here.

It is built and tested against [KoboldCPP](https://github.com/LostRuins/koboldcpp) as the LLM
backend, but nothing in it calls a backend: the app passes its own model client in.

## Architecture

Muninn is a library, not a service: no server, no database, no model of its own. A host app
(any AI app that needs a character to remember) keeps four things to itself
and hands Muninn only what each call needs.

```mermaid
flowchart LR
    subgraph HOST["Host app: any AI app with memory"]
        direction TB
        LLM["LLM client<br/>generate_answer<br/>generate_answer_full"]
        POLICY["Prompts and policy<br/>what a memory says,<br/>what counts as a fact"]
        STORE[("App storage<br/>JSON files, sessions, SQLite")]
        BUILD["Prompt builder<br/>system block, history,<br/>trailing notes"]
    end

    subgraph MUNINN["Muninn"]
        direction TB
        subgraph PROMPT["Prompt time: every turn"]
            CTX["context<br/>window size, fit_history"]
            RECALL["recall<br/>index_search, recall_block"]
            REL["relationship<br/>descriptor, boundary_note"]
        end
        subgraph WRITE["Write time: after the reply"]
            FOLD["fold<br/>fold_chunks, fold_budget"]
            TEXT["text<br/>strip_reasoning"]
            SUM["summary<br/>finish, join, repair_stand"]
            ROLL["rolling, consolidate<br/>append, condense, review"]
            CHK["checks<br/>clean_memory, keep_facts"]
            FACTS["facts<br/>dedupe_facts"]
            UPD["relationship.update<br/>recall.index_add"]
        end
        subgraph SHARED["Shared vocabulary"]
            EMO["emotion<br/>labels, valence_of"]
            MOD["models<br/>Relationship, RelationshipPreset"]
            EMB["embeddings<br/>BGE-small, ONNX, CPU, optional"]
            CHO["choice<br/>optional choice backend"]
        end
    end

    BUILD --> CTX
    BUILD --> RECALL
    BUILD --> REL
    LLM --> TEXT
    POLICY --> FOLD
    FOLD --> SUM
    SUM --> CHK
    SUM --> ROLL
    CHK --> FACTS
    RECALL --> EMB
    FACTS --> EMB
    REL --> MOD
    FACTS -. "with a backend" .-> CHO
    UPD --> EMO
    CHK -. "clean notes and facts, returned" .-> STORE
    UPD -. "updated relationship, returned" .-> STORE
```

Solid arrows are calls. Dotted arrows are results Muninn hands back, which the app saves.
Muninn never calls back into the app, and it never reads or writes app storage itself. The only file it touches is the recall index, at a path the app
passes in (a `.npz` file, or a `.db` SQLite file: no server either way). Everything the app owns goes in as an argument: the transcript renderer
(`fold_chunks(render=…)`), the model call (`repair_stand(generate=…)`), the fold prompt
(`clean_memory(prompt=…)`), and the names (`descriptor(rel, char, user)`).

### One chat turn

```mermaid
sequenceDiagram
    participant U as User
    participant A as Host app
    participant M as Muninn
    participant L as LLM backend
    participant S as App storage

    U->>A: message
    A->>S: load session, memory, relationship
    A->>M: recall.index_search(index, message)
    M-->>A: relevant past turns, or none
    A->>M: relationship.descriptor and boundary_note
    A->>M: context.fit_history(system block, history, window, reserve)
    M-->>A: history trimmed oldest-first to fit
    A->>L: chat request (streamed)
    L-->>U: reply
    A->>M: emotion.valence_of, relationship.update
    A->>S: save the turn and the relationship
    Note over A,M: then a background memory job, never blocking the reply
    A->>M: fold.fold_chunks(turns to fold, render, budget)
    loop each context-sized pass
        A->>L: generate_answer_full(fold prompt + transcript)
        L-->>A: text, truncated
        A->>M: text.strip_reasoning (inside the LLM client)
        A->>M: summary.finish, checks.clean_memory
        opt no "Where things stand" line
            A->>L: summary.repair_stand, one short call
        end
    end
    A->>M: checks.keep_facts, facts.dedupe_facts, recall.index_add
    A->>S: save summary, facts, index
```

## Rules

- **No imports from any app.** Apps import Muninn, never the other way round. Anything an
  app-specific function used to do inline is passed in (e.g. `fold_chunks(..., render=...)`).
- **Behaviour changes are deliberate.** `tests/data/golden.json` is the exact output of
  the code Muninn was extracted from, before it moved here (relationships, boundary text, context fitting, fold
  splitting, dedupe, recall). `tests/test_golden.py` must reproduce it. A diff there is a prompt or
  pacing change for every app that uses Muninn: decide it on purpose, update the golden file in the same commit,
  and say why in the message. Never regenerate it just to make the test pass.
- **Best-effort.** Nothing in memory may fail a chat turn. No embedding model → no recall and
  string-level dedupe; a corrupt index → empty.
- **Prompt changes are measured, not eyeballed.** Run your app's memory eval and record the
  rates with any change that reaches a prompt.

## Modules

| Module | What |
|---|---|
| `context` | effective window (setting vs backend), token estimate, `fit_history`, fold budget |
| `fold` | `drive` (runs the fold passes and commits only whole turns: a refused pass never leaves half a turn folded), `fold_chunks` (context-sized passes, never truncation; with `label=`, a split turn's later pieces name their speaker), `fold_budget` |
| `recall` | an index per scope, `index_add` / `index_search` (margin gate, alone as `passes_gate`) / `recall_block`; `index_count`, `index_trim`, `index_keyword_search`. The path's suffix picks the store: `.npz` (one numpy file, rewritten on each change) or `.db` (SQLite, a row per entry, FTS5 keyword index; an `.npz` sibling is imported once, or kept as `.unreadable` / `.unimported` when it can't be; a `.db` is never deleted, even empty; vectors of another length are refused). Writes to one index are serialised per process; only `.db` is safe across processes. `max_vectors` caps a scope (None: no cap) |
| `lanes` | memory lanes ([wiki](https://github.com/JotunheimPress/muninn/wiki/Memory-Lanes)): recall entries carry a `lane` (and `witnesses`); `where` / `search` read a lane and its bridged lanes only (own lane first, untagged entries never), `reach` follows `Bridge`s one hop (two-way unless made one-way), `bridge_block` renders bridged lanes' summary and state in a borrowed budget, `related` ranks lanes worth suggesting as bridges, with evidence (best-hit votes, both ways). Nothing here links lanes: the app asks the user |
| `facts` | `dedupe_facts` (embedding cosine, string fallback); `match_facts` says which stored item a candidate repeats; a veto keeps facts that swap a name, place or number; opt-in lexical reword check without the embedder. With a choice backend: `worth_reading` (skip turns that surely hold nothing before extracting) and `lifetime` (does a fact last, or end, and when: `expires_from`). Promotion candidates for a lanes commons: `across_lanes` (which lanes a fact appeared in) and `about_user` (choice backend: the user, or the task?) |
| `choice` | the optional choice backend for decisions (`Choose`: a label and a confidence from the model's probabilities, or None); `ask` never raises. Every step that takes one falls back to its old behaviour without it |
| `reinforce` | items keep the days they were restated; ACT-R strength; `evict` drops the weakest auto item first, newest quarter protected, curated last. Used by `episodic.add_notes` and `consolidate.append_items` (`Bullet`, `sync`). Ported in spirit from [claude-mem](https://github.com/thedotmack/claude-mem) (Apache-2.0) |
| `embeddings` | BGE-small-en-v1.5 int8, ONNX, CPU; model files from `EMBED_MODEL` / `EMBED_TOKENIZER` |
| `emotion` | core 8 / full 28 labels, `EMOTION_VALENCE`, `valence_of` |
| `models` | `Relationship`, `RelationshipPreset` (on-disk format: keep fields stable) |
| `relationship` | axes, stages, intimacy ladder, `Pronouns`, `descriptor`, `boundary_note`, milestones; `classify_activity` (the rung a passage depicts; with a choice backend, "any touch?" first) |
| `names` | finding characters in text: whole words, titles skipped (`mentioned`, `lines_about`) |
| `episodic` | what one character remembers about another: `Moment`s (sharp relationship changes, no model call) and `Note`s (app-extracted), recorded, capped and rendered (`PersonMemory`, `record_moment`, `add_notes`, `render`) |
| `summary` | the closing `Where things stand:` line: drop a cut-off last line, keep exactly one stand line last, repair it with one short call when missing |
| `rolling` | a rolling summary that can't lose the story: each pass appends notes for its new turns, the oldest notes are condensed past a budget (the newest never), and every pass goes through one gate (`check`: empty, story-shaped, echoed prompt); a refused pass changes nothing |
| `consolidate` | long-term bullets that only grow by appending (`append`, `append_items` with `Bullet` dates), and a review pass once a chat ends that may only delete (`review_prompt`, `parse_drops`, `drop`; at most `MAX_DROP_SHARE`, half, per pass) |
| `checks` | `clean_memory` / `keep_facts`: drop task talk, whole-line italic asides, echoed prompt rules and pasted transcript from a memory pass; the stand line is never touched |
| `text` | `strip_reasoning`: the answer only, no reasoning or template tags (for an app's `generate_answer`) |

The reasons behind every constant are in the comments next to it.

## Documentation

The [wiki](https://github.com/JotunheimPress/muninn/wiki) has a page per topic. Start with
[Chat Memory Management](https://github.com/JotunheimPress/muninn/wiki/Chat-Memory-Management)
if you are adding long-term memory to a chat for the first time: what a memory system adds over
session history and a summary fold, short-, medium- and long-term memory, and how they share the
context window.

## Plugging in an app

An app needs four things:

1. **An LLM client** with `async generate_answer(prompt, params) -> str`, returning
   `text.strip_reasoning(raw)`. Optionally it also has
   `async generate_answer_full(prompt, params) -> (str, bool)`, whose second value is "the
   reply used its whole `max_length`". With KoboldCPP, read that from `completion_tokens`, not
   `finish_reason`.
2. **A transcript renderer**: `render(messages) -> str`, one `Name: text` line per turn. The
   pasted-transcript check reads speaker names from those labels.
3. **Its own storage.** Muninn returns values; the app decides where they live. `Relationship` is
   a pydantic model, so `model_dump_json()` is its on-disk format.
4. **Its own prompts.** The fold and fact prompts are the app's. Pass them to `clean_memory` /
   `keep_facts` so echoed rules can be recognised.

Optionally, **a choice backend** (`muninn.choice`): `async choose(text, question, {label:
description}) -> (label, confidence) | None`, answered from a model's label probabilities rather
than generated text. `facts.worth_reading`, `facts.lifetime` and `relationship.classify_activity`
use it for their decisions when given one, and do what they did before when not. On 48 labelled
user turns, a choice backend invented no memories where a generating model invented 21.

A minimal integration (`tests/test_readme_example.py` runs this block, so it stays correct):

```python
from muninn import checks, context, fold, recall, relationship, summary

FOLD_PROMPT = ("Write the memory of this conversation as compact notes in the past tense. "
               "End with ONE line that starts \"Where things stand:\".")


def build_prompt(system, history, rel, user_text, index_path, window, max_tokens):
    """Prompt time: memory and relationship into the system block, then fit the window."""
    hits = recall.index_search(index_path, user_text)            # [] without the embedder
    parts = [system, relationship.descriptor(rel, "Mira", "Eli"), recall.recall_block(hits, 600)]
    fixed = [{"role": "system", "content": "\n\n".join(p for p in parts if p)}]
    kept, dropped = context.fit_history(fixed, history, window, context.reply_reserve(max_tokens))
    return fixed + kept, dropped


async def fold_memory(llm, turns, start, upto, render, window, previous=""):
    """Write time: fold turns [start, upto) into the rolling summary, pass by pass."""
    async def step(memory, p):                      # one pass: fold p.transcript into memory
        text, cut = await llm.generate_answer_full(
            f"{FOLD_PROMPT}\n\nExisting memory:\n{memory}\n\nNew events:\n{p.transcript}",
            {"max_length": 400})
        notes, stand = summary.finish(text, cut)
        notes, _junk = checks.clean_memory(notes, transcript=p.transcript, prompt=FOLD_PROMPT)
        if stand is None:
            stand = await summary.repair_stand(llm.generate_answer, p.transcript, "Mira and Eli")
        return summary.join(notes, stand) if (notes or stand) else None   # None: refused

    # drive() commits only whole turns: a refused pass keeps what landed before it, and a
    # turn too long for one pass is never half in the memory and half "not folded yet".
    run = await fold.drive(turns, start, upto, render, step, previous,
                           budget=fold.fold_budget(window))
    return run.state, run.end                       # store both; `end` is the high-water mark
```

For a whole chat built this way, see [`examples/memory_chat.py`](examples/memory_chat.py): per-user
storage, the window budget, `drive` with `rolling.fold`, a long-term facts list and recall, next to
the plain chat it replaces ([`examples/basic_chat.py`](examples/basic_chat.py)). The wiki page
[Adding Memory to a Basic Chat](https://github.com/JotunheimPress/muninn/wiki/Adding-Memory-to-a-Basic-Chat)
walks through the difference; `tests/test_examples.py` runs both.

After each reply, move the relationship with the reply's emotion,
`relationship.update(rel, emotion)`, and index the user's own turns for recall:
`recall.index_add(index_path, [{"text": …, "kind": "turn"}])`.

## Installing

Muninn is not on PyPI. Install it from GitHub, or from a checkout for development:

```bash
pip install "muninn @ git+https://github.com/JotunheimPress/muninn"            # numpy + pydantic only
pip install "muninn[embed] @ git+https://github.com/JotunheimPress/muninn"     # + semantic recall and dedupe
```

```bash
git clone https://github.com/JotunheimPress/muninn && cd muninn
python -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

Pin a release tag in your app (`muninn @ git+https://github.com/JotunheimPress/muninn@v0.1.0a5`):
memory behaviour is part of your prompts, so take new versions on purpose. Requires Python 3.12+.

### The embedding model

Semantic recall and semantic dedupe need [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
(MIT) as ONNX, which is not bundled. Point `EMBED_MODEL` at the `.onnx` file and
`EMBED_TOKENIZER` at its `tokenizer.json` (defaults: `/app/models/embed/model.onnx` and
`/app/models/embed/tokenizer.json`); `EMBED_THREADS` sets the CPU threads (default 2). Without them,
recall returns nothing and dedupe compares strings: nothing else changes.

## Versioning

Muninn is **alpha**. Versions follow [PEP 440](https://peps.python.org/pep-0440/) and, once it
reaches 1.0, [semantic versioning](https://semver.org/). Until then:

- **Any release may change the API.** Pre-releases (`0.1.0a1`, `0.1.0a2`, then `b`, `rc`) may
  rename, move or remove anything; a minor bump (`0.2.0`) may too. Each change is in
  [CHANGELOG.md](CHANGELOG.md).
- **Behaviour changes are called out.** Anything that changes what a prompt contains or how memory
  is kept (the pinned output in `tests/data/golden.json`, a constant, a stored format) has its own
  entry under **Changed behaviour**, even in a patch release.
- **Stored data keeps loading.** A release that changes an on-disk format (`Relationship`, the recall
  index) reads the old one, or says in the changelog how to migrate.

Each release is a git tag, `v<version>` (e.g. `v0.1.0a1`).

## License

[MIT](LICENSE).
