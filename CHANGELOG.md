# Changelog

All notable changes to Muninn. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [PEP 440](https://peps.python.org/pep-0440/) (see "Versioning" in the README).
Muninn is alpha: any release may change the API.

## Unreleased

## 0.1.0a3 - 2026-12-02

### Added
- `label=` on `fold_chunks` and `fold.drive`: a callable naming a turn's speaker. With it, the
  later pieces of a turn too long for one pass begin "Brian (continued): ", so the model can
  tell who said them; `render` only labels the first (#14). `continued=` formats the prefix
  (default `fold.continued_label`). The prefix counts against the budget, and one longer than
  half the budget is left off. Without `label`, output is unchanged: the app names the speaker,
  because guessing from the text would invent one for a turn that starts "Note: ...".

### Fixed
- A span of several turns is never cut into pieces. Spans were sized by adding per-turn lengths
  plus one, so a `render` that joins turns with more (blank lines) could overshoot the budget
  and be cut, mixing speakers in a piece and ending pieces before turns they carried; a span
  now gives turns back until its real render fits. `golden.json` is unchanged.

## 0.1.0a2 - 2026-12-02

### Added
- `fold.drive`: runs the fold passes for a range of turns and commits only whole turns. A turn
  too long for one pass is a unit of several pieces, run on a copy of the state and committed
  after its last piece; a refusal or an exception part-way through drops the copy, so the result
  never holds half a turn. The turns a unit completes are passed once, on its final piece.
  Never raises (#11). The README example uses it.

### Documentation
- Docstrings no longer assume the apps Muninn came from or their container layout
  ("both apps", a baked-in model path, the other tools in that stack).

## 0.1.0a1 - 2026-12-02

The first versioned release: everything since Muninn was extracted from the app it was written for.

### Added
- `context`, `fold`, `recall`, `facts`, `embeddings`, `emotion`, `models` and `relationship`, moved
  from the original app unchanged; `tests/data/golden.json` pins their output from before the move.
- `text.strip_reasoning`: only the answer from a model's output, with tagged or untagged reasoning
  and stray template tags removed.
- `summary`: the closing "Where things stand:" line is kept through the token cap, and repaired
  with one short call when missing.
- `checks`: `clean_memory` / `keep_facts` drop task talk, echoed prompt rules and pasted transcript.
- `names` and `episodic`: what one character remembers about another, as moments and notes; name
  matching understands role titles ("the captain" is Captain Imra).
- `emotion.normalize`: maps a classifier's off-list answer to the nearest label.
- `consolidate`: append-only folds and a review pass that only deletes.
- `reinforce`: memories that keep coming up outlast ones mentioned once (ACT-R strength); a veto
  keeps facts that swap a name, place or number apart in dedupe.
- `rolling`: a rolling summary that appends notes, condenses only the oldest, and drops notes that
  name someone the story never mentioned.
- `recall`: entries keep their own fields and search can be filtered (`where=`); indexes can be
  uncapped (`max_vectors=None`), stored in SQLite (`.db`, with an FTS5 keyword index and safe
  writes from several threads and processes), and an `.npz` index is imported into a `.db` once.
- `context.reply_reserve` counts each continuation round.
- MIT license, package metadata, and this changelog.

### Fixed
- Recall indexes no longer lose entries: an `.npz` is never deleted unread on import (it is kept
  as `.unreadable` / `.unimported`), a `.db` is never deleted, vectors of another length are
  refused, the keyword index is filled from existing rows, reads open read-only, and `.npz` saves
  use their own temp file.
- Rolling summary notes come out in the past tense; grounding keeps adjectives of known names and
  notes that open with an irregular verb.

### Changed behaviour
- `fold_chunks` splits a turn longer than the whole budget into several passes instead of cutting
  it. Every piece but the last ends at the turn's own index, so end indices may repeat. The
  `fold_chunks` section of `golden.json` changed accordingly.
- An emptied `.db` recall index stays on disk; use `index_count()` rather than `path.exists()`.
