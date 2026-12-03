"""Muninn — character memory for LLM chat and story apps.

Named for Odin's raven of memory. Pure Python with no imports from any app:
apps import Muninn, never the other way round.

Modules:
  context       the context window: effective size, token estimate, history fit
  fold          context-sized fold passes over a range of turns; `drive` runs them, whole turns only
  recall        embedding index per scope + the margin-gated relevance search
  lanes         memory lanes: lane/witness recall filters, bridges (one hop), bridged summaries, bridge suggestions
  facts         semantic dedupe of candidate facts; what is worth reading, how long a fact lasts;
                promotion candidates across lanes
  choice        the optional choice backend for decisions (a label and a confidence)
  embeddings    local BGE-small ONNX/CPU sentence embeddings (optional extra)
  emotion       emotion label sets and valence
  models        Relationship, RelationshipPreset
  relationship  the multi-axis relationship engine, descriptor and boundary note
  names         finding characters in text: whole words, titles skipped
  episodic      what one character remembers about another: moments and notes
  summary       the rolling summary's closing "Where things stand:" line, kept through the token cap
  checks        drop non-memory lines: task talk, echoed prompt rules, pasted transcript
  text          strip_reasoning: only the answer from a model's output, before it is stored
"""
__version__ = "0.1.0a5"         # PEP 440; see CHANGELOG.md. The only place the version is set.
