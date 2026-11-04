"""Golden cases: the exact outputs Muninn's code must reproduce.

Muninn started as a pure move of code out of Pantheon (companion/services). The
outputs in data/golden.json were captured from Pantheon's code BEFORE the move,
through an adapter with the same shape as `MuninnApi` in test_golden.py. Any
difference means the move (or a later change) altered behaviour, which for this
code means altered prompts — so a diff here is a decision to make on purpose,
never a file to regenerate to make a test pass.

`run(api)` is deterministic: a seeded RNG, a fake embedder (bag of hashed
words — real BGE is not needed to check that the index and gate logic did not
change), and timestamps left out.
"""
from __future__ import annotations

import asyncio
import hashlib
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DIM = 384


class FakeEmbedder:
    """Deterministic stand-in for embeddings.available/encode."""

    @staticmethod
    def available() -> bool:
        return True

    @staticmethod
    def encode(texts, is_query: bool = False):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in (t or "").lower().split():
                w = w.strip(".,!?:;'\"")
                if not w:
                    continue
                h = int(hashlib.sha256(w.encode()).hexdigest()[:8], 16)
                out[i, h % DIM] += 1.0
            out[i, 0] += 0.3 if is_query else 0.1    # a shared component, like real embeddings
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return (out / np.maximum(norms, 1e-12)).astype(np.float32)


class FakeKobold:
    def __init__(self, answers):
        self.answers = list(answers)

    async def generate_answer(self, prompt, params):
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


def _rel_dump(rel) -> dict:
    return rel.model_dump(exclude={"created_at", "updated_at"})


PRONOUN_SPECS = ["", "she/her", "he/him", "they/them", "it/its", "xe/xem/xyr", "xe/xem",
                 "They/Them", "nonsense"]

WORDS = ("the dog Biscuit sailing trip Leeds paramedic Nadia coffee ship weld Bill Tom "
         "allergic peanuts guitar mother birthday garden rain market Lisbon train night "
         "promise letter sister brother cat book tea storm harbour lantern").split()


def _sentence(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def run(api) -> dict:
    rng = random.Random(20261104)
    out: dict = {}

    # --- emotion valence ------------------------------------------------------------
    out["valence"] = {e: api.valence_of(e) for e in sorted(api.EMOTION_VALENCE)}
    out["valence"]["<unknown>"] = api.valence_of("not-an-emotion")
    emotions = sorted(api.EMOTION_VALENCE) + ["", "not-an-emotion"]

    # --- relationship -----------------------------------------------------------------
    R = api.relationship
    out["pronouns"] = {}
    for spec in PRONOUN_SPECS:
        p = R.Pronouns.parse(spec)
        out["pronouns"][spec] = [p.s, p.S, p.o, p.p, p.P, p.is_, p.does, p.has,
                                 p.v("deflect"), p.v("go"), p.v("push")]

    rels = []
    for i in range(80):
        rel = api.Relationship(
            character_id=f"c{i}", persona_id="p",
            affection=rng.choice([0, rng.uniform(0, 100), 100]),
            trust=rng.uniform(0, 100), attraction=rng.uniform(0, 100),
            tension=rng.choice([0, rng.uniform(0, 100), 85]),
            emotional_intimacy=rng.uniform(0, 100),
            physical_willingness=rng.choice([0, rng.uniform(0, 100), 95]),
            milestones=rng.sample(["friends", "close", "romantic", "first_kiss"], rng.randint(0, 2)),
        )
        trace = [_rel_dump(rel)]
        for _ in range(10):
            e = rng.choice(emotions)
            power = rng.choice([0.0, -70.0, 70.0, rng.uniform(-100, 100)])
            social = rng.choice([50.0, 10.0, 90.0, rng.uniform(0, 100)])
            valence = rng.choice([None, None, None, rng.uniform(-1, 1)])
            R.update(rel, e, power, social, valence=valence)
            trace.append(_rel_dump(rel))
            if rng.random() < 0.4:
                R.escalate(rel, rng.randint(0, 7), social)
                trace.append(_rel_dump(rel))
        spec = PRONOUN_SPECS[i % len(PRONOUN_SPECS)]
        pr = R.Pronouns.parse(spec)
        power = [-80.0, -40.0, 0.0, 39.0, 40.0, 90.0][i % 6]
        social = [10.0, 39.9, 40.0, 75.0][i % 4]
        out.setdefault("relationships", []).append({
            "trace": trace,
            "stage": R.stage_of(rel), "rank": R._stage_rank(rel),
            "tier": list(R.physical_tier(rel)), "emotional_level": R.emotional_level(rel),
            "summary": R.summary(rel),
            "newly_reached": [m["id"] for m in R.newly_reached(rel)],
            "descriptor": R.descriptor(rel, "Mira", "Eli", power, social, pronouns=pr),
            "descriptor_default": R.descriptor(rel, "Mira", "Eli"),
            "boundary": R.boundary_note(rel, "Mira", "Eli", pronouns=pr),
            "boundary_default": R.boundary_note(rel, "Mira", "Eli"),
        })
        rels.append(rel)

    # Every tier and tension band, explicitly, for the boundary text.
    out["tiers"] = []
    for w in (0, 7.9, 8, 21.9, 22, 36, 50, 64, 78, 89.9, 90, 100):
        for t in (0, 39.9, 40, 59.9, 60, 79.9, 80):
            rel = api.Relationship(physical_willingness=w, tension=t, trust=50, affection=50)
            out["tiers"].append([w, t, R.physical_tier(rel)[0], R.boundary_note(rel, "A", "B"),
                                 R.descriptor(rel, "A", "B", 0, 50, R.Pronouns.parse("they/them"))])

    out["milestones"] = [{k: m[k] for k in ("id", "toast", "beat")} for m in R.MILESTONES]
    out["constants"] = {"RATE": R.RATE, "ESC_RATE": R.ESC_RATE, "PHYSICAL_TIERS": R.PHYSICAL_TIERS,
                        "_TIER_THRESHOLDS": R._TIER_THRESHOLDS, "_STAGE_ORDER": R._STAGE_ORDER}

    preset = api.RelationshipPreset(power_dynamic=-30, social_acceptance=20, affection=40,
                                    trust=35, attraction=10, tension=70,
                                    emotional_intimacy=5, physical_willingness=3)
    out["from_preset"] = _rel_dump(R.from_preset(preset, "cid", "pid"))

    async def acts():
        res = []
        for ans in ["3", " 7 ", "none", "The answer is 5.", "9", "", ValueError("down")]:
            res.append(await R.classify_activity(FakeKobold([ans]), "they kissed"))
        res.append(await R.classify_activity(FakeKobold([]), "   "))
        return res
    out["classify_activity"] = asyncio.run(acts())

    # --- context ---------------------------------------------------------------------
    C = api.context
    out["context"] = {
        "effective": [[s, b, C.effective(s, b)] for s in (0, -1, 4096, 8192, 32768)
                      for b in (None, 0, 4096, 8192, 131072)],
        "tokens": [C.tokens(t) for t in ("", None, "a", "abcd", "abcde", "x" * 1001)],
        "reserve": [C.reply_reserve(m) for m in (None, 0, 220, 1024)],
        "fold_chars": [C.fold_transcript_chars(l, r) for l in (2048, 4096, 8192, 32768)
                       for r in (0, 3000, 9000)],
        "consts": [C.DEFAULT_CONTEXT, C.CHARS_PER_TOKEN, C.MESSAGE_OVERHEAD,
                   C.CONTINUE_TOKENS, C.SAFETY_TOKENS],
    }
    fits = []
    for _ in range(40):
        fixed = [{"role": "system", "content": _sentence(rng, rng.randint(5, 400))}]
        hist = [{"role": rng.choice(["user", "assistant"]),
                 "content": _sentence(rng, rng.randint(1, 200))} for _ in range(rng.randint(0, 30))]
        limit, reserve = rng.choice([1024, 2048, 4096, 8192]), rng.choice([0, 300, 1500])
        kept, dropped = C.fit_history(fixed, hist, limit, reserve)
        fits.append([len(hist), len(kept), dropped, kept == hist[dropped:]])
    out["context"]["fit_history"] = fits

    # --- fold chunks -----------------------------------------------------------------
    def render(ms):
        return "\n".join(f"{m.role}: {m.content}" for m in ms if m.role != "system")

    chunks = []
    for _ in range(40):
        msgs = [SimpleNamespace(role=rng.choice(["user", "char", "system", "narrator"]),
                                content=_sentence(rng, rng.randint(1, 120)))
                for _ in range(rng.randint(0, 40))]
        start = rng.randint(0, max(0, len(msgs) - 1))
        upto = rng.randint(start, len(msgs))
        budget = rng.choice([50, 200, 1000, 5000])
        chunks.append(api.fold_chunks(msgs, start, upto, render, budget))
    out["fold_chunks"] = chunks
    out["fold_consts"] = [api.FOLD_RESERVE_TOKENS, api.fold_budget(8192), api.fold_budget(4096),
                          api.fold_budget(2048)]

    # --- semantic dedupe + recall ------------------------------------------------------
    with api.fake_embedder(FakeEmbedder):
        existing = ["Eli owns a dog named Biscuit", "Eli is allergic to peanuts",
                    "Nadia is a paramedic in Leeds"]
        cands = ["Eli owns a dog named Biscuit.", "eli owns a dog named biscuit",
                 "Eli has a dog called Biscuit", "Eli plays the guitar",
                 "Eli plays the guitar", "Nadia works as a paramedic in Leeds"]
        out["dedupe"] = {str(thr): api.dedupe(cands, existing, thr) for thr in (0.5, 0.86, 0.99)}
        out["dedupe_empty"] = [api.dedupe([], existing, 0.86), api.dedupe(cands, [], 0.86)]

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.vec.npz"
            entries = [{"text": _sentence(rng, rng.randint(3, 60)), "kind": rng.choice(["turn", "fact"])}
                       for _ in range(30)]
            entries.append({"text": "   ", "kind": "turn"})
            out["index_add"] = [api.index_add(path, entries[:20]),
                                api.index_add(path, entries[20:]),
                                api.index_add(path, [{"text": "Eli fact one about tea", "kind": "fact"}],
                                              replace_kind="fact"),
                                api.index_add(path, [])]
            vectors, meta = api.index_load(path)
            out["index_meta"] = [[m["text"], m["kind"]] for m in meta]
            searches = []
            queries = (["hi", "hello there", "what about the dog Biscuit and the trip",
                        "tea", "Eli fact one about tea please", _sentence(rng, 8), _sentence(rng, 12)]
                       + [_sentence(rng, rng.randint(3, 14)) for _ in range(120)])
            for q in queries:
                for k in (1, 4):
                    hits = api.index_search(path, q, k)
                    searches.append([q, k, [[h["text"], h["kind"], round(h["score"], 5)] for h in hits]])
            out["index_search"] = searches
            # Eviction: turns go before facts.
            api.set_max_vectors(10)
            try:
                api.index_add(path, [{"text": _sentence(rng, 5), "kind": "turn"} for _ in range(4)])
                _, meta = api.index_load(path)
                out["evicted"] = [[m["text"], m["kind"]] for m in meta]
            finally:
                api.set_max_vectors(None)
            out["missing_index"] = api.index_search(Path(d) / "nope.vec.npz", "where is the dog Biscuit", 4)

    hits = [{"text": "Eli likes tea", "kind": "turn", "score": 0.7},
            {"text": "  ", "kind": "turn", "score": 0.6},
            {"text": "x" * 300, "kind": "turn", "score": 0.6},
            {"text": "Eli fears storms", "kind": "fact", "score": 0.5}]
    out["recall_block"] = [api.recall_block(hits, b, shown)
                           for b in (0, 30, 60, 200, 2000) for shown in ("", "Eli likes tea")]
    out["recall_block_none"] = api.recall_block([], 500)
    out["recall_consts"] = api.recall_consts()
    return out
