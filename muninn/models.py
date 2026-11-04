"""Pydantic models that belong to Muninn's engines, not to either app.

Moved verbatim from Pantheon's models/schema.py, which re-exports them, so stored
JSON is unchanged. Field names and defaults are an on-disk format: every
relationship file in both apps is one of these.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


def _uid() -> str:
    return str(uuid.uuid4())


def _now() -> str:
    return datetime.now().isoformat()


class Relationship(BaseModel):
    """Persistent per (character, persona) relationship state. Multi-axis, 0-100 each."""
    character_id: str = ""
    persona_id: str = ""
    affection: float = 0.0
    trust: float = 0.0
    attraction: float = 0.0
    tension: float = 0.0
    emotional_intimacy: float = 0.0     # openness/vulnerability (gated by trust)
    physical_willingness: float = 0.0   # autonomous openness to physical intimacy -> ladder tier
    power_dynamic: Optional[float] = None       # per-relationship override of the card default
    social_acceptance: Optional[float] = None   # per-relationship override of the card default
    milestones: List[str] = []          # tier ids already reached (Phase 2, one-time events)
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)


class RelationshipPreset(BaseModel):
    """A reusable scenario seed: context + starting relationship metrics for a new chat."""
    id: str = Field(default_factory=_uid)
    name: str = "New preset"
    description: str = ""
    character_id: str = ""               # optional pairing (suggested character)
    persona_id: str = ""                 # optional pairing (suggested persona)
    # context
    power_dynamic: float = 0.0           # -100 ({{user}} holds power) .. +100 (character does)
    social_acceptance: float = 50.0      # 0 taboo/stigmatized .. 100 accepted
    # starting relationship metrics (the character's genuine starting feelings)
    affection: float = 0.0
    trust: float = 0.0
    attraction: float = 0.0
    tension: float = 0.0
    emotional_intimacy: float = 0.0
    physical_willingness: float = 0.0
    scenario_note: str = ""              # optional opening/context line
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)
