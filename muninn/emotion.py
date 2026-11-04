"""Emotion labels and their valence.

The label sets are the 8 core and 28 SillyTavern / GoEmotions labels a reply is
classified into; the valence of that label is what moves mood and relationships.
Classifying (a model call) stays in each app; this is only the shared vocabulary.
Moved from Pantheon's services/expressions.py.
"""
from __future__ import annotations

# Core emotion set (kept small to bound generation time). "neutral" is the default.
# Core set: small, fast, reliable (default).
CORE_EMOTIONS = [
    "neutral", "happy", "sad", "angry",
    "surprised", "embarrassed", "thoughtful", "love",
]

# Full set: the 28 SillyTavern / GoEmotions labels — compatible with existing
# SillyTavern sprite packs (same file names).
FULL_EMOTIONS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
    "nervousness", "neutral", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise",
]

# Emotional valence per label, [-1, 1]. Drives the running mood/relationship state.
EMOTION_VALENCE = {
    # core
    "neutral": 0.0, "happy": 0.8, "sad": -0.7, "angry": -0.85,
    "surprised": 0.1, "embarrassed": -0.05, "thoughtful": 0.05, "love": 0.95,
    # full (28)
    "admiration": 0.7, "amusement": 0.6, "anger": -0.85, "annoyance": -0.4,
    "approval": 0.5, "caring": 0.65, "confusion": -0.15, "curiosity": 0.25,
    "desire": 0.6, "disappointment": -0.5, "disapproval": -0.5, "disgust": -0.7,
    "embarrassment": -0.05, "excitement": 0.75, "fear": -0.7, "gratitude": 0.7,
    "grief": -0.9, "joy": 0.85, "nervousness": -0.3, "optimism": 0.6,
    "pride": 0.5, "realization": 0.1, "relief": 0.4, "remorse": -0.55,
    "sadness": -0.7, "surprise": 0.1,
}


def valence_of(emotion: str) -> float:
    return EMOTION_VALENCE.get(emotion, 0.0)
