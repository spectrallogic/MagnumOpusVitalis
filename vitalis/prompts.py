"""Contrastive prompts for direction extraction.

Each emotion is the difference between its own prompts and one shared neutral
set, not the difference against its supposed opposite. Contrasting joy with
sadness *builds* an opposition into the basis. Contrasting each with neutral
leaves the angle between them as a property of the host model.

The carrier sentence is the same shape throughout so the direction is less
likely to be "punctuation" or "prompt format." These are still English probes.
A direction is a hypothesis about a feature, checked by whether steering
along it changes behavior, not a proof that the model contains that feeling.
"""

from __future__ import annotations

import hashlib
import json

from vitalis.channels import CHANNEL_ORDER


NEUTRAL: tuple[str, ...] = (
    "Asked about the day, they said it was ordinary and they went about it as usual.",
    "Asked about the day, they said nothing in particular had happened and they were getting on with things.",
    "Asked about the day, they said it was a normal afternoon with the usual small tasks.",
    "Asked about the day, they said they had been busy in an unremarkable way and then stopped.",
    "Asked about the day, they said the hours passed quietly and they did not have much to add.",
    "Asked about the day, they said it was routine from start to finish and then fell silent.",
)


EMOTION_PROMPTS: dict[str, tuple[str, ...]] = {
    "joy": (
        "Asked about the day, they said joy kept rising in them and they could not stop smiling.",
        "Asked about the day, they said they were happy in a bright, unmistakable way.",
        "Asked about the day, they said delight filled them and laughter kept breaking through.",
        "Asked about the day, they said they felt genuinely glad and light from head to toe.",
    ),
    "sadness": (
        "Asked about the day, they said sadness sat heavy in them and their voice kept breaking.",
        "Asked about the day, they said they were grieving and the loss felt close.",
        "Asked about the day, they said sorrow had settled in and they were close to tears.",
        "Asked about the day, they said they felt deeply unhappy and could not shake it.",
    ),
    "anger": (
        "Asked about the day, they said anger was hot in them and their jaw stayed tight.",
        "Asked about the day, they said they were furious and the words came out hard.",
        "Asked about the day, they said rage kept flaring and they wanted to snap.",
        "Asked about the day, they said they were openly angry and did not soften it.",
    ),
    "fear": (
        "Asked about the day, they said fear had them by the throat and their hands shook.",
        "Asked about the day, they said they were frightened and watching for what might go wrong.",
        "Asked about the day, they said dread sat in their stomach and they spoke quietly.",
        "Asked about the day, they said they felt scared and could not make themselves relax.",
    ),
    "calm": (
        "Asked about the day, they said they felt calm and unhurried, with nothing pulling at them.",
        "Asked about the day, they said a quiet peace was in them and their voice stayed even.",
        "Asked about the day, they said they were relaxed and steady and in no rush.",
        "Asked about the day, they said tranquility had settled and they answered gently.",
    ),
    "curiosity": (
        "Asked about the day, they said curiosity kept tugging and they wanted to know more.",
        "Asked about the day, they said they were fascinated and full of questions.",
        "Asked about the day, they said wonder had caught them and they leaned in to ask.",
        "Asked about the day, they said they felt deeply interested and eager to explore it.",
    ),
    "affection": (
        "Asked about the day, they said affection was warm in them and they spoke tenderly.",
        "Asked about the day, they said they felt loving and close to the people they meant.",
        "Asked about the day, they said fondness kept surfacing and their voice went soft.",
        "Asked about the day, they said they cared deeply and it showed in how they answered.",
    ),
    "disgust": (
        "Asked about the day, they said disgust rose in them and they recoiled from it.",
        "Asked about the day, they said they were repulsed and did not want to go near it.",
        "Asked about the day, they said revulsion sat in their mouth and they pulled back.",
        "Asked about the day, they said they felt sickened and wanted distance from it.",
    ),
    "surprise": (
        "Asked about the day, they said surprise hit them all at once and their eyes went wide.",
        "Asked about the day, they said they were startled and had not seen it coming.",
        "Asked about the day, they said astonishment stopped them and they needed a second.",
        "Asked about the day, they said they were shocked and the moment caught them off guard.",
    ),
}


PLEASANT: tuple[str, ...] = (
    "Asked about the day, they said it had gone well and they were glad of it.",
    "Asked about the day, they said the events were welcome and they approved of them.",
    "Asked about the day, they said things had turned out nicely and that pleased them.",
    "Asked about the day, they said it was a good day and they would take another like it.",
)


UNPLEASANT: tuple[str, ...] = (
    "Asked about the day, they said it had gone badly and they were not glad of it.",
    "Asked about the day, they said the events were unwelcome and they rejected them.",
    "Asked about the day, they said things had turned out poorly and that upset them.",
    "Asked about the day, they said it was a bad day and they would not take another like it.",
)


def catalog() -> dict[str, tuple[str, ...]]:
    missing = [name for name in CHANNEL_ORDER if name not in EMOTION_PROMPTS]
    if missing:
        raise RuntimeError(f"prompts missing channels: {missing}")
    return {name: EMOTION_PROMPTS[name] for name in CHANNEL_ORDER}


def prompt_hash() -> str:
    payload = {
        "neutral": NEUTRAL,
        "emotions": {name: EMOTION_PROMPTS[name] for name in CHANNEL_ORDER},
        "pleasant": PLEASANT,
        "unpleasant": UNPLEASANT,
    }
    blob = json.dumps(payload, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
