"""Needle-in-a-haystack harness: builds long-context prompts with a randomized,
verifiable fact buried at a controllable depth, and scores whether a model's
response recovers it.

I'm using a randomized secret code per trial instead of the classic fixed
"best thing to do in San Francisco" needle (Kamradt's original) on purpose --
a fixed needle risks being memorized from pretraining data at this point,
which would make retrieval look better than it actually is. A random code
can only be answered by actually reading the context.

Token counting is pluggable: pass a real tokenizer's encode-length when
running against a model, or use the default word-count approximation for
fast, GPU-free unit tests.
"""

from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass
from typing import Callable

TokenCounter = Callable[[str], int]

# Generic filler sentences, unrelated to the needle. Self-contained on
# purpose -- no external corpus to download, so the harness works offline
# and stays fully reproducible from a seed.
_DISTRACTORS = [
    "The committee reviewed the quarterly budget before adjourning for lunch.",
    "A light rain fell over the harbor as the ferries came in.",
    "Most of the museum's east wing was closed for renovation that year.",
    "The recipe calls for two cups of flour and a pinch of salt.",
    "Traffic on the bridge was backed up for nearly an hour.",
    "The orchestra tuned their instruments before the conductor arrived.",
    "Local farmers reported a stronger than usual harvest this season.",
    "The library extended its weekend hours starting in the fall.",
    "Several species of migratory birds pass through the valley each spring.",
    "The old clock tower has needed repairs for over a decade.",
    "Engineers spent the morning inspecting the new section of track.",
    "The bakery on the corner sells out of croissants by nine most days.",
    "A new bike lane was added along the riverfront last year.",
    "The professor's lecture ran twenty minutes over the scheduled time.",
    "Volunteers cleaned up the park after the weekend festival.",
    "The ferry schedule changes slightly during the winter months.",
    "Construction on the new wing is expected to finish next spring.",
    "The chess club meets every Tuesday evening in the community hall.",
    "A power outage affected three neighborhoods for about an hour.",
    "The vineyard's harvest begins earlier than most in the region.",
    "The city council debated the new zoning proposal for hours.",
    "Rows of solar panels now cover the roof of the old warehouse.",
    "The hiking trail was closed briefly after a small rockslide.",
    "A traveling exhibit on local history opened at the gallery.",
    "The marathon route was changed this year to avoid the bridge.",
]

_CITIES = [
    "Marseille", "Kyoto", "Porto", "Nairobi", "Wellington", "Reykjavik",
    "Cusco", "Tallinn", "Penang", "Valparaiso", "Ljubljana", "Fez",
]


@dataclass(frozen=True)
class NeedleTrial:
    needle_sentence: str
    question: str
    expected_answer: str


def generate_needle(rng: random.Random) -> NeedleTrial:
    city = rng.choice(_CITIES)
    code = "".join(rng.choices(string.ascii_uppercase + string.digits, k=6))
    return NeedleTrial(
        needle_sentence=f"The secret access code for the {city} facility is {code}.",
        question=f"What is the secret access code for the {city} facility?",
        expected_answer=code,
    )


def _word_count(text: str) -> int:
    """Default token counter: crude but fast, no tokenizer download needed."""
    return int(len(text.split()) * 1.3)


def build_context(
    target_tokens: int,
    rng: random.Random,
    count_tokens: TokenCounter = _word_count,
) -> list[str]:
    """Returns a list of filler sentences totalling roughly target_tokens."""
    sentences: list[str] = []
    total = 0
    pool = list(_DISTRACTORS)
    while total < target_tokens:
        if not pool:
            pool = list(_DISTRACTORS)
            rng.shuffle(pool)
        sentence = pool.pop()
        sentences.append(sentence)
        total += count_tokens(sentence)
    return sentences


def build_prompt(
    context_tokens: int,
    depth_pct: float,
    rng: random.Random,
    count_tokens: TokenCounter = _word_count,
) -> tuple[str, NeedleTrial]:
    """Builds a full prompt with the needle inserted at depth_pct (0.0 = start,
    1.0 = end of the haystack, before the question)."""
    if not 0.0 <= depth_pct <= 1.0:
        raise ValueError(f"depth_pct must be in [0, 1], got {depth_pct}")

    needle = generate_needle(rng)
    sentences = build_context(context_tokens, rng, count_tokens)
    insert_at = int(len(sentences) * depth_pct)
    sentences.insert(insert_at, needle.needle_sentence)

    haystack = " ".join(sentences)
    prompt = (
        f"{haystack}\n\n"
        f"Question: {needle.question}\n"
        f"Answer with just the code, nothing else."
    )
    return prompt, needle


def score(response: str, needle: NeedleTrial) -> bool:
    """Fuzzy match: did the response contain the exact code, case-insensitive?"""
    cleaned = re.sub(r"[^A-Z0-9]", "", response.upper())
    return needle.expected_answer.upper() in cleaned
