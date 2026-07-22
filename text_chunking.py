"""
text_chunking.py
-----------------
CSM-1B's backbone has a hard 2048-token context ceiling (context + text +
generated audio frames all share it - it's baked into the pretrained
checkpoint's RoPE scaling, not something you can raise after the fact).
At ~80ms/audio-frame that's a low-minutes theoretical ceiling for a single
generate() call at best, and in practice much less once reference context
is included - and quality drifts badly on long single-shot autoregressive
spans regardless, since CSM was trained on conversational turns, not
monologues.

Long-form output (the "3 minutes" a user might want) is achieved the same
way most long-form TTS systems do it under the hood: split the text into
sentence-sized chunks and generate them as a sequence, carrying a bounded
window of prior chunks as context for voice consistency - never the full
unbounded history, or you just hit the same 2048-token wall later, deeper
into the render.
"""

import re
from typing import List

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u2026])\s+")


def split_into_speech_chunks(text: str, max_chars: int) -> List[str]:
    """
    Splits text into chunks no longer than max_chars, breaking on sentence
    boundaries wherever possible. Greedily packs whole sentences into each
    chunk; only hard-splits (at the nearest preceding whitespace) if a
    single sentence alone exceeds max_chars.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    chunks: List[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            # a single sentence is itself too long - flush what we have, then hard-wrap it
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_wrap(sentence, max_chars))
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks


def _hard_wrap(sentence: str, max_chars: int) -> List[str]:
    words = sentence.split(" ")
    chunks: List[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks
