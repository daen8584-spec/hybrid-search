"""Structure-aware chunking.

Text is split into paragraphs first. Paragraphs that fit the token budget are kept whole;
longer ones are split into sentences, and sentences longer than the budget are split by
words. Units are then packed greedily into chunks, and each new chunk starts with up to
`overlap_tokens` of trailing context from the previous one.

The default counter approximates tokens with words and punctuation marks. Callers may
supply the embedding tokenizer to measure the text that actually goes into each chunk.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

_TOKEN = re.compile(r"\w+|[^\w\s]")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class Chunk:
    ordinal: int
    text: str
    token_count: int


@dataclass(frozen=True, slots=True)
class _Unit:
    text: str
    tokens: int
    paragraph: int


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


def _split_words(text: str, max_tokens: int, measure: Callable[[str], int]) -> list[str]:
    pieces: list[str] = []
    current = ""
    current_tokens = 0
    for word in text.split(" "):
        candidate = f"{current} {word}" if current else word
        tokens = current_tokens + count_tokens(word) if measure is count_tokens else measure(candidate)
        if current and tokens > max_tokens:
            pieces.append(current)
            current = word
            current_tokens = measure(word)
        else:
            current = candidate
            current_tokens = tokens
    if current:
        pieces.append(current)
    return pieces


def _units(text: str, max_tokens: int, measure: Callable[[str], int]) -> list[_Unit]:
    units: list[_Unit] = []
    paragraphs = (_WHITESPACE.sub(" ", p).strip() for p in _PARAGRAPH_BREAK.split(text))
    for index, paragraph in enumerate(p for p in paragraphs if p):
        size = measure(paragraph)
        if size <= max_tokens:
            units.append(_Unit(paragraph, size, index))
            continue
        for sentence in _SENTENCE_END.split(paragraph):
            pieces = (
                [sentence] if measure(sentence) <= max_tokens else _split_words(sentence, max_tokens, measure)
            )
            units.extend(_Unit(piece, measure(piece), index) for piece in pieces)
    return units


def _join(units: list[_Unit]) -> str:
    text = units[0].text
    for previous, unit in pairwise(units):
        text += (" " if unit.paragraph == previous.paragraph else "\n\n") + unit.text
    return text


def chunk_text(
    text: str,
    max_tokens: int = 384,
    overlap_tokens: int = 48,
    *,
    token_counter: Callable[[str], int] | None = None,
) -> list[Chunk]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must be at least 0 and smaller than max_tokens")

    def size(units: list[_Unit]) -> int:
        if token_counter is not None:
            return token_counter(_join(units))
        return sum(unit.tokens for unit in units)

    chunks: list[Chunk] = []
    current: list[_Unit] = []
    for unit in _units(text, max_tokens, token_counter or count_tokens):
        if current and size([*current, unit]) > max_tokens:
            chunks.append(Chunk(len(chunks), _join(current), size(current)))
            overlap: list[_Unit] = []
            for previous in reversed(current):
                if size([previous, *overlap]) > overlap_tokens:
                    break
                overlap.insert(0, previous)
            current = overlap if size([*overlap, unit]) <= max_tokens else []
        current.append(unit)

    if current:
        chunks.append(Chunk(len(chunks), _join(current), size(current)))
    return chunks
