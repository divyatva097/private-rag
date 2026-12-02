"""Automatic checks on a generated answer: are its numbers and citations backed by the sources?"""
from __future__ import annotations

import re

_CITATION = re.compile(r"\[(\d+)\]")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
}


def is_refusal(answer: str) -> bool:
    """True when the answer says the documents do not contain the information."""
    text = answer.lower().replace(chr(0x2019), "'")  # treat a curly apostrophe like a straight one
    return "i don't know" in text or "do not know" in text


def cited_sources(answer: str) -> set[int]:
    """The source numbers an answer cites, for example {1, 3} for "... [1] ... [3]"."""
    return {int(number) for number in _CITATION.findall(answer)}


def _numbers(text: str, spelled_out: bool = False) -> set[str]:
    """Numbers written in digits; with spelled_out, also 'three' -> '3' and so on."""
    found = {match.replace(",", "") for match in _NUMBER.findall(text)}
    if spelled_out:
        words = set(re.findall(r"[a-z]+", text.lower()))
        found |= {digit for word, digit in _NUMBER_WORDS.items() if word in words}
    return found


def check_answer(answer: str, question: str, source_texts: list[str]) -> list[str]:
    """Return a list of warnings. An empty list means every check passed.

    The checks are deliberately simple and strict:
    1. the answer cites at least one source, and only sources that exist;
    2. every number in the answer also appears in the question or the sources.
    They catch the most damaging mistake, an invented figure, but they are not
    proof that an answer is right.
    """
    if is_refusal(answer):
        return []

    warnings = []
    cited = cited_sources(answer)
    if not cited:
        warnings.append("The answer does not cite a source.")
    missing = sorted(number for number in cited if not 1 <= number <= len(source_texts))
    if missing:
        warnings.append(f"The answer cites sources that were not provided: {missing}")

    body = _LIST_MARKER.sub("", _CITATION.sub(" ", answer))
    allowed = _numbers(question, spelled_out=True)
    for text in source_texts:
        allowed |= _numbers(text, spelled_out=True)
    unsupported = sorted(_numbers(body) - allowed)
    if unsupported:
        warnings.append("Numbers not found in the sources: " + ", ".join(unsupported))
    return warnings
