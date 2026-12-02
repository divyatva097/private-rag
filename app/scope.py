"""Questions about particular files: which documents a question points at, whether it
asks for their text, and how to put a file's text back together from its chunks."""
from __future__ import annotations

import re

MAX_FILES = 5  # at most this many files are read out in one answer

_TEXT_NOUN = r"(?:text|texts|lines?|contents?|words?|wording|everything|transcript)"
# "the lines about refunds" is a question about a topic, not a request for the whole text
_NOT_A_TOPIC = r"(?!\s+(?:about|that|which|where|with|containing|regarding|mentioning|related)\b)"
_VERB = (
    r"(?:read|extract|show|display|print|give|get|copy|list|output|write|type|tell|fetch|pull"
    r"|return|provide|see|view|dump|reproduce|quote)"
)
_WANTS_TEXT = re.compile(
    rf"\b{_VERB}\b.*\b{_TEXT_NOUN}\b{_NOT_A_TOPIC}"
    r"|\b(?:transcribe|transcription|ocr|verbatim|word for word|line by line)\b"
    rf"|\b(?:full|whole|entire|complete|raw|exact|all(?: of)?(?: the)?|each(?: and every)?|every)\s+{_TEXT_NOUN}\b{_NOT_A_TOPIC}"
    r"|\bwhat(?:'s| is| was)? written\b"
    r"|\bwhat (?:does|do) .{0,60}\bsay\s*\??\s*$"
    r"|\b(?:text|contents?|transcript|wording)\s+(?:of|in|from|inside|on)\b",
    re.IGNORECASE | re.DOTALL,
)
_READ_FIRST = re.compile(r"^\s*(?:please\s+)?(?:read|extract)\b", re.IGNORECASE)
_ASKS_SOMETHING = re.compile(
    r"\b(?:tell|answer|find|explain|summari[sz]e|summary|calculate|compare|how|why|when|who|which|what)\b",
    re.IGNORECASE,
)

_POINTER = r"(?:the|this|that|these|those|my|our|both|all|each|every)"
_UPLOAD_WORD = r"(?:uploaded|attached|above|given|provided|scanned|latest|last|new|newest|recent|same|whole|entire)"
_IMAGE = r"(?:image|picture|photo|photograph|screenshot|scan|pic)"
_FILE = r"(?:document|file|pdf|attachment|upload)"
_IMAGE_REFERENCE = re.compile(
    rf"\b(?:{_POINTER}\s+(?:{_UPLOAD_WORD}\s+){{0,2}}|(?:{_UPLOAD_WORD}\s+){{1,2}})({_IMAGE})(s?)\b", re.IGNORECASE
)
_FILE_REFERENCE = re.compile(
    rf"\b(?:{_POINTER}\s+(?:{_UPLOAD_WORD}\s+){{0,2}}|(?:{_UPLOAD_WORD}\s+){{1,2}})({_FILE})(s?)\b", re.IGNORECASE
)
_RECENT = re.compile(r"\b(?:uploaded|attached|latest|last|new|newest|recent|just)\b", re.IGNORECASE)


def wants_text(question: str) -> bool:
    """True when the question asks to see a file's text itself ("extract every line of ...")."""
    if _WANTS_TEXT.search(question):
        return True
    return bool(_READ_FIRST.search(question)) and not _ASKS_SOMETHING.search(question)


def _normalize(text: str) -> str:
    """Lower case, with every run of punctuation, underscores and spaces turned into one space."""
    return " ".join(re.sub(r"[\W_]+", " ", text.lower()).split())


def named_files(question: str, names: list[str]) -> list[str]:
    """The files a question names, for example "invoice.png" or "the leave policy".

    A full file name always counts. A name without its extension counts when it is
    distinctive: at least two words or eight characters.
    """
    padded = f" {_normalize(question)} "
    exact, loose = [], {}
    for name in names:
        base = name.rsplit("/", 1)[-1]
        full = _normalize(base)
        stem = _normalize(base.rsplit(".", 1)[0]) if "." in base else full
        if full and f" {full} " in padded:
            exact.append(name)
        elif stem and (len(stem) >= 8 or " " in stem) and f" {stem} " in padded:
            loose[name] = stem
    if exact:
        return exact
    # "leave policy 2024" also contains "leave policy": keep only the longest match
    return [
        name
        for name, stem in loose.items()
        if not any(stem != other and f" {stem} " in f" {other} " for other in loose.values())
    ]


def pointed_at(question: str) -> tuple[str, bool, bool] | None:
    """A reference to uploads without a name: ("image" or "file", plural?, recent?)."""
    match = _IMAGE_REFERENCE.search(question)
    kind = "image"
    if match is None:
        match, kind = _FILE_REFERENCE.search(question), "file"
    if match is None:
        return None
    return kind, bool(match.group(2)), bool(_RECENT.search(match.group(0)))


def _join(text: str, piece: str, start: int, end: int) -> str:
    """Add the next chunk to the text gathered so far, without repeating their overlap.

    start is where the chunk begins in the page and end is where the gathered text
    stops, so start < end means the two overlap by end - start characters.
    """
    if start >= end:  # no overlap: the splitter trimmed white space between the two
        gap = start - end
        return text + ("\n\n" if gap >= 2 else "\n" if gap == 1 else "") + piece
    if start >= 0:
        expected = end - start
        if expected >= len(piece):
            return text  # already there in full
        if text.endswith(piece[:expected]):
            return text + piece[expected:]
    # Positions are missing or slightly off: look for the overlap in the text itself.
    smallest = 1 if start >= 0 else 20
    for size in range(min(len(text), len(piece)), smallest - 1, -1):
        if text.endswith(piece[:size]):
            return text + piece[size:]
    return text + "\n" + piece


def pages_of(chunks: list[dict]) -> list[dict]:
    """Rebuild a file's text, page by page, from its chunks in reading order.

    Returns one {"page", "text", "ocr", "ocr_confidence"} per page (a single entry
    for files without pages).
    """
    pages: list[dict] = []
    end = 0
    for chunk in chunks:
        metadata = chunk["metadata"]
        page = metadata.get("page")
        start = int(metadata.get("start_index", -1))
        piece = chunk["text"]
        if not pages or pages[-1]["page"] != page:
            pages.append(
                {
                    "page": page,
                    "text": piece,
                    "ocr": bool(metadata.get("ocr")),
                    "ocr_confidence": metadata.get("ocr_confidence"),
                }
            )
            end = max(start, 0) + len(piece)
            continue
        pages[-1]["text"] = _join(pages[-1]["text"], piece, start, end)
        end = max(end, start + len(piece)) if start >= 0 else end + len(piece)
    return pages
