"""Document ingestion: find files, read their text (with OCR for images), split it into chunks."""
from __future__ import annotations

import hashlib
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app import ocr

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"} | ocr.IMAGE_EXTENSIONS
MIN_PAGE_TEXT = 20  # a PDF page with less text than this is treated as a scan


def list_source_files(data_dir: Path) -> list[Path]:
    """Every supported file inside data_dir, including sub-folders."""
    return sorted(
        path
        for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def file_sha256(path: Path) -> str:
    """Fingerprint of a file, used to detect new and changed documents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in ocr.IMAGE_EXTENSIONS:
        return "image"
    return {".pdf": "pdf", ".docx": "word"}.get(suffix, "text")


def _ocr_pdf_page(page, languages: str) -> tuple[str, float]:
    """Read a scanned PDF page by running OCR on the images embedded in it."""
    try:
        images = list(page.images)
    except Exception:
        return "", 0.0
    texts, confidences = [], []
    for embedded in images:
        try:
            text, confidence = ocr.read_image_bytes(embedded.data, languages)
        except Exception:
            continue
        if text:
            texts.append(text)
            confidences.append(confidence)
    if not texts:
        return "", 0.0
    return "\n\n".join(texts), sum(confidences) / len(confidences)


def load_file(
    path: Path, source_name: str | None = None, ocr_languages: str = "eng"
) -> list[Document]:
    """Read one file into LangChain Documents (one per PDF page, else one per file).

    Text that came from OCR is marked in the metadata with its confidence, so
    answers built on it can be flagged for checking.
    """
    source = source_name or path.name
    suffix = path.suffix.lower()

    if suffix in ocr.IMAGE_EXTENSIONS:
        text, confidence = ocr.read_image_file(path, ocr_languages)
        metadata = {"source": source, "ocr": True, "ocr_confidence": round(confidence, 1)}
        return [Document(page_content=text, metadata=metadata)] if text else []

    if suffix == ".pdf":
        documents = []
        reader = PdfReader(str(path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            metadata = {"source": source, "page": page_number}
            if len(text) < MIN_PAGE_TEXT:
                scanned_text, confidence = _ocr_pdf_page(page, ocr_languages)
                if scanned_text:
                    text = scanned_text
                    metadata.update({"ocr": True, "ocr_confidence": round(confidence, 1)})
            if text:
                documents.append(Document(page_content=text, metadata=metadata))
        return documents

    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
    elif suffix == ".docx":
        text = "\n".join(paragraph.text for paragraph in DocxDocument(str(path)).paragraphs)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    text = text.strip()
    return [Document(page_content=text, metadata={"source": source})] if text else []


def split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split documents into overlapping chunks small enough to embed and retrieve."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    return [chunk for chunk in chunks if chunk.page_content.strip()]
