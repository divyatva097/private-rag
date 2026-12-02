"""The RAG pipeline: ingest documents, retrieve relevant chunks, generate grounded answers."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

from app import ocr, scope
from app.cache import TTLCache
from app.config import Settings
from app.embeddings import EmbeddingService
from app.ingestion import file_kind, file_sha256, list_source_files, load_file, split_documents
from app.llm import NO_ANSWER, build_chain, clean_answer, format_context, ollama_status, visible_text
from app.privacy import assert_local_llm
from app.reranker import Reranker
from app.vector_store import FaissVectorStore
from app.verification import check_answer, cited_sources

MANIFEST_FILE = "manifest.json"
MAX_READ_CHARS = 20_000  # the longest text shown in one "show me the text" answer
MAX_READ_PAGES = 40
FULL_FILE_CHARS = 6_000  # a named file up to this size is given to the LLM whole


class IndexNotReadyError(RuntimeError):
    """Raised when a question arrives before any document has been indexed."""


class LLMError(RuntimeError):
    """Raised when the local model cannot answer (Ollama stopped, model missing)."""


class RAGService:
    """Owns the embedding model, the reranker, the FAISS index, the caches and the LLM chain."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        assert_local_llm(settings.ollama_base_url, settings.ollama_model)  # privacy guard
        ocr.configure(settings.tesseract_cmd)
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.storage_dir.mkdir(parents=True, exist_ok=True)

        self.embedder = EmbeddingService(settings.embedding_model, settings.embedding_device)
        self.reranker = (
            Reranker(settings.reranker_model, settings.embedding_device)
            if settings.reranker_model
            else None
        )
        self.manifest = self._load_manifest()
        self.store = self._load_store()
        self.answer_cache = TTLCache(settings.cache_max_items, settings.cache_ttl_seconds)

        self._chain = None  # built on first use, so ingestion works while Ollama is stopped
        self._ingest_lock = threading.Lock()
        self._llm_slots = asyncio.Semaphore(settings.max_concurrent_llm_calls)
        self._metrics_lock = threading.Lock()
        self._metrics = {"queries": 0, "cache_hits": 0, "with_warnings": 0, "total_latency_ms": 0.0}

    # ------------------------------------------------------------------ storage

    def _load_manifest(self) -> dict:
        path = self.settings.storage_dir / MANIFEST_FILE
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {}

    def _load_store(self) -> FaissVectorStore:
        folder = self.settings.storage_dir
        same_model = self.manifest.get("embedding_model") == self.settings.embedding_model
        if same_model and FaissVectorStore.exists(folder):
            try:
                return FaissVectorStore.load(folder)
            except Exception as exc:  # a damaged index should not stop the app
                print(f"[rag] Could not load the saved index ({exc}). Starting empty.")
        self.manifest = {}
        return FaissVectorStore(self.embedder.dimension)

    # ---------------------------------------------------------------- ingestion

    def ingest(self, force: bool = False) -> dict:
        """Bring the index in line with the data folder.

        New files are added, changed files are replaced and deleted files are
        removed, without touching the rest. The whole index is rebuilt only when
        asked to (force) or when the chunking, embedding or OCR settings changed.
        """
        started = time.perf_counter()
        settings = self.settings

        with self._ingest_lock:
            files = list_source_files(settings.data_dir)
            current = {
                path.relative_to(settings.data_dir).as_posix(): file_sha256(path) for path in files
            }
            previous = self.manifest.get("files", {})
            full_rebuild = force or self._index_out_of_step() or any(
                self.manifest.get(key) != value
                for key, value in (
                    ("embedding_model", settings.embedding_model),
                    ("chunk_size", settings.chunk_size),
                    ("chunk_overlap", settings.chunk_overlap),
                    ("ocr_languages", settings.ocr_languages),
                )
            )

            if full_rebuild:
                store = FaissVectorStore(self.embedder.dimension)
                details: dict[str, dict] = {}
                to_index = list(current)
            else:
                store = self.store
                stale = {name for name, digest in previous.items() if current.get(name) != digest}
                to_index = [name for name in current if name not in previous or name in stale]
                if not stale and not to_index:
                    return {
                        "mode": "up_to_date",
                        "files_indexed": 0,
                        "chunks_added": 0,
                        "total_chunks": len(self.store),
                        "skipped": [],
                        "low_confidence": [],
                        "seconds": round(time.perf_counter() - started, 3),
                    }
                store.remove_sources(stale)
                details = {
                    name: info
                    for name, info in self.manifest.get("details", {}).items()
                    if name in current and name not in stale
                }

            chunks, skipped = [], {}
            for name in to_index:
                path = settings.data_dir / name
                try:
                    documents = load_file(path, source_name=name, ocr_languages=settings.ocr_languages)
                except Exception as exc:  # one unreadable file should not stop the rest
                    skipped[name] = ocr.explain(exc)
                    continue
                file_chunks = split_documents(documents, settings.chunk_size, settings.chunk_overlap)
                chunks.extend(file_chunks)
                confidences = [
                    document.metadata["ocr_confidence"]
                    for document in documents
                    if document.metadata.get("ocr")
                ]
                details[name] = {
                    "kind": file_kind(path),
                    "size": path.stat().st_size,
                    "chunks": len(file_chunks),
                    "ocr": bool(confidences),
                    "ocr_confidence": round(sum(confidences) / len(confidences), 1) if confidences else None,
                }

            if chunks:
                vectors = self.embedder.embed_documents([chunk.page_content for chunk in chunks])
                store.add(
                    vectors,
                    [{"text": chunk.page_content, "metadata": dict(chunk.metadata)} for chunk in chunks],
                )

            store.save(settings.storage_dir)
            self.store = store
            self.manifest = {
                "embedding_model": settings.embedding_model,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "ocr_languages": settings.ocr_languages,
                "files": {name: current[name] for name in details},  # unreadable files are retried next time
                "details": details,
                "skipped": skipped,
                "version": self.manifest.get("version", 0) + 1,
            }
            (settings.storage_dir / MANIFEST_FILE).write_text(
                json.dumps(self.manifest, indent=2), encoding="utf-8"
            )
            self.answer_cache.clear()  # cached answers may be out of date now

            return {
                "mode": "full_rebuild" if full_rebuild else "incremental",
                "files_indexed": len(to_index) - len(skipped),
                "chunks_added": len(chunks),
                "total_chunks": len(store),
                "skipped": [f"{name}: {reason}" for name, reason in skipped.items()],
                "low_confidence": sorted(
                    name
                    for name in to_index
                    if name in details
                    and details[name]["ocr"]
                    and details[name]["ocr_confidence"] < settings.ocr_min_confidence
                ),
                "seconds": round(time.perf_counter() - started, 3),
            }

    def _index_out_of_step(self) -> bool:
        """True when the saved index and the saved file list disagree, for example
        after an upgrade from an older version. Everything is then indexed again."""
        details = self.manifest.get("details", {})
        expected = {name for name, info in details.items() if info.get("chunks")}
        return self.store.sources() != expected

    # ---------------------------------------------------------------- documents

    def documents(self) -> list[dict]:
        """Every file the app knows about: indexed ones first, then unreadable ones."""
        details = dict(self.manifest.get("details", {}))
        for name in self.store.sources() - set(details):
            # Indexed but missing from the saved list. The next ingest repairs this;
            # until then the file is still shown, described from the index itself.
            chunks = self.store.chunks_from({name})
            read = [c["metadata"]["ocr_confidence"] for c in chunks if c["metadata"].get("ocr_confidence") is not None]
            details[name] = {
                "kind": file_kind(Path(name)),
                "size": None,
                "chunks": len(chunks),
                "ocr": bool(read),
                "ocr_confidence": round(sum(read) / len(read), 1) if read else None,
            }
        listed = [{"name": name, "indexed": True, **details[name]} for name in sorted(details)]
        listed += [
            {"name": name, "indexed": False, "error": reason}
            for name, reason in sorted(self.manifest.get("skipped", {}).items())
        ]
        return listed

    def document_path(self, name: str) -> Path:
        """The file behind a listed document. Refuses anything outside the data folder."""
        root = self.settings.data_dir.resolve()
        path = (root / name).resolve()
        known = name in self.manifest.get("details", {}) or name in self.manifest.get("skipped", {})
        if not known or root not in path.parents or not path.is_file():
            raise FileNotFoundError(name)
        return path

    def delete_document(self, name: str) -> dict:
        """Delete a file from the data folder and remove its chunks from the index."""
        self.document_path(name).unlink()
        return self.ingest()

    # ------------------------------------------------------ questions about files

    def _known_files(self) -> list[str]:
        """Every file the app has read, by name."""
        return sorted(set(self.manifest.get("details", {})) | self.store.sources())

    def _newest_first(self, names: list[str]) -> list[str]:
        def modified(name: str) -> float:
            try:
                return (self.settings.data_dir / name).stat().st_mtime
            except OSError:
                return 0.0

        return sorted(names, key=modified, reverse=True)

    def _target_files(self, question: str) -> tuple[list[str], tuple | None, str]:
        """The indexed files a question is about.

        Returns the files, the unnamed reference that was found (if any, such as
        "the uploaded image"), and a note for the reader when a choice was made.
        """
        known = self._known_files()
        named = scope.named_files(question, known)
        if named:
            return named, None, ""
        pointer = scope.pointed_at(question)
        if pointer is None:
            return [], None, ""
        kind, plural, recent = pointer
        pool = self._newest_first(
            [name for name in known if kind == "file" or file_kind(Path(name)) == "image"]
        )
        if plural or len(pool) <= 1:
            return pool, pointer, ""
        if kind == "image":
            note = f"There are {len(pool)} images in the index. This is the newest one. To read another, name it."
            return pool[:1], pointer, note
        if recent:  # "the uploaded document": the newest file
            return pool[:1], pointer, ""
        return [], pointer, ""  # "the document", with several to choose from: not clear enough

    def _which_file(self, pointer: tuple) -> str:
        """The reply when a question asks for a file's text but does not say which file."""
        names = self._known_files()
        if pointer[0] == "image" and not any(file_kind(Path(name)) == "image" for name in names):
            return "There is no image in the index yet. Add one under Documents, then ask again."
        listed = ", ".join(names[:10]) + (" and more" if len(names) > 10 else "")
        return f"Tell me which file to read. You have: {listed}. For example: Show the text of {names[0]}"

    def _read_files(self, names: list[str], note: str = "") -> tuple[str, list[dict]]:
        """The text of the given files, put back together from the index. No LLM is involved,
        so the reader gets exactly what was read from each file."""
        blocks, sources, used = [], [], 0
        cut = len(names) > scope.MAX_FILES
        for name in names[: scope.MAX_FILES]:
            pages = scope.pages_of(self.store.chunks_from({name}))
            if not pages:
                blocks.append(f"{name}: no readable text was found in this file.")
                continue
            for page in pages:
                room = MAX_READ_CHARS - used
                if room <= 0 or len(sources) >= MAX_READ_PAGES:
                    cut = True
                    break
                shown = page["text"][:room]
                cut = cut or len(shown) < len(page["text"])
                used += len(shown)
                number = len(sources) + 1
                label = name + (f", page {page['page']}" if page["page"] else "")
                if page["ocr"] and page["ocr_confidence"] is not None:
                    label += f" (read from the image, {page['ocr_confidence']:.0f}% confidence)"
                blocks.append(f"{label} [{number}]\n\n{shown}")
                sources.append(
                    {
                        "number": number,
                        "source": name,
                        "page": page["page"],
                        "score": 1.0,
                        "ocr": page["ocr"],
                        "ocr_confidence": page["ocr_confidence"],
                        "named": True,
                        "text": shown,
                    }
                )
        if cut:
            blocks.append(
                "Only the first part is shown. Open the file from the Documents list to read "
                "the rest, or name one file at a time."
            )
        if note:
            blocks.append(note)
        return "\n\n".join(blocks), sources

    # ---------------------------------------------------------------- retrieval

    def _retrieve(
        self, question: str, top_k: int, targets: list[str] | None = None
    ) -> tuple[list[dict], float]:
        """Find the chunks for a question. Also returns the best cosine similarity found.

        Normally: hybrid search over everything, then reranking. When the question is
        about particular files, only their chunks are used; a small file is returned
        whole and in reading order, so the LLM sees all of it.
        """
        query_vector = self.embedder.embed_query(question)
        if targets:
            candidates = self.store.chunks_from(set(targets), query_vector)
            best_similarity = max((item["score"] for item in candidates), default=0.0)
            if sum(len(item["text"]) for item in candidates) <= FULL_FILE_CHARS:
                return candidates, best_similarity
            candidates = sorted(candidates, key=lambda item: -item["score"])[: self.settings.fetch_k]
        else:
            candidates = self.store.hybrid_search(question, query_vector, self.settings.fetch_k)
            best_similarity = max((item["score"] for item in candidates), default=0.0)
        if self.reranker is not None:
            return self.reranker.rerank(question, candidates, top_k), best_similarity
        return candidates[:top_k], best_similarity

    def retrieve(self, question: str, top_k: int | None = None) -> list[dict]:
        """The chunks that would be given to the LLM for this question, best first."""
        targets = self._target_files(question)[0]
        return self._retrieve(question, top_k or self.settings.top_k, targets)[0]

    # --------------------------------------------------------------- generation

    @property
    def chain(self):
        if self._chain is None:
            self._chain = build_chain(self.settings)
        return self._chain

    async def answer_stream(self, question: str, top_k: int | None = None, use_cache: bool = True):
        """Answer one question as a stream of events.

        Yields ("sources", list), then ("token", text) pieces as the model writes,
        then ("done", result) with the checked, final answer. Safe to run many at once.

        The result's "mode" says how the answer was made: "search" (the normal path),
        "file" (the question named a file, so only that file was used) or "text"
        (the question asked for a file's text, which is returned without the LLM).
        """
        started = time.perf_counter()
        question = question.strip()
        top_k = top_k or self.settings.top_k
        cache_key = (" ".join(question.lower().split()), top_k, self.manifest.get("version", 0))

        if use_cache:
            cached = self.answer_cache.get(cache_key)
            if cached is not None:
                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                self._record(latency_ms, cache_hit=True, warned=bool(cached["warnings"]))
                yield "sources", cached["sources"]
                yield "token", cached["answer"]
                yield "done", {**cached, "cached": True, "latency_ms": latency_ms}
                return

        if len(self.store) == 0:
            if self.manifest.get("details"):
                raise IndexNotReadyError("No readable text was found in your files, so there is nothing to search yet.")
            raise IndexNotReadyError("No documents are indexed yet. Add a document first.")

        retrieval_started = time.perf_counter()
        generation_ms = 0.0
        results: list[dict] = []
        answer_text = None  # stays None when the LLM has to write the answer
        targets, pointer, note = self._target_files(question)
        asks_for_text = scope.wants_text(question)

        if targets and asks_for_text:
            # "Show the text of invoice.png": hand back what was read, with no LLM in between.
            mode = "text"
            answer_text, sources = self._read_files(targets, note)
        elif asks_for_text and pointer is not None:
            mode = "text"
            answer_text, sources = self._which_file(pointer), []
        else:
            # Embedding, search and reranking are CPU work, so they run in a worker
            # thread and the event loop stays free to accept other requests.
            mode = "file" if targets else "search"
            results, best_similarity = await asyncio.to_thread(self._retrieve, question, top_k, targets)
            if targets and not results:
                answer_text = "No readable text was found in " + ", ".join(targets) + "."
            elif not targets and (not results or best_similarity < self.settings.min_score):
                # Hallucination guard 1: nothing in the documents is close to this
                # question, so answer "I don't know" without calling the LLM at all.
                # A question that names a file skips this test: the file is the topic.
                results = []
                answer_text = NO_ANSWER
            sources = [
                {
                    "number": number,
                    "source": str(item["metadata"].get("source", "unknown")),
                    "page": item["metadata"].get("page"),
                    "score": round(item["score"], 4),
                    "ocr": bool(item["metadata"].get("ocr")),
                    "ocr_confidence": item["metadata"].get("ocr_confidence"),
                    "named": bool(targets),
                    "text": item["text"],
                }
                for number, item in enumerate(results, start=1)
            ]
        retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
        yield "sources", sources

        if answer_text is not None:
            yield "token", answer_text
        else:
            # Hallucination guard 2: the prompt only allows facts from the context.
            generation_started = time.perf_counter()
            chain = self.chain
            raw_answer, shown = "", ""
            try:
                async with self._llm_slots:  # limit simultaneous LLM calls
                    async for piece in chain.astream(
                        {"context": format_context(results), "question": question}
                    ):
                        raw_answer += piece
                        visible = visible_text(raw_answer)
                        if len(visible) > len(shown) and visible.startswith(shown):
                            yield "token", visible[len(shown):]
                            shown = visible
            except Exception as exc:
                status = await asyncio.to_thread(ollama_status, self.settings)
                detail = status["detail"] if status["status"] != "ok" else f"{type(exc).__name__}: {exc}"
                raise LLMError(detail) from exc
            answer_text = clean_answer(raw_answer) or NO_ANSWER
            generation_ms = round((time.perf_counter() - generation_started) * 1000, 2)

        if mode == "text":
            # The text was copied from the index, so there is nothing to check against it.
            warnings, cited = [], {source["number"] for source in sources}
        else:
            # Hallucination guard 3: check the answer's numbers and citations against the sources.
            warnings = check_answer(answer_text, question, [item["text"] for item in results])
            cited = cited_sources(answer_text)
        for source in sources:
            confidence = source["ocr_confidence"]
            if (
                source["ocr"]
                and source["number"] in cited
                and confidence is not None
                and confidence < self.settings.ocr_min_confidence
            ):
                warnings.append(
                    f"Source [{source['number']}] was read from an image with low confidence "
                    f"({confidence:.0f}%). Check it against the original."
                )

        payload = {
            "question": question,
            "answer": answer_text,
            "mode": mode,
            "grounded": not warnings,
            "warnings": warnings,
            "sources": sources,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
        }
        self.answer_cache.set(cache_key, payload)

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        self._record(latency_ms, cache_hit=False, warned=bool(warnings))
        yield "done", {**payload, "cached": False, "latency_ms": latency_ms}

    async def answer(self, question: str, top_k: int | None = None, use_cache: bool = True) -> dict:
        """Answer one question and return the final result (no streaming)."""
        result: dict = {}
        async for kind, data in self.answer_stream(question, top_k, use_cache):
            if kind == "done":
                result = data
        return result

    # ------------------------------------------------------------------ metrics

    def _record(self, latency_ms: float, cache_hit: bool, warned: bool) -> None:
        with self._metrics_lock:
            self._metrics["queries"] += 1
            self._metrics["cache_hits"] += int(cache_hit)
            self._metrics["with_warnings"] += int(warned)
            self._metrics["total_latency_ms"] += latency_ms

    def stats(self) -> dict:
        with self._metrics_lock:
            metrics = dict(self._metrics)
        queries = metrics["queries"]
        return {
            "indexed_files": len(self.manifest.get("files", {})),
            "indexed_chunks": len(self.store),
            "index_version": self.manifest.get("version", 0),
            "queries": queries,
            "answer_cache_hits": metrics["cache_hits"],
            "answers_with_warnings": metrics["with_warnings"],
            "average_latency_ms": round(metrics["total_latency_ms"] / queries, 2) if queries else 0.0,
            "answer_cache": self.answer_cache.stats(),
            "query_embedding_cache": self.embedder.query_cache.stats(),
        }
