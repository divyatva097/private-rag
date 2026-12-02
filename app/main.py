"""FastAPI backend. Start it with:  uvicorn app.main:app --host 127.0.0.1 --port 8000"""
import asyncio
import json
import math
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import ocr
from app.config import get_settings
from app.ingestion import SUPPORTED_EXTENSIONS
from app.llm import ollama_status
from app.rag_service import IndexNotReadyError, LLMError, RAGService
from app.schemas import IngestResponse, LoginRequest, QueryRequest, QueryResponse
from app.security import (
    SESSION_COOKIE,
    SecurityGuard,
    SecurityMiddleware,
    matches_type,
    safe_filename,
    verify_password,
)

STATIC_DIR = Path(__file__).parent / "static"
INLINE_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
    ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff", ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8",
}

settings = get_settings()
guard = SecurityGuard(settings)
rag: RAGService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the models and the FAISS index once, when the server starts."""
    global rag
    rag = RAGService(settings)
    try:
        # Bring the index in line with the data folder before the first question.
        result = await asyncio.to_thread(rag.ingest)
        if result["mode"] != "up_to_date":
            print(f"[rag] Index updated: {result['files_indexed']} file(s) read.")
        for line in result["skipped"]:
            print(f"[rag] Could not read {line}")
    except Exception as exc:  # a problem here should not stop the app from starting
        print(f"[rag] Could not check the data folder ({type(exc).__name__}: {exc}). Using the saved index.")
    print(f"[rag] Ready. {len(rag.store)} chunks indexed.")
    if not guard.passwords.exists():
        print("[rag] No password is set yet. Run: python set_password.py")
    yield


# The interactive /docs page is switched off because it loads its scripts from
# the internet. The app's own page at "/" works with no connection at all.
app = FastAPI(
    title="Private RAG Question Answering API",
    description="Ask questions about your own documents. Everything runs on this computer.",
    version="3.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
# Every request passes through the security middleware first (see app/security.py).
app.add_middleware(SecurityMiddleware, guard=guard)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def service() -> RAGService:
    if rag is None:
        raise HTTPException(status_code=503, detail="The service is still starting.")
    return rag


def sse(event: str, data) -> str:
    """One server-sent event."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ------------------------------------------------------------------- the page


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


# ------------------------------------------------------------------- sign-in


@app.get("/auth/status")
async def auth_status(request: Request) -> dict:
    session = guard.sessions.get(request.cookies.get(SESSION_COOKIE, ""))
    return {
        "password_set": guard.passwords.exists(),
        "authenticated": session is not None,
        "csrf_token": session.csrf_token if session else None,
    }


@app.post("/auth/login")
async def login(payload: LoginRequest):
    wait = guard.throttle.locked_for()
    if wait > 0:
        guard.audit.write("login_blocked")
        raise HTTPException(
            status_code=429,
            detail=f"Too many wrong passwords. Try again in {math.ceil(wait / 60)} minute(s).",
        )
    record = guard.passwords.load()
    if record is None:
        raise HTTPException(status_code=409, detail="No password is set yet. Run: python set_password.py")
    if not await asyncio.to_thread(verify_password, payload.password, record):
        guard.throttle.record_failure()
        guard.audit.write("login_failed")
        raise HTTPException(status_code=401, detail="Wrong password.")

    guard.throttle.record_success()
    token, session = guard.sessions.create()
    guard.audit.write("login_ok")
    response = JSONResponse({"authenticated": True, "csrf_token": session.csrf_token})
    # HttpOnly: page scripts cannot read it. SameSite=Strict: other sites cannot send it.
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=settings.session_max_hours * 3600,
        httponly=True,
        samesite="strict",
        path="/",
    )
    return response


@app.post("/auth/logout")
async def logout(request: Request):
    guard.sessions.revoke(request.cookies.get(SESSION_COOKIE, ""))
    guard.audit.write("logout")
    response = JSONResponse({"authenticated": False})
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


# ------------------------------------------------------------------- status


@app.get("/health")
async def health() -> dict:
    current = service()
    llm = await asyncio.to_thread(ollama_status, settings)
    reader = await asyncio.to_thread(ocr.status)
    return {
        "status": "ok",
        "indexed_chunks": len(current.store),
        "indexed_files": len(current.manifest.get("files", {})),
        "llm_model": settings.ollama_model,
        "llm_status": llm["status"],
        "llm_detail": llm["detail"],
        "ocr_status": reader["status"],
        "ocr_detail": reader["detail"],
        "ocr_min_confidence": settings.ocr_min_confidence,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model or "disabled",
    }


@app.get("/stats")
async def stats() -> dict:
    """Usage numbers: query count, average latency, cache hit rates."""
    return service().stats()


# ------------------------------------------------------------------- questions


@app.post("/query", response_model=QueryResponse)
async def query(payload: QueryRequest) -> dict:
    """Answer a question and return the finished result in one piece."""
    try:
        result = await service().answer(payload.question, payload.top_k, payload.use_cache)
    except IndexNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=f"The local model could not answer. {exc}") from exc
    guard.audit.write("query", cached=result["cached"], grounded=result["grounded"])
    return result


@app.post("/query/stream")
async def query_stream(payload: QueryRequest):
    """Answer a question as a live stream, so the page can show the text as it is written."""
    current = service()

    async def events():
        try:
            async for kind, data in current.answer_stream(payload.question, payload.top_k, payload.use_cache):
                if kind == "done":
                    guard.audit.write("query", cached=data["cached"], grounded=data["grounded"])
                yield sse(kind, data)
        except IndexNotReadyError as exc:
            yield sse("error", {"detail": str(exc)})
        except LLMError as exc:
            yield sse("error", {"detail": f"The local model could not answer. {exc}"})

    return StreamingResponse(events(), media_type="text/event-stream")


# ------------------------------------------------------------------- documents


@app.get("/documents")
async def documents() -> list[dict]:
    """Every document the app knows about, with chunk counts and OCR confidence."""
    return service().documents()


@app.get("/documents/file")
async def document_file(name: str):
    """The original file, so an answer can be checked against it."""
    try:
        path = service().document_path(name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No such document.") from None
    media_type = INLINE_TYPES.get(path.suffix.lower())
    return FileResponse(
        path,
        media_type=media_type or "application/octet-stream",
        filename=path.name,
        content_disposition_type="inline" if media_type else "attachment",
        headers={"Content-Security-Policy": "sandbox"},  # a stored file can never run scripts
    )


@app.post("/upload", response_model=IngestResponse)
async def upload(file: UploadFile = File(...)) -> dict:
    """Check one uploaded document, save it in the data folder and index it."""
    current = service()
    filename = safe_filename(file.filename or "")
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Allowed: {allowed}")

    limit = settings.max_upload_mb * 1024 * 1024
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=f"File is larger than {settings.max_upload_mb} MB.")
    if not content:
        raise HTTPException(status_code=400, detail="The file is empty.")
    if not matches_type(suffix, content[:1024]):
        raise HTTPException(status_code=400, detail="The file's content does not match its extension.")
    if suffix in ocr.IMAGE_EXTENSIONS and not ocr.is_valid_image(content):
        raise HTTPException(status_code=400, detail="The image is damaged or too large to read.")

    (settings.data_dir / filename).write_bytes(content)
    guard.audit.write("upload", file=filename, bytes=len(content))
    result = await asyncio.to_thread(current.ingest)
    return {**result, "file": filename}


@app.delete("/documents", response_model=IngestResponse)
async def delete_document(name: str) -> dict:
    """Delete a document from the data folder and from the index."""
    try:
        result = await asyncio.to_thread(service().delete_document, name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No such document.") from None
    guard.audit.write("delete", file=name)
    return result


@app.post("/ingest", response_model=IngestResponse)
async def ingest(force: bool = False) -> dict:
    """Index the files in the data folder. Use ?force=true to rebuild everything."""
    result = await asyncio.to_thread(service().ingest, force)
    guard.audit.write("ingest", mode=result["mode"])
    return result


@app.delete("/cache")
async def clear_cache() -> dict:
    """Empty the answer cache and the query-embedding cache."""
    current = service()
    current.answer_cache.clear()
    current.embedder.query_cache.clear()
    return {"status": "cleared"}
