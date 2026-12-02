"""Request and response shapes for the API."""
from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=256)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_cache: bool = True


class Source(BaseModel):
    number: int
    source: str
    page: int | None = None
    score: float
    ocr: bool = False
    ocr_confidence: float | None = None
    named: bool = False
    text: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    mode: str = "search"
    grounded: bool
    warnings: list[str]
    sources: list[Source]
    cached: bool
    latency_ms: float
    retrieval_ms: float
    generation_ms: float


class IngestResponse(BaseModel):
    mode: str
    files_indexed: int
    chunks_added: int
    total_chunks: int
    skipped: list[str]
    low_confidence: list[str]
    seconds: float
    file: str | None = None
