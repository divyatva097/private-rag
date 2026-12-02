# Private RAG

An LLM-based retrieval-augmented generation (RAG) system that answers questions about your own documents and images, with citations. Everything runs on your own computer: the language model, the embeddings, the vector search and the OCR. Built with Python, FAISS, LangChain and FastAPI.

![The app answering a question, with the cited passages shown beside the answer](docs/screenshot.png)

## Highlights

- **Answers grounded in your documents.** Every answer cites the passages it came from, and those passages are shown beside it with the figures the answer uses highlighted.
- **Hybrid retrieval.** FAISS vector search and BM25 keyword search are merged with reciprocal rank fusion, then a cross-encoder reranks the candidates.
- **Three guards against hallucination.** Off-topic questions are refused before the model is called, the prompt limits the model to the retrieved context, and every number and citation in the answer is checked against the sources.
- **Images and scanned PDFs.** Text is read with Tesseract OCR. Each image gets a confidence score, and an answer that relies on a poorly read image is flagged.
- **Questions about one file.** "Show the text of invoice.png" returns the file's text exactly as it was read, without the model in between. "Summarize report.pdf" is answered from that file alone.
- **Streaming web interface.** Answers appear as they are written. Citations are clickable, and the original image is shown next to the text read from it. Light and dark themes.
- **Hardened backend.** Password sign-in, expiring sessions, CSRF protection, Host and Origin checks, login lockout, rate limiting, upload validation, a strict content security policy and an audit log.
- **Private by design.** No cloud API and no telemetry. After a one-time model download the app works with the internet switched off.
- **Measurable.** Scripts report answer accuracy, retrieval hit rate, mean reciprocal rank and latency, and run a concurrent load test.

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        direction LR
        A[Documents and images] --> B[Text extraction and OCR]
        B --> C[Chunking]
        C --> D[Local embeddings]
        D --> E[(FAISS and BM25 index)]
    end
    subgraph Answering
        direction LR
        Q[Question] --> F[Hybrid search]
        F --> G[Reranker]
        G --> H[Local LLM]
        H --> I[Answer check]
        I --> J[Answer with citations]
    end
    E --> F
```

| Stage | What happens | Code |
| --- | --- | --- |
| Ingestion | PDF, Word, text and Markdown files are read; images and scanned PDF pages go through OCR | `app/ingestion.py`, `app/ocr.py` |
| Chunking and embedding | Text is split into overlapping chunks and embedded with a local sentence-transformers model | `app/ingestion.py`, `app/embeddings.py` |
| Retrieval | FAISS (cosine similarity) and BM25 each propose chunks; the two rankings are fused | `app/vector_store.py`, `app/keyword_index.py` |
| Reranking | A cross-encoder scores each candidate against the question and keeps the best few | `app/reranker.py` |
| Generation | A LangChain chain (prompt, local model, output parser) streams an answer that must cite its context | `app/llm.py`, `app/rag_service.py` |
| Verification | Numbers and citations in the answer are checked against the sources; low-confidence OCR is flagged | `app/verification.py` |
| File questions | A question that names a file, or says "the uploaded image", is answered from that file only | `app/scope.py` |
| Caching | Repeated questions and repeated query embeddings are served from memory | `app/cache.py` |
| API and security | Async FastAPI endpoints behind a deny-by-default security middleware | `app/main.py`, `app/security.py` |

Indexing is incremental: adding, changing or deleting one file re-indexes only that file, and the server brings the index in line with the `data` folder each time it starts.

## Tech stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.10 to 3.13 |
| LLM | A local model served by [Ollama](https://ollama.com) (default `llama3.2`), through `langchain-ollama` |
| Orchestration | LangChain (`langchain-core`, `langchain-text-splitters`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, through `langchain-huggingface` |
| Vector search | FAISS (`faiss-cpu`, exact inner-product index) |
| Keyword search | BM25, implemented in this project |
| Reranking | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| OCR | Tesseract, through `pytesseract` and Pillow |
| Document parsing | `pypdf`, `python-docx` |
| API | FastAPI and Uvicorn, with server-sent events for streaming |
| Front end | HTML, CSS and JavaScript, with no framework and no build step |
| Security | scrypt password hashing, sessions and CSRF tokens, using the Python standard library |

## Project structure

```text
.
├── app/
│   ├── __init__.py         loads .env and the privacy switches
│   ├── config.py           all settings in one place
│   ├── privacy.py          guards that keep everything local
│   ├── security.py         passwords, sessions, CSRF, request checks
│   ├── ocr.py              reads text from images
│   ├── ingestion.py        reads files, splits them into chunks
│   ├── embeddings.py       text to vectors
│   ├── keyword_index.py    BM25 keyword search
│   ├── vector_store.py     FAISS index and hybrid search
│   ├── reranker.py         re-orders the candidates
│   ├── verification.py     checks an answer against its sources
│   ├── llm.py              prompt, local model, LangChain chain
│   ├── scope.py            questions about one file
│   ├── rag_service.py      the full pipeline
│   ├── cache.py            in-memory cache
│   ├── schemas.py          API request and response shapes
│   ├── main.py             FastAPI app
│   └── static/             the web interface
├── data/                   documents and images to index (three sample files included)
├── eval/eval_set.json      evaluation questions
├── download_models.py      one-time download of the two local models
├── set_password.py         set or change the sign-in password
├── ingest.py               index the data folder from the terminal
├── ask.py                  ask one question from the terminal
├── evaluate.py             accuracy, retrieval and latency metrics
├── load_test.py            concurrent requests against the running API
├── requirements.txt
└── .env.example            settings template
```

## Getting started

### 1. Prerequisites

- Python 3.10 to 3.13.
- [Ollama](https://ollama.com), with a model downloaded: `ollama pull llama3.2`. The default model suits a computer with 8 GB of RAM; larger models answer better and need more.
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract), needed only for images and scanned PDFs.
  - Windows: `winget install -e --id UB-Mannheim.TesseractOCR`
  - macOS: `brew install tesseract`
  - Ubuntu or Debian: `sudo apt install tesseract-ocr`

### 2. Install

Clone or download this repository and open a terminal in its folder.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 3. One-time setup

```bash
python download_models.py   # downloads the embedding and reranking models (about 180 MB)
python set_password.py      # sets the sign-in password (at least 10 characters)
```

`download_models.py` is the only script that uses the internet. It downloads public model files and uploads nothing.

### 4. Run

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Wait for `[rag] Ready.`, open <http://127.0.0.1:8000> and sign in. The `data` folder already holds three sample documents about a fictional company, so you can ask a question straight away.

## Using the app

- Drop PDF, Word, text or image files onto **Add documents or images**. The line under the box says what was read from each file.
- Ask a question about the content, for example: `How many days of paid annual leave does a full-time employee get?`
- Read a file exactly as it was indexed: `Show the text of invoice.png`, or `Read the uploaded image`.
- Ask about one file only: `Summarize report.pdf`, or `What is the total in invoice.png?`
- Select a citation number to see its passage. For an image, the original picture is shown under the text that was read from it.

Under each answer, **Checked against the sources** means its numbers and citations were found in the cited passages, and **Check this answer** means something was not, with the reason listed.

The same pipeline is available from the terminal:

```bash
python ingest.py                                         # index the data folder
python ask.py "What is the minimum password length?"     # ask one question
```

## API

All endpoints are served on `127.0.0.1` only.

| Method and path | Sign-in | Purpose |
| --- | --- | --- |
| `GET /` | No | The web interface |
| `GET /auth/status` | No | Whether a password is set and whether the caller is signed in |
| `POST /auth/login` | No | Checks the password, sets the session cookie, returns the CSRF token |
| `POST /auth/logout` | Yes | Ends the session |
| `GET /health` | Yes | Status of the model, OCR and the index |
| `GET /stats` | Yes | Query count, average latency, cache hit rates |
| `POST /query` | Yes | Answers a question and returns the result as JSON |
| `POST /query/stream` | Yes | Answers a question as a stream of server-sent events |
| `GET /documents` | Yes | Lists the indexed files, with passage counts and OCR confidence |
| `GET /documents/file?name=...` | Yes | Returns an original file |
| `POST /upload` | Yes | Validates one file, saves it and indexes it |
| `DELETE /documents?name=...` | Yes | Deletes a file and removes it from the index |
| `POST /ingest` | Yes | Indexes the `data` folder; `?force=true` rebuilds everything |
| `DELETE /cache` | Yes | Empties the caches |

After sign-in, every `POST` and `DELETE` must carry the CSRF token in an `X-CSRF-Token` header. `load_test.py` is a working example of a client that signs in, keeps the cookie and sends the token. The interactive `/docs` page is switched off because it loads scripts from the internet.

## Configuration

Settings live in `.env`; `.env.example` lists them all with their defaults. The file holds no secrets. The most useful ones:

| Setting | Default | Meaning |
| --- | --- | --- |
| `OLLAMA_MODEL` | `llama3.2` | The local model that writes the answers |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `800`, `120` | Chunk length and overlap, in characters |
| `FETCH_K`, `TOP_K` | `20`, `4` | Candidates collected by the hybrid search, and chunks kept after reranking |
| `MIN_SCORE` | `0.2` | Lowest cosine similarity at which the model is asked at all |
| `OCR_LANGUAGES` | `eng` | Tesseract languages, joined with `+` (for example `eng+hin`) |
| `OCR_MIN_CONFIDENCE` | `60` | Below this OCR confidence, an image is flagged |
| `SESSION_IDLE_MINUTES` | `30` | A session ends after this long without activity |
| `RATE_LIMIT_PER_MINUTE` | `60` | Questions allowed per minute |
| `MAX_UPLOAD_MB` | `20` | Largest upload accepted |

## Evaluation

```bash
python evaluate.py --retrieval-only   # retrieval metrics only; does not need the LLM
python evaluate.py                    # full run with the local LLM
python load_test.py                   # concurrent requests against the running server
```

`evaluate.py` reports retrieval hit rate at k, mean reciprocal rank, answer accuracy, keyword accuracy, semantic similarity, the share of answers that pass the automatic checks, and latency (mean, median and 95th percentile), and saves the details to `eval/results.json`. `load_test.py` reports success count, cache hits, response times and throughput.

The repository ships a ten-question set for the sample documents in `eval/eval_set.json`. Results depend on the documents, the questions and the local model, so no benchmark figures are claimed here. To measure what matters to you, add questions about your own documents to that file.

## Security

The app is reachable only from the computer it runs on, and every request passes through a deny-by-default middleware (`app/security.py`).

- **Local only.** The server listens on `127.0.0.1`, refuses callers from other machines and checks the `Host` header, which blocks DNS rebinding.
- **Sign-in.** One password, stored as a salted scrypt hash with the parameters in the [OWASP Password Storage Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html).
- **Sessions.** A random token in an `HttpOnly`, `SameSite=Strict` cookie. Sessions are kept in memory and expire after 30 idle minutes or 12 hours.
- **Cross-site protection.** Requests that change data must come from the app's own page and carry a CSRF token.
- **Abuse limits.** Sign-in locks after five wrong passwords, and questions are rate limited.
- **Uploads.** File names are sanitised, the type is confirmed from the file's content, images are decoded before they are accepted, and size is capped.
- **Browser hardening.** A content security policy allows scripts, styles and images from the app only, and all document text is inserted as text, never as HTML.
- **Prompt injection.** The model is told that document text is reference material, not instructions. This reduces the risk and does not remove it.
- **Audit log.** Sign-ins, uploads, deletions and blocked requests are recorded, without the text of any question or document.

## Privacy

- The only LLM client is Ollama, and the app refuses to start unless Ollama's address is `127.0.0.1` or `localhost`. Ollama cloud models are refused.
- Hugging Face libraries run in offline mode, and their telemetry and LangChain tracing are switched off.
- OCR runs on the computer, so images are never sent to an online service.
- The web interface loads nothing from outside the app.

For the strictest setup, also put Ollama in its local-only mode, described in the [Ollama FAQ](https://docs.ollama.com/faq).

What the app cannot control: cloud-sync or backup tools that copy the project folder, other people or software with access to the computer, and files at rest, which are not encrypted by the app. Disk encryption (BitLocker, FileVault) covers the last point.

## Limitations

- **Accuracy is not guaranteed.** It depends on the documents, the questions and the size of the local model. The automatic checks catch unsupported numbers and citations; they do not prove an answer correct.
- **OCR can misread.** Blurred, angled or low-light photos, small print and complex tables cause errors, and handwriting is not supported. The confidence score and the original image are shown so that results can be checked.
- **Single user.** There is one password and no separate accounts or roles.
- **Not for network exposure.** The app uses plain HTTP on the loopback address. Serving other people or other computers would need HTTPS, user accounts and a security review.
- **Scale.** The FAISS index is exact, which suits tens of thousands of chunks rather than millions.

## License

Released under the MIT License. See [LICENSE](LICENSE).
