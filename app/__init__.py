"""RAG application package (private, local-only).

This file runs before any other module in the package. It loads the .env file
and sets the switches that keep every library offline and silent. They must be
in place before PyTorch, FAISS and the Hugging Face libraries are imported.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# ---- Privacy switches ---------------------------------------------------
# Hugging Face libraries may only read models already saved on this computer.
# download_models.py is the one script that lifts this, once, during setup.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# No usage statistics, and no LangChain tracing even if it is enabled elsewhere.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

# Requests to Ollama on this computer must never be routed through a proxy.
for _name in ("NO_PROXY", "no_proxy"):
    _hosts = [host for host in os.environ.get(_name, "").split(",") if host]
    for _local in ("localhost", "127.0.0.1"):
        if _local not in _hosts:
            _hosts.append(_local)
    os.environ[_name] = ",".join(_hosts)

# ---- Stability switches -------------------------------------------------
# Silences a tokenizer warning and avoids a known OpenMP clash between
# PyTorch and FAISS on Windows and macOS.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Never crash while printing an answer that contains a character the
# terminal cannot display (common on Windows).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")
