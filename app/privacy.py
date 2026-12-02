"""Privacy guards: refuse any setup that could send data off this computer."""
from __future__ import annotations

from urllib.parse import urlparse

LOCAL_LLM_HOSTS = {"localhost", "127.0.0.1"}
LOCAL_CLIENTS = {"127.0.0.1", "::1"}


class PrivacyError(RuntimeError):
    """Raised when a setting would let questions or documents leave this computer."""


def assert_local_llm(base_url: str, model: str) -> None:
    """Allow only an Ollama server on this computer running a local model."""
    host = (urlparse(base_url).hostname or "").lower()
    if host not in LOCAL_LLM_HOSTS:
        raise PrivacyError(
            f"OLLAMA_BASE_URL points to '{host or base_url}', which is not this computer. "
            "Use http://127.0.0.1:11434 so that nothing leaves your machine."
        )
    tag = model.lower().rsplit(":", 1)[-1]
    if tag == "cloud" or tag.endswith("-cloud"):
        raise PrivacyError(
            f"'{model}' is an Ollama cloud model: it runs on Ollama's servers, not on this computer. "
            "Choose a local model such as llama3.2."
        )


def is_local_client(host: str | None) -> bool:
    """True when an API request comes from this computer."""
    return host in LOCAL_CLIENTS
