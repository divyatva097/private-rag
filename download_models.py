"""One-time setup: download the embedding and reranker models from Hugging Face.

This is the only script in the project that uses the internet. It downloads
public model files; it never uploads anything. After it has run once, every
other script works with the internet disconnected.

Usage:
    python download_models.py
"""
import os

# Lift the offline switch for this one run. It must happen before "app" is imported.
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from app.config import get_settings  # noqa: E402
from app.embeddings import EmbeddingService  # noqa: E402
from app.reranker import Reranker  # noqa: E402


def main() -> None:
    settings = get_settings()

    print(f"Downloading embedding model {settings.embedding_model} ...")
    embedder = EmbeddingService(settings.embedding_model, settings.embedding_device)
    print(f"  ready ({embedder.dimension} dimensions)")

    if settings.reranker_model:
        print(f"Downloading reranker model {settings.reranker_model} ...")
        Reranker(settings.reranker_model, settings.embedding_device)
        print("  ready")

    print("Done. The models are saved on this computer; the app now runs offline.")


if __name__ == "__main__":
    main()
