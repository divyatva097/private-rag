"""Index every document in the data folder.

Usage:
    python ingest.py            # index new files only
    python ingest.py --force    # rebuild the whole index
"""
import argparse

from app.config import get_settings
from app.rag_service import RAGService


def main() -> None:
    parser = argparse.ArgumentParser(description="Index the documents in the data folder.")
    parser.add_argument("--force", action="store_true", help="rebuild the whole index")
    args = parser.parse_args()

    settings = get_settings()
    print("Loading the local models ...")
    service = RAGService(settings)

    print(f"Indexing documents in {settings.data_dir} ...")
    result = service.ingest(force=args.force)
    for key, value in result.items():
        print(f"  {key}: {value}")

    for name in result["low_confidence"]:
        print(f"  Note: the text read from {name} has low OCR confidence. Check answers that cite it.")
    if result["total_chunks"] == 0:
        print("No text was indexed. Put documents or images in the data folder.")


if __name__ == "__main__":
    main()
