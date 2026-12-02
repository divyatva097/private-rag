"""Ask one question from the terminal, without starting the API.

Usage:
    python ask.py "How many days of annual leave do employees get?"
"""
import asyncio
import sys

from app.config import get_settings
from app.rag_service import LLMError, RAGService


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('Usage: python ask.py "your question"')
        raise SystemExit(1)

    service = RAGService(get_settings())
    try:
        result = asyncio.run(service.answer(question))
    except LLMError as exc:
        raise SystemExit(f"The local model could not answer. {exc}")

    print("\nAnswer:")
    print(result["answer"])
    for warning in result["warnings"]:
        print(f"  Warning: {warning}")
    print("\nSources:")
    for source in result["sources"]:
        page = f", page {source['page']}" if source["page"] else ""
        print(f"  [{source['number']}] {source['source']}{page}  (similarity {source['score']:.2f})")
    print(
        f"\nLatency: {result['latency_ms'] / 1000:.1f} s "
        f"(retrieval {result['retrieval_ms'] / 1000:.1f} s, generation {result['generation_ms'] / 1000:.1f} s)"
    )


if __name__ == "__main__":
    main()
