"""Measure retrieval relevance, response accuracy and latency.

Usage:
    python evaluate.py                    # full evaluation (uses the local LLM)
    python evaluate.py --retrieval-only   # retrieval metrics only, finishes in seconds
"""
import argparse
import asyncio
import json
import math
import statistics
import time

from app import BASE_DIR
from app.config import get_settings
from app.rag_service import LLMError, RAGService
from app.verification import is_refusal

EVAL_FILE = BASE_DIR / "eval" / "eval_set.json"
RESULTS_FILE = BASE_DIR / "eval" / "results.json"


def percentile(values: list[float], percent: float) -> float:
    """Nearest-rank percentile, for example percentile(latencies, 95)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(percent / 100 * len(ordered)))
    return ordered[rank - 1]


def keyword_score(answer: str, keywords: list[str]) -> float:
    """Share of expected keywords found in the answer. 'a|b' means a or b."""
    if not keywords:
        return 1.0
    text = answer.lower()
    found = sum(
        any(option.strip().lower() in text for option in keyword.split("|")) for keyword in keywords
    )
    return found / len(keywords)


def summarize(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    return {
        "mean": round(statistics.fmean(values), 1),
        "p50": round(percentile(values, 50), 1),
        "p95": round(percentile(values, 95), 1),
    }


async def run(args: argparse.Namespace) -> dict:
    settings = get_settings()
    service = RAGService(settings)
    if len(service.store) == 0:
        raise SystemExit("The index is empty. Run 'python ingest.py' first.")

    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    answerable = [case for case in cases if not case.get("expect_refusal")]
    rows = []

    # ---- 1. Retrieval relevance (no LLM needed) ---------------------------
    hits, reciprocal_ranks, retrieval_times = 0, [], []
    for case in answerable:
        service.embedder.query_cache.clear()  # measure a real, uncached lookup
        started = time.perf_counter()
        results = service.retrieve(case["question"], settings.top_k)
        retrieval_times.append((time.perf_counter() - started) * 1000)

        sources = [item["metadata"].get("source") for item in results]
        rank = sources.index(case["expected_source"]) + 1 if case["expected_source"] in sources else 0
        hits += int(rank > 0)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        rows.append({"question": case["question"], "retrieved": sources, "rank_of_expected": rank})

    report = {
        "questions": len(cases),
        "top_k": settings.top_k,
        "llm_model": settings.ollama_model,
        "retrieval": {
            "hit_rate_at_k": round(hits / len(answerable), 3) if answerable else 0.0,
            "mean_reciprocal_rank": round(statistics.fmean(reciprocal_ranks), 3) if answerable else 0.0,
            "latency_ms": summarize(retrieval_times),
        },
    }

    # ---- 2. Response accuracy and end-to-end latency ----------------------
    if not args.retrieval_only:
        correct, checks_passed, keyword_scores, similarities, latencies = 0, 0, [], [], []
        for number, case in enumerate(cases, start=1):
            try:
                result = await service.answer(case["question"], use_cache=False)
            except LLMError as exc:
                raise SystemExit(f"The local model could not answer. {exc}")
            answer = result["answer"]
            latencies.append(result["latency_ms"])
            checks_passed += int(result["grounded"])
            row = {
                "question": case["question"],
                "answer": answer,
                "warnings": result["warnings"],
                "latency_ms": result["latency_ms"],
            }

            if case.get("expect_refusal"):
                row["correct"] = is_refusal(answer)
            else:
                row["keyword_score"] = keyword_score(answer, case.get("expected_keywords", []))
                keyword_scores.append(row["keyword_score"])
                vectors = service.embedder.embed_documents([answer, case["reference_answer"]])
                row["semantic_similarity"] = round(float(vectors[0] @ vectors[1]), 3)
                similarities.append(row["semantic_similarity"])
                row["correct"] = row["keyword_score"] == 1.0 and not is_refusal(answer)
            correct += int(row["correct"])
            rows.append(row)
            mark = "OK  " if row["correct"] else "MISS"
            print(f"[{number}/{len(cases)}] {mark} {case['question']}\n    -> {answer}")

        # The same question again is served from the answer cache.
        cached = await service.answer(cases[0]["question"], use_cache=True)

        report["answers"] = {
            "accuracy": round(correct / len(cases), 3),
            "correct": correct,
            "keyword_accuracy": round(statistics.fmean(keyword_scores), 3) if keyword_scores else 0.0,
            "mean_semantic_similarity": round(statistics.fmean(similarities), 3) if similarities else 0.0,
            "automatic_checks_passed": round(checks_passed / len(cases), 3),
        }
        report["latency_ms"] = {
            "end_to_end": summarize(latencies),
            "cached_repeat": cached["latency_ms"],
            "served_from_cache": cached["cached"],
        }

    report["details"] = rows
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG system.")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM")
    args = parser.parse_args()

    report = asyncio.run(run(args))
    RESULTS_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Evaluation summary ===")
    retrieval = report["retrieval"]
    print(f"Retrieval hit rate @ {report['top_k']}:   {retrieval['hit_rate_at_k']:.0%}")
    print(f"Mean reciprocal rank:       {retrieval['mean_reciprocal_rank']:.3f}")
    print(f"Retrieval latency (ms):     {retrieval['latency_ms']}")
    if "answers" in report:
        answers, latency = report["answers"], report["latency_ms"]
        print(f"Answer accuracy:            {answers['accuracy']:.0%} ({answers['correct']} of {report['questions']})")
        print(f"Keyword accuracy:           {answers['keyword_accuracy']:.0%}")
        print(f"Semantic similarity:        {answers['mean_semantic_similarity']:.3f}")
        print(f"Automatic checks passed:    {answers['automatic_checks_passed']:.0%}")
        print(f"End-to-end latency (ms):    {latency['end_to_end']}")
        print(f"Cached repeat (ms):         {latency['cached_repeat']}")
    print(f"\nFull details saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
