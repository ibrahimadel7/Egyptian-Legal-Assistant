"""Compare vector and hybrid rankings for manually labeled JSONL questions.

Input rows contain: {"query": "...", "relevant_chunk_ids": ["chunk-id", ...]}.
The relevant IDs must be reviewed against the legal passages before metrics are used.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.retrieval import RetrievalService


def metrics(ranked_ids: list[str], relevant: set[str]) -> dict:
    if not relevant:
        return {"recall_at_5": None, "recall_at_10": None, "mrr": None, "ndcg_at_10": None}
    positions = [rank for rank, chunk_id in enumerate(ranked_ids, 1) if chunk_id in relevant]
    dcg = sum(1 / math.log2(rank + 1) for rank in positions if rank <= 10)
    ideal_count = min(len(relevant), 10)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return {
        "recall_at_5": len(set(ranked_ids[:5]) & relevant) / len(relevant),
        "recall_at_10": len(set(ranked_ids[:10]) & relevant) / len(relevant),
        "mrr": 1 / positions[0] if positions else 0.0,
        "ndcg_at_10": dcg / idcg if idcg else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, help="UTF-8 JSONL file with manually reviewed relevant chunk IDs")
    parser.add_argument("--output", type=Path, default=Path("data/retrieval_evaluation.json"))
    parser.add_argument("--vector-weights", nargs="+", type=float, default=[0.25, 0.5, 0.75])
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.labels.read_text(encoding="utf-8").splitlines() if line.strip()]
    service = RetrievalService()
    service.settings.top_k = 10
    rows = []
    hybrid_metrics: dict[str, list[dict]] = {str(weight): [] for weight in args.vector_weights}
    vector_metric_rows = []
    for case in cases:
        query = case["query"]
        relevant = set(case.get("relevant_chunk_ids", []))
        service.settings.retrieval_strategy = "vector"
        started = perf_counter()
        vector = service.search(query)
        vector_ms = (perf_counter() - started) * 1000
        vector_ids = [item["id"] for item in vector]
        vector_quality = metrics(vector_ids, relevant)
        if relevant:
            vector_metric_rows.append(vector_quality)
        hybrid_runs = {}
        for weight in args.vector_weights:
            key = str(weight)
            service.settings.vector_retrieval_weight = weight
            service.settings.bm25_retrieval_weight = 1 - weight
            service.settings.retrieval_strategy = "hybrid"
            started = perf_counter()
            hybrid = service.search(query)
            latency_ms = (perf_counter() - started) * 1000
            hybrid_ids = [item["id"] for item in hybrid]
            quality = metrics(hybrid_ids, relevant)
            if relevant:
                hybrid_metrics[key].append(quality)
            hybrid_runs[key] = {
                "latency_ms": round(latency_ms, 2),
                "metrics": quality,
                "results": [
                    {"chunk_id": item["id"], "rank": rank, **item.get("retrieval", {})}
                    for rank, item in enumerate(hybrid, 1)
                ],
            }
        rows.append({
            "query": query,
            "relevant_chunk_ids": sorted(relevant),
            "vector_latency_ms": round(vector_ms, 2),
            "vector_metrics": vector_quality,
            "vector_results": [
                {"chunk_id": item["id"], "rank": rank, "cosine_distance": item["distance"]}
                for rank, item in enumerate(vector, 1)
            ],
            "hybrid_by_vector_weight": hybrid_runs,
        })

    quality_keys = ("recall_at_5", "recall_at_10", "mrr", "ndcg_at_10")
    def average(rows_to_average: list[dict]) -> dict:
        return {
            key: round(sum(row[key] for row in rows_to_average) / len(rows_to_average), 4)
            if rows_to_average else None
            for key in quality_keys
        }

    summary = {
        "vector": average(vector_metric_rows),
        "hybrid_by_vector_weight": {
            weight: average(measurements) for weight, measurements in hybrid_metrics.items()
        },
    }
    output = {
        "labeled_query_count": len(vector_metric_rows),
        "query_count": len(rows),
        "summary": summary,
        "results": rows,
        "note": "Only manually labeled queries contribute to aggregate quality metrics.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
