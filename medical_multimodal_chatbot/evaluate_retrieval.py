"""Evaluate five retrieval strategies and write per-question + aggregate CSVs.

Example:
  python evaluate_retrieval.py --method all --allow-provisional-labels

Publication-quality runs require a top-level dataset field:
  "relevance_label_status": "human_verified"
Only set this after every question's relevant chunk IDs have been reviewed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import chromadb

STRATEGIES = ("dense", "bm25", "hybrid", "rrf", "hybrid_rerank")
METRIC_KEYS = ("precision_at_k", "recall_at_k", "f1_at_k", "mrr", "ndcg_at_k")


def ranking_metrics(ranked_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    unique_ranked = []
    seen = set()
    for chunk_id in ranked_ids:
        if chunk_id not in seen:
            unique_ranked.append(chunk_id)
            seen.add(chunk_id)
    top = unique_ranked[:k]
    hits = [1 if chunk_id in relevant else 0 for chunk_id in top]
    # Precision denominator is the requested cutoff k, including short result lists.
    precision = sum(hits) / k
    recall = sum(hits) / len(relevant) if relevant else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if relevant and precision + recall else 0.0)
    mrr = next((1.0 / rank for rank, hit in enumerate(hits, 1) if hit), 0.0)
    dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, 1))
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": f1,
        "mrr": mrr,
        "ndcg_at_k": dcg / idcg if idcg else float("nan"),
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evaluation_dataset_with_chunks.json")
    parser.add_argument("--chroma", default="chroma_db")
    parser.add_argument("--collection", default="medical_documents")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--method", choices=("all",) + STRATEGIES, default="all")
    parser.add_argument("--output-dir", default="research_results")
    parser.add_argument("--allow-provisional-labels", action="store_true",
                        help="Exploratory only. Do not report these scores as publication results.")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    dataset_path = Path(args.dataset)
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions = data.get("questions", [])
    if not questions:
        raise SystemExit("Dataset has no questions.")
    label_status = data.get("relevance_label_status", "unverified")
    if label_status != "human_verified" and not args.allow_provisional_labels:
        raise SystemExit(
            "Relevance labels are not marked human_verified. Manually inspect every "
            "question/chunk label first, or use --allow-provisional-labels for exploratory runs."
        )

    collection = chromadb.PersistentClient(path=args.chroma).get_collection(name=args.collection)
    valid_ids = set(collection.get(include=[])["ids"])
    from retrieval_engine import RetrievalEngine
    engine = RetrievalEngine(collection)
    methods = STRATEGIES if args.method == "all" else (args.method,)
    per_question_rows = []
    aggregate_by_method = defaultdict(list)
    invalid_label_rows = []

    for q_index, question_row in enumerate(questions, start=1):
        qid = str(question_row.get("id", f"Q{q_index:03d}"))
        question = question_row.get("question", "").strip()
        if not question:
            print(f"Skipping {qid}: empty question")
            continue
        raw_relevant = [str(x) for x in question_row.get("relevant_chunks", [])]
        relevant = [chunk_id for chunk_id in raw_relevant if chunk_id in valid_ids]
        invalid = [chunk_id for chunk_id in raw_relevant if chunk_id not in valid_ids]
        if invalid:
            invalid_label_rows.append({"question_id": qid, "invalid_chunk_ids": " | ".join(invalid)})
        if not relevant:
            print(f"Skipping {qid}: no valid relevant chunk IDs")
            continue

        print(f"[{q_index}/{len(questions)}] {qid}")
        for method in methods:
            base = {
                "question_id": qid,
                "category": question_row.get("category", ""),
                "question": question,
                "method": method,
                "label_status": label_status,
                "relevant_count": len(relevant),
                "invalid_label_ids": " | ".join(invalid),
            }
            try:
                found = engine.search(question, strategy=method, top_k=args.top_k)
                ids = [item["id"] for item in found]
                scores = ranking_metrics(ids, relevant, args.top_k)
                elapsed = None
                row = {
                    **base,
                    "retrieved_ids": " | ".join(ids),
                    "retrieved_scores": " | ".join(f"{item.get('score', 0.0):.8f}" for item in found),
                    **scores,
                    "error": "",
                }
                per_question_rows.append(row)
                aggregate_by_method[method].append(scores)
            except Exception as exc:
                per_question_rows.append({
                    **base, "retrieved_ids": "", "retrieved_scores": "",
                    **{metric: float("nan") for metric in METRIC_KEYS},
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(f"  {method} failed: {type(exc).__name__}: {exc}")

    if not per_question_rows:
        raise SystemExit("No results produced. Check valid relevance labels and Chroma chunk IDs.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Separate per-method files so every technique has independently inspectable results.
    for method in methods:
        rows = [row for row in per_question_rows if row["method"] == method]
        if rows:
            write_csv(output_dir / f"{method}_retrieval_results.csv", rows)

    summary = []
    for method in methods:
        rows = aggregate_by_method.get(method, [])
        summary.append({
            "method": method,
            "questions_evaluated": len(rows),
            "label_status": label_status,
            **{
                metric: (sum(item[metric] for item in rows if math.isfinite(item[metric]))
                         / max(1, sum(math.isfinite(item[metric]) for item in rows)))
                for metric in METRIC_KEYS
            },
        })
    write_csv(output_dir / "retrieval_comparison.csv", summary)
    write_csv(output_dir / "retrieval_all_methods_per_question.csv", per_question_rows)
    if invalid_label_rows:
        write_csv(output_dir / "invalid_relevance_labels.csv", invalid_label_rows)

    print(f"Saved independent method results and comparison summary in: {output_dir.resolve()}")
    print(f"Label status: {label_status}. Treat provisional labels as exploratory only.")


if __name__ == "__main__":
    main()
