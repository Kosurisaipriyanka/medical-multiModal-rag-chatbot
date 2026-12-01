"""Generate Qwen answers using each of the five retrieval methods.

The script creates per-question answers and per-method CSV files. It does not
claim that embedding similarity is factual correctness; answer quality requires
human review with a documented rubric.

Example:
  python evaluate_answers.py --method all
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer, util

from retrieval_engine import RetrievalEngine, STRATEGIES

load_dotenv()


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evaluation_dataset.json")
    parser.add_argument("--chroma", default="chroma_db")
    parser.add_argument("--collection", default="medical_documents")
    parser.add_argument("--output-dir", default="research_results/answers")
    parser.add_argument("--model", default=os.getenv("GROQ_MODEL", "qwen/qwen3.6-27b"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--method", choices=("all",) + STRATEGIES, default="all")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--include-no-rag", action="store_true")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY is missing. Add it to .env; never commit .env.")

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    questions = dataset.get("questions", [])
    if not questions:
        raise SystemExit("Dataset has no questions.")

    chroma = chromadb.PersistentClient(path=args.chroma).get_collection(name=args.collection)
    engine = RetrievalEngine(chroma)
    groq_client = Groq(api_key=api_key)
    methods = STRATEGIES if args.method == "all" else (args.method,)

    # Used only as an optional lexical-semantic similarity proxy, not a correctness metric.
    similarity_model = SentenceTransformer("all-MiniLM-L6-v2")

    def generate(question: str, context: str | None) -> str:
        system = (
            "You provide general medical information, not diagnosis or treatment instructions. "
            "Use only the supplied evidence when evidence is supplied. Distinguish general information "
            "from patient-specific advice. If evidence is insufficient or conflicting, say so. "
            "Do not invent facts, dosages, interactions, or citations. Encourage a qualified healthcare "
            "professional for personal medical decisions."
        )
        if context is None:
            user_prompt = question
        else:
            user_prompt = (
                "Answer the question using only the evidence passages below. Cite passages using "
                "their bracketed passage numbers, and clearly state when the evidence does not answer "
                "the question. Do not treat a missing statement as proof that something is false.\n\n"
                f"{context}\n\nQuestion: {question}"
            )
        response = groq_client.chat.completions.create(
            model=args.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user_prompt}],
            temperature=args.temperature,
            max_completion_tokens=args.max_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    method_rows = {method: [] for method in methods}
    no_rag_rows = []

    for index, item in enumerate(questions, start=1):
        qid = str(item.get("id", f"Q{index:03d}"))
        question = item.get("question", "").strip()
        if not question:
            continue
        reference = item.get("reference_answer", "")
        print(f"[{index}/{len(questions)}] {qid}")

        if args.include_no_rag:
            try:
                answer = generate(question, None)
                no_rag_rows.append({"question_id": qid, "question": question,
                                    "no_rag_answer": answer, "error": ""})
            except Exception as exc:
                no_rag_rows.append({"question_id": qid, "question": question,
                                    "no_rag_answer": "",
                                    "error": f"{type(exc).__name__}: {exc}"})

        for method in methods:
            record = {
                "question_id": qid,
                "category": item.get("category", ""),
                "question": question,
                "method": method,
                "model": args.model,
                "temperature": args.temperature,
                "top_k": args.top_k,
                "reference_answer": reference,
            }
            try:
                retrieved = engine.search(question, strategy=method, top_k=args.top_k)
                passages = []
                for rank, chunk in enumerate(retrieved, start=1):
                    source = (chunk.get("metadata") or {}).get("source", "unknown")
                    passages.append(f"[{rank}] Source: {source}\n{chunk['document']}")
                context = "\n\n---\n\n".join(passages)
                answer = generate(question, context)
                record.update({
                    "answer": answer,
                    "retrieved_ids": " | ".join(chunk["id"] for chunk in retrieved),
                    "retrieved_sources": " | ".join(
                        (chunk.get("metadata") or {}).get("source", "unknown")
                        for chunk in retrieved
                    ),
                    "retrieval_error": "",
                    "generation_error": "",
                })
                if answer and reference:
                    emb = similarity_model.encode([answer, reference], convert_to_tensor=True)
                    record["embedding_similarity_proxy"] = float(util.cos_sim(emb[0], emb[1]).item())
                else:
                    record["embedding_similarity_proxy"] = ""
            except Exception as exc:
                record.update({
                    "answer": "",
                    "retrieved_ids": "",
                    "retrieved_sources": "",
                    "retrieval_error": f"{type(exc).__name__}: {exc}",
                    "generation_error": "",
                    "embedding_similarity_proxy": "",
                })
            method_rows[method].append(record)
            all_rows.append(record)
            print(f"  {method}: answer={'yes' if record['answer'] else 'no'}")

    for method, rows in method_rows.items():
        write_csv(output_dir / f"{method}_answer_results.csv", rows)
    write_csv(output_dir / "all_methods_answer_results.csv", all_rows)
    if no_rag_rows:
        write_csv(output_dir / "no_rag_baseline_answers.csv", no_rag_rows)

    print(f"Saved answer outputs to {output_dir.resolve()}")
    print("Embedding similarity is only a text-similarity proxy. It is not medical correctness or faithfulness.")
    print("Human reviewers must score answer correctness, evidence support, relevance and unsupported claims.")


if __name__ == "__main__":
    main()
