# Five RAG Retrieval Methods: Research Evaluation

The research module is separate from the live multimodal chatbot. It does not change the chatbot's normal Dense-RAG behavior.

## Methods
| CLI name | Method |
|---|---|
| `dense` | Chroma vector retrieval |
| `bm25` | BM25 sparse keyword retrieval |
| `hybrid` | Weighted normalized Dense + BM25 score fusion |
| `rrf` | Reciprocal Rank Fusion of Dense and BM25 rankings |
| `hybrid_rerank` | Weighted-hybrid candidate retrieval followed by Cross-Encoder reranking |

## Setup
From the `medical_multimodal_chatbot` directory:

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Build ChromaDB only if you do not have the local index yet:

```bash
python ingest.py
```

Do not rebuild over an existing research index without backing it up. Verify chunk IDs against relevance labels.

## Retrieval evaluation
Exploratory run with current, unverified candidate labels:

```bash
python evaluate_retrieval.py --method all --allow-provisional-labels
```

Run one method using `--method dense`, `bm25`, `hybrid`, `rrf`, or `hybrid_rerank`.

Outputs:
- `research_results/dense_retrieval_results.csv`
- `research_results/bm25_retrieval_results.csv`
- `research_results/hybrid_retrieval_results.csv`
- `research_results/rrf_retrieval_results.csv`
- `research_results/hybrid_rerank_retrieval_results.csv`
- `research_results/retrieval_all_methods_per_question.csv`
- `research_results/retrieval_comparison.csv`

For paper results, manually verify every question's `relevant_chunks` against indexed chunk text, then set `relevance_label_status` to `human_verified`. Do not use the provisional flag for reported results.

## Answer generation
Create a local `.env` (never commit it):

```dotenv
GROQ_API_KEY=your_key
GROQ_MODEL=qwen/qwen3.6-27b
```

Run:

```bash
python evaluate_answers.py --method all --include-no-rag
```

Outputs are under `research_results/answers/`, with one CSV per method, a combined file and an optional No-RAG baseline. Every method uses its own retrieved context with the same Qwen settings. Embedding similarity is only a text-similarity proxy; human review is required for correctness, faithfulness, relevance and unsupported claims.

## Tests
```bash
python -m unittest test_evaluation_metrics.py
python -m unittest test_retrieval_engine.py
```

## Research cautions
The committed dataset currently has 30 candidate questions and unverified labels. Tune parameters on a development set and freeze them before testing. Report retrieval and answer latency separately. Check the source book's copyright/licence and publication permissions. This prototype is not clinically validated.
