# Five-Method Medical RAG Comparison: Experiment Protocol

## Research objective
Compare five retrieval strategies on one fixed medical-document collection and evaluate both retrieval quality and downstream answers generated from each method's own retrieved evidence.

## Methods
1. Dense retrieval: Chroma vector search using `all-MiniLM-L6-v2`.
2. BM25: sparse lexical retrieval using `rank_bm25`.
3. Weighted hybrid: min-max-normalized Dense and BM25 scores combined as 0.6 Dense + 0.4 BM25.
4. Reciprocal Rank Fusion (RRF): fusion of Dense and BM25 rankings using RRF constant 60.
5. Hybrid + Cross-Encoder: weighted-hybrid candidate generation followed by `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking.

Freeze weights, RRF constant, candidate depth, model revisions and top-k before the held-out test run. Tune only on a separate development set, never on test questions.

## Controlled variables
Use the same document corpus, extracted text, chunk IDs, chunk size, overlap, Chroma collection, embedding model, evaluation questions, relevance labels, final top-k, Qwen model, answer prompt, temperature and token limit for all applicable methods. Record dependency versions and hardware. Report candidate depth for reranking.

The production chatbot's existing `app.py` remains unchanged. Research methods run through `retrieval_engine.py` only.

## Retrieval metrics
Report per-question and macro-averaged Precision@5, Recall@5, F1@5, MRR and nDCG@5. Report retrieval latency separately. Precision@k uses k as its denominator even when fewer than k results are returned. Report failures and counts; do not silently discard errors.

## Answer evaluation
For each method, pass only that method's retrieved passages to the same Qwen model and fixed evidence-grounded prompt. Save raw answers, retrieved chunk IDs and sources, model settings and errors. Evaluate factual correctness against validated references and sources, evidence faithfulness/support, relevance, completeness and unsupported factual claims.

Use two human reviewers where feasible, a written rubric, adjudication and inter-rater agreement. Embedding similarity is a text-similarity proxy only; it is not factual correctness, medical validity or faithfulness. An LLM judge may be auxiliary, never the sole medical evaluator.

## Corpus and labels
The repository contains `medical_docs/Medical_book.pdf` and 30 candidate evaluation questions. Check the PDF's bibliographic details, edition, currency, quality and licence/permission before publication or redistribution. Repository availability does not grant publication rights.

The current `evaluation_dataset_with_chunks.json` does not declare human-verified labels. Its relevant chunk IDs are candidates only. Inspect every cited chunk's actual text, remove invalid labels, add other genuinely relevant chunks, and set top-level `relevance_label_status` to `human_verified` only after review. Prefer two independent reviewers and adjudication. The evaluator blocks non-verified labels unless `--allow-provisional-labels` is explicitly passed for exploratory analysis.

## Reproducibility
Record corpus identity and SHA-256; ingestion script/version; chunking parameters; indexed chunk count; Chroma version and distance metric; embedding and Cross-Encoder model/revisions; BM25 tokenizer; fusion weights; RRF constant; candidate depth; Qwen model; prompt; temperature; max tokens; Python/package versions; hardware; execution date.

Retrieval outputs are written under `research_results/`, with one CSV per method, a combined per-question file and `retrieval_comparison.csv`. Answer outputs are under `research_results/answers/`. Keep raw outputs immutable and versioned.

## Safety and limitations
This is an educational research prototype, not a validated medical device. Results do not establish clinical safety, diagnosis accuracy or suitability for treatment decisions.
