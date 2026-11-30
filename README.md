# Medical Multimodal RAG Chatbot

An educational research prototype for exploring medical information using text, speech, and image prompts. It uses a Groq-hosted Qwen model, a local ChromaDB medical-document collection, Sentence Transformers embeddings, Whisper speech recognition, and Piper speech output.

> **Safety:** This project is not a medical device and is not validated for diagnosis, triage, emergency detection, or treatment recommendations. It must not replace qualified medical care. The keyword-based emergency checks are limited and may miss paraphrases or negation.

## Current capabilities and important boundaries

- Gradio user interface for text, voice, and image inputs.
- PDF text extraction and chunk indexing in ChromaDB.
- Dense retrieval in the existing interactive app.
- Whisper speech-to-text and Piper text-to-speech.
- Patient-context collection using rules and regular expressions.
- Groq/Qwen response generation.
- Research utilities for dense, BM25, hybrid, and hybrid-plus-reranker retrieval experiments.
- Separate scripts for paired speech experiments and no-RAG/RAG response comparisons.

**Implementation boundary:** The interactive application's original answer path is not automatically a full image-retrieval RAG system. Image content is passed to the model as multimodal input; images are not indexed and retrieved from a visual knowledge base. The emergency check is keyword based and not clinically validated. The research scripts must be run locally against the same corpus and model settings before their output can be reported.

## Repository layout

Key files are under `medical_multimodal_chatbot/`:

- `app.py`: Gradio application.
- `ingest.py`: medical PDF ingestion into local ChromaDB.
- `retrieval_engine.py`: lazy retrieval engine for research runs.
- `evaluate_retrieval.py`: dense/BM25/hybrid/reranking retrieval ablation.
- `evaluate_speech.py`: paired typed/spoken question experiment.
- `evaluate_answers.py`: no-retrieval versus retrieval-grounded generation.
- `RESEARCH_EXPERIMENT_PROTOCOL.md`: methodology, review rubric, metrics, limitations.
- `evaluation_dataset.json`: reference questions and answers.
- `evaluation_dataset_with_chunks.json`: candidate chunk labels; these must be human-reviewed before research claims.
- `speech_pairs.template.json`: template for locally recorded audio pairs.

## Setup (Windows PowerShell)

Use Python 3.10 or 3.11 in a fresh virtual environment.

```powershell
git clone https://github.com/Kosurisaipriyanka/medical-multiModal-rag-chatbot.git
cd medical-multiModal-rag-chatbot
cd medical_multimodal_chatbot
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install FFmpeg separately and make sure it is available on PATH for Whisper. Create `.env` in this directory:

```env
GROQ_API_KEY=replace_with_your_key
GROQ_MODEL=qwen/qwen3.6-27b
```

Never commit `.env`, API keys, patient information, or private recordings.

## Build the local document index

Place permitted medical PDF files in `medical_docs/`, then run:

```powershell
python ingest.py
```

The local `chroma_db/` directory is generated on your machine and is not included in Git. Rebuild it from the same source PDF and ingestion settings for repeatable experiments.

## Run the application

```powershell
python test_groq_connection.py
python app.py
```

Open the local Gradio URL printed in the terminal.

## Research experiments

Run all commands from `medical_multimodal_chatbot/` after ingesting documents.

### 1. Retrieval ablation

```powershell
python evaluate_retrieval.py --dataset evaluation_dataset_with_chunks.json --allow-provisional-labels
```

This compares dense semantic retrieval, BM25, weighted hybrid, and hybrid plus cross-encoder reranking. It writes `retrieval_experiment_results.csv` with Precision@K, Recall@K, F1@K, MRR, and nDCG@K.

**Important:** `--allow-provisional-labels` is for exploratory debugging only. The existing candidate labels were generated automatically and are not validated ground truth. Before reporting results, manually inspect the retrieved passages in the source PDF, correct the chunk IDs, and record the dataset label status as human verified. Do not present provisional-label results as validated research findings.

### 2. Typed-versus-spoken experiment

1. Copy `speech_pairs.template.json` to `speech_pairs.json`.
2. Record audio for each question using consenting speakers, keeping the spoken wording aligned with the typed wording.
3. Save audio locally under the paths in the JSON file. Do not upload patient recordings or identifiable data.
4. Run:

```powershell
python evaluate_speech.py --dataset speech_pairs.json
```

The output `speech_error_propagation_results.csv` includes Whisper transcripts, WER, and retrieval-list overlap/Jaccard. WER uses the typed question as the reference transcript; manually review transcripts and medical-term errors before publication. Include more paired utterances and speakers than the small template.

### 3. No-RAG versus RAG answer generation

```powershell
python evaluate_answers.py --dataset evaluation_dataset.json
```

This uses the configured Groq model and saves `answer_generation_results.csv`. It logs API errors rather than silently treating failures as answers. Embedding similarity is only a rough text-similarity proxy; it does not establish factual accuracy or evidence support. Have reviewers score answer support using the rubric in the protocol.

### 4. Unit tests

```powershell
python -m unittest test_evaluation_metrics.py
```

## Paper methodology and reporting

Recommended main research angle: **From Speech to Evidence: Measuring Cross-Modal Error Propagation in a Medical Retrieval-Augmented Chatbot.**

Measure whether Whisper recognition errors change retrieval results for the same typed and spoken question. Separately compare retrieval strategies and inspect whether retrieved evidence supports generated answer claims. Document versions, model IDs, corpus checksum, question set, settings, sample counts, missing data, and failures.

Do not invent metrics, claim a retrieval strategy is superior before results support it, or claim clinical validation. A literature search cannot guarantee that no similar paper exists; make novelty claims only after a systematic search of relevant scholarly databases.

## Reproducibility and limitations

- Requirements list direct Python dependencies but have not been runtime-validated across all Windows machines. Resolve installation conflicts in a fresh environment before freezing versions for publication.
- Whisper requires FFmpeg; hardware acceleration is optional and CPU inference may be slow.
- The cross-encoder downloads model weights on first use.
- The Groq API requires internet access and a valid key.
- The interactive app and the experimental scripts have separate execution paths; validate each independently.
- Medical PDF license/permission must be checked before redistribution or publication.
- Use only public, licensed, synthetic, or properly de-identified material with appropriate permission.
