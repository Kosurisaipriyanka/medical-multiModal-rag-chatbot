# Medical Multimodal RAG Chatbot

A Python and Gradio prototype for exploring medical information through text, voice, and image inputs. The application combines local medical-document retrieval with a Groq-hosted Qwen model, patient-context collection, Whisper speech-to-text, and Piper text-to-speech.

> Safety note: This is an educational/research prototype, not a medical device, diagnostic system, or clinically validated triage tool. It must not replace advice from a qualified healthcare professional. The emergency keyword rules are limited and must not be relied on to rule out an emergency.

## Current implementation (based on repository code)

- **User interface:** Gradio.
- **LLM:** Groq API using the Qwen model identifier configured in medical_multimodal_chatbot/app.py.
- **Medical retrieval:** ChromaDB persistent collection named medical_documents.
- **Embeddings:** Sentence Transformers with all-MiniLM-L6-v2.
- **Document ingestion:** PDF text extraction with pypdf; word-based chunks of 350 words with 70-word overlap; source and chunk metadata are stored.
- **Voice input:** OpenAI Whisper model base for speech-to-text.
- **Voice output:** Piper using the en_US-lessac-medium voice model.
- **Patient context:** Rule/regex-based extraction and a two-stage symptom/background questionnaire.
- **Safety check:** A keyword-based red-flag check runs on the combined text/transcribed voice message before the questionnaire and RAG flow.
- **Evaluation scripts:** Before-RAG and after-RAG answer generation, retrieval metrics, and CSV output are included.
- **Additional retrieval experiments:** A separate BM25 + dense hybrid retrieval module and a cross-encoder reranker are present. The current Gradio app's retrieve_context() function still uses a direct dense ChromaDB query; it does not call those separate hybrid/reranking modules.

## Repository structure

    medical-multiModal-rag-chatbot/
    ├── README.md
    └── medical_multimodal_chatbot/
        ├── app.py
        ├── ingest.py
        ├── hybrid_retrieval.py
        ├── reranker.py
        ├── questionnaire.py
        ├── evaluate.py
        ├── before_rag.py
        ├── before_rag_answer.py
        ├── after_rag.py
        ├── after_rag_answer.py
        ├── add_relevant_chunks.py
        ├── evaluation_dataset.json
        ├── evaluation_dataset_with_chunks.json
        ├── evaluation_results.csv
        ├── evaluation_results.json
        ├── medical_docs/
        └── guide/

Generated local files such as the ChromaDB database, virtual environment, .env file, Gradio cache, and generated WAV responses should remain out of Git.

## Setup (Windows PowerShell)

1. Install Python.
2. Clone the repository:

       git clone https://github.com/Kosurisaipriyanka/medical-multiModal-rag-chatbot.git
       cd medical-multiModal-rag-chatbot
       cd medical_multimodal_chatbot

3. Create and activate a virtual environment:

       py -m venv venv
       .\venv\Scripts\Activate.ps1

4. Install dependencies. The repository's current requirements.txt is empty and must be completed from the actual working environment before a fresh installation can be considered reproducible.

   Likely direct dependencies based on the Python imports include:
   - gradio
   - openai-whisper (Whisper may also require PyTorch and FFmpeg)
   - chromadb
   - python-dotenv
   - groq
   - sentence-transformers
   - piper-tts
   - pypdf
   - rank-bm25
   - pandas
   - numpy
   - scikit-learn

   Install compatible, tested versions rather than assuming the latest versions work together. FFmpeg may also be required by Whisper.

5. Create a .env file in the medical_multimodal_chatbot directory:

       GROQ_API_KEY=your_groq_api_key_here

   Never commit this file or share the key. The application reads GROQ_API_KEY from the environment.

6. Ensure the Piper model files are available in the application directory. The repository currently contains en_US-lessac-medium.onnx and its JSON configuration.
7. Put permitted medical PDF source files in medical_docs/.
8. Build the local ChromaDB collection:

       python ingest.py

   This creates or updates the local chroma_db/ directory. That database is intentionally not committed; rebuild it locally from the source documents.

9. Start the application:

       python app.py

   Open the local Gradio URL printed in the terminal (previously http://127.0.0.1:7860).

## Evaluation scripts

The repository contains a 30-question evaluation dataset with reference answers and relevant chunk IDs, plus an evaluation script:

       python evaluate.py

The script attempts a before-RAG/after-RAG answer comparison, computes embedding-based semantic similarity, and computes Precision@5, Recall@5, and F1@5 from retrieved chunk IDs. It writes evaluation_results.csv.

**Current evaluation caveat:** The committed CSV currently shows before_success=False and after_success=False for the displayed questions, with empty generated answers and empty semantic similarity values. Therefore, these stored results do not demonstrate a successful before-vs-after answer-quality evaluation. Re-run after resolving generation failures and inspect every row.

The retrieval metric implementation also needs review before its numbers are treated as final. It calculates precision using unique retrieved IDs, and the evaluation script's retrieval path is dense ChromaDB search rather than the separate hybrid/reranker implementation. Validate relevant chunk IDs against the exact indexed corpus and keep the evaluation corpus/version fixed.

## Known development gaps

These are technical follow-ups, not claims that the features are already complete:

1. Populate and test requirements.txt with pinned compatible dependency versions.
2. Fix and rerun the evaluation so both generation paths succeed; verify the saved CSV contains real answers and non-empty similarity scores.
3. Validate the evaluation dataset's relevance labels and chunk IDs against a freshly built, versioned ChromaDB collection.
4. Make evaluation compare the intended retrieval configurations (dense, BM25, hybrid, and reranked) under the same queries and corpus, if those are the experiments being tested.
5. Connect hybrid_retrieval.py and reranker.py to the application only after they are tested and their ranking behavior is validated.
6. Improve patient-context extraction and questionnaire handling; current extraction is largely keyword/regex based and does not reliably understand negation or all medication/allergy answers.
7. Strengthen emergency checks. The current keyword detector can miss paraphrases and negated statements; keyword matching alone is not sufficient for clinical triage.
8. Verify the image pathway with the exact configured Groq model and supported image format. An image input path is present in code, but clinical image understanding has not been independently validated.
9. Add automated tests for retrieval, patient-state isolation/reset, emergency warning behavior, voice transcription failures, image handling, and API failures.
10. Record dependency versions, model identifiers, source-document versions, and evaluation configuration so tests can be repeated.

## Security and data handling

- Keep API keys in .env; never commit secrets.
- Do not use identifiable patient records for development or evaluation.
- Do not store sensitive conversation logs unless necessary and appropriately protected.
- Only use medical documents that you are permitted to process and redistribute.
- The local ChromaDB database is generated from source documents and should be rebuilt locally.

## Current status

The repository contains the main application, ingestion, retrieval, voice, questionnaire, and evaluation code. Presence of code does not mean each feature has been independently tested or clinically validated. Review the Known development gaps before relying on the application or reporting evaluation results.
