# Development Roadmap

This roadmap distinguishes implemented code from runtime-verified behavior. Static presence is not proof that a feature works.

## Already present in the codebase
- [x] Gradio UI, Groq/Qwen client, ChromaDB access, Sentence Transformers embeddings.
- [x] PDF ingestion, Whisper transcription, Piper TTS.
- [x] Text/voice/image input paths and rule-based patient context.
- [x] Research branch adds reusable retrieval engine for dense, BM25, hybrid and cross-encoder reranked retrieval.
- [x] Separate retrieval ablation, answer generation and paired speech evaluation scripts.
- [x] Research experiment protocol, paper outline and basic automated tests.
- [x] CI workflow for syntax and research utility checks.

## Must be completed locally before paper results
- [ ] Install requirements in a clean Python 3.10/3.11 virtual environment and record exact versions.
- [ ] Run Groq connectivity test and a 3-question generation pilot; investigate errors and save redacted diagnostics.
- [ ] Rebuild ChromaDB from the permitted source PDF and record PDF checksum, chunk count and ingestion settings.
- [ ] Manually verify candidate relevant chunk IDs against actual passages. Mark label status human-verified only after this review.
- [ ] Run dense, BM25, hybrid and hybrid+reranker retrieval ablations; inspect CSV errors and compare metrics.
- [ ] Record paired typed/spoken utterances with informed consent, run Whisper evaluation, and manually inspect medical term errors.
- [ ] Run no-RAG vs RAG answer experiments. Have reviewers score evidence support, relevance, completeness and safety language.
- [ ] Generate charts from actual experiment CSVs. Never create illustrative values as if measured.
- [ ] End-to-end test Gradio text, voice, image, questionnaire, Piper output, API failure and state reset flows.

## Important safety and reporting boundaries
- The emergency phrase detector is not clinical triage and is not clinically validated.
- The image input path is model-prompted interaction, not image-based retrieval or validated diagnostic interpretation.
- Patient-state extraction is rule/regex based and needs dedicated tests for negation, corrections, medicines, allergies and session isolation.
- Do not use identifiable patient records. Verify the PDF license/permission before redistribution or publication.
- Do not report clinical performance or validated answer accuracy without an appropriate study and expert review.

## Suggested order
1. Clean local install and API pilot.
2. Corpus rebuild and human relevance labeling.
3. Retrieval ablation.
4. Paired speech study.
5. Answer-quality review.
6. Application end-to-end tests.
7. Figures, paper results and literature review.
