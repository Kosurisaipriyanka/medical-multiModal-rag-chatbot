# Development Roadmap

This checklist is based on static inspection of the repository source. Items marked as needing local verification have not been executed in the author's environment from GitHub.

## Current components found

- [x] Gradio application in app.py
- [x] Groq client and configured Qwen model identifier
- [x] ChromaDB persistent collection access
- [x] Sentence Transformers MiniLM embedding model
- [x] PDF extraction, word chunking (350 words / 70 overlap), and Chroma upsert in ingest.py
- [x] Whisper base transcription path
- [x] Piper speech synthesis path
- [x] Text, audio and image input parameters in app.py
- [x] Patient questionnaire and state fields
- [x] Basic red-flag phrase matching before questionnaire flow
- [x] Separate hybrid BM25 + dense retrieval module
- [x] Separate cross-encoder reranker module
- [x] 30-question evaluation data file with reference answers and chunk ID labels
- [x] Before-RAG and After-RAG generation helpers
- [x] Evaluation script and CSV output
- [x] README

## Priority 0 — establish a trustworthy baseline

- [ ] Populate requirements.txt from the known-working local environment. Do not guess package versions; capture with pip freeze in the project's activated environment, then separate direct dependencies from transitive dependencies if desired.
- [ ] Confirm the local .env contains GROQ_API_KEY and is never committed.
- [ ] Run app.py locally and smoke-test text, audio, image, questionnaire, and TTS paths separately.
- [ ] Record Python version, OS, package versions, configured model ID, embedding model ID, ChromaDB version, and medical corpus version.
- [ ] Inspect actual API exceptions and response metadata in both generation helpers. The committed evaluation CSV records failed generation for all rows shown; this must be resolved before answer-quality claims are made.
- [ ] Check model availability and support for the exact request parameters reasoning_effort and reasoning_format. Do not assume they are accepted by every Groq model.
- [ ] Capture successful raw answers and errors to a local diagnostic log without including secrets or sensitive patient text.

## Priority 1 — repair and validate evaluation

- [ ] Fix the root cause of Before-RAG and After-RAG generation failure.
- [ ] Re-run generation on a small pilot (3–5 questions) first. Confirm both answers are non-empty before running all questions.
- [ ] Ensure the same model, prompt constraints, temperature, token limit and retry policy are used in before/after conditions wherever a fair comparison is intended.
- [ ] Report success/failure counts and latency, and preserve errors for diagnosis.
- [ ] Validate evaluation JSON schema, question count, unique IDs and non-empty reference answers.
- [ ] Audit relevant chunk labels. add_relevant_chunks.py currently obtains candidate labels by embedding the reference answer and retrieving nearest chunks. These are candidate labels, not independent human relevance judgments. Review them manually against the source documents; do not treat them as verified ground truth.
- [ ] Ensure evaluation retrieves using the question (or a predeclared query transformation), not reference answers. Keep reference answers out of retrieval and model inputs to avoid leakage.
- [ ] Confirm all relevant chunk IDs exist in the same corpus/index version used at evaluation time. Save corpus and ingestion version identifiers.
- [ ] Correct metric calculations and define the denominator consistently. Use ranked lists for MRR and nDCG; verify Precision@K and Recall@K against manually judged relevant passages.
- [ ] Add unit tests for metric edge cases: empty retrieved list, no relevant labels, fewer than K retrieved items, duplicate IDs, and missing IDs.
- [ ] Keep the current CSV as historical output; save corrected runs to a new timestamped or versioned file so old results are not silently overwritten.

## Priority 2 — unify retrieval methods

- [ ] Keep dense retrieval as the baseline.
- [ ] Test BM25 independently.
- [ ] Test hybrid retrieval with consistent candidate pools and a clear score-fusion method.
- [ ] Review the current hybrid_retrieval.py score normalization. Min-max normalization performed separately on top-K lists is query-dependent and can make scores difficult to compare. Consider Reciprocal Rank Fusion as a robust fusion baseline and compare fairly.
- [ ] Use stable Chroma IDs as result identifiers rather than recreating IDs from source + chunk strings.
- [ ] Preserve original ranking scores and retrieval method in result records.
- [ ] Test reranker.py on the same candidate set and same queries. It currently uses a general MS MARCO cross-encoder, not a medical-specific reranker; test its suitability rather than assuming medical relevance.
- [ ] Integrate the selected retrieval pipeline into app.py only after independent tests pass.
- [ ] Add retrieval latency and candidate-count reporting.

## Priority 3 — improve patient context

- [ ] Test extraction of symptoms, duration, severity, age, medical history, medicines and allergies.
- [ ] Fix background_information handling: current code stores the entire grouped response as medical_history and only marks medications/allergies as "None reported" for selected phrases. Positive medication/allergy statements are not reliably parsed into separate fields.
- [ ] Handle negation, corrections, unknown/not-provided values, and contradictory answers.
- [ ] Do not infer a missing field as "None".
- [ ] Confirm patient state is isolated per Gradio session and has a clear reset behavior.
- [ ] Compare the same question with and without the relevant patient profile using synthetic test cases.

## Priority 4 — emergency warning quality

- [ ] Add tests for alternative wording, spelling variations, negation, quoted/hypothetical language, and multiple symptoms.
- [ ] Have warning-sign criteria reviewed against authoritative clinical guidance by a qualified professional where feasible.
- [ ] Ensure the same safety path runs for typed and transcribed voice input; explicitly test image-only and combined inputs.
- [ ] Ensure a routine questionnaire never delays an emergency warning.
- [ ] Define fail-safe behavior and escalation wording. This prototype must not be represented as a clinically validated triage system.
- [ ] Evaluate sensitivity/recall, specificity, false negatives, false positives, under-triage and latency on a labeled set. Review every false negative.

## Priority 5 — verify multimodal paths

- [ ] Verify the exact Groq model identifier supports image input in the configured API endpoint and payload format.
- [ ] Test valid and invalid image MIME types and file size limits.
- [ ] Confirm images are processed with the intended question and relevant context; do not state that medical image diagnosis is supported without task-specific evaluation.
- [ ] Test Whisper transcription failures and whether an empty transcription is shown to the user instead of silently continuing.
- [ ] Test Piper output and handle audio generation errors without failing the text response.

## Priority 6 — software quality and reproducibility

- [ ] Add tests for text processing, patient state, safety rules, retrieval formatting and metrics.
- [ ] Add safe input validation and clear error messages for missing API key, unavailable model, missing Chroma collection and missing voice model.
- [ ] Avoid logging full patient conversations.
- [ ] Validate document ingestion against scanned/image-only PDFs; current pypdf extraction may return no text for such documents.
- [ ] Avoid re-ingestion duplicates and preserve source document identifiers, page numbers, hashes and version metadata.
- [ ] Review source document permissions before redistributing medical PDFs.

## Current evaluation interpretation

The checked-in evaluation output is not a successful answer-quality result: the CSV currently shows empty generated answers and failed flags in the rows inspected. Retrieval columns show Precision@5/Recall@5 values, but the relevance labels were automatically generated using reference-answer embeddings and need independent review. These metrics should be treated as preliminary debugging output, not validated performance.

## Recommended work order

1. Complete requirements.txt from the local working environment and verify clean installation.
2. Diagnose the API failure with a 3-question evaluation pilot.
3. Review relevance labels independently and correct evaluation leakage.
4. Re-run the complete baseline evaluation.
5. Compare dense, BM25, hybrid and reranked retrieval.
6. Improve personalization and emergency checks with tests.
7. Validate voice and image pathways and then run end-to-end tests.
