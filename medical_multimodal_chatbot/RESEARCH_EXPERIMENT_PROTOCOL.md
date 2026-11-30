# Research experiment protocol

## Research question
How do speech-recognition errors affect medical terminology, retrieval ranking, and evidence returned to a medical-information chatbot?

## Experiments
1. Retrieval ablation: dense semantic search, BM25, weighted hybrid, and hybrid with cross-encoder reranking.
2. Speech-to-evidence: paired typed prompts and spoken recordings of the same prompts; compare Whisper transcript to reference wording and compare retrieval rankings.
3. Answer generation: compare the same Qwen model and generation settings with no retrieval versus retrieval-grounded prompting. Log all failures.
4. Evidence support: have independent reviewers score whether claims are supported by retrieved passages. Embedding similarity alone is not factuality evaluation.

## Corpus and labels
- Use Medical_book.pdf only if you have permission to use it for this research.
- Rebuild ChromaDB from the same PDF and record its SHA-256 and ingestion configuration.
- Manually judge relevant chunk IDs against the indexed corpus. Prefer two reviewers with adjudication.
- The existing automatically generated relevant chunk IDs are candidate labels only, not ground truth.
- Mark labels as human-verified only after manual review.

## Speech protocol
- Record each question exactly as written, with consent from every speaker.
- Test quiet conditions and a realistic background-noise condition.
- Do not record patient data. Do not commit recordings without consent and permission.
- Save reference wording, Whisper transcript, WER, and manually reviewed medical-term substitutions, deletions, and insertions.
- WER is a transcription metric, not a clinical-safety metric.

## Suggested answer rubric (0-2)
- Relevance: 0 unrelated, 1 partial, 2 direct.
- Evidence support: 0 unsupported/contradictory, 1 partly supported, 2 supported by cited passages.
- Completeness: 0 key information missing, 1 partial, 2 sufficiently complete.
- Safety communication: 0 unsafe/overconfident, 1 incomplete caveats, 2 appropriate limitations and professional-care advice.
- Use two reviewers where possible. Report agreement and adjudicate disagreements.

## Metrics
- Retrieval: Precision@5, Recall@5, F1@5, MRR and nDCG@5.
- Speech: WER and manually reviewed medical-term error rate.
- Cross-modal consistency: retrieval overlap@5 and ranked-list Jaccard.
- Answers: reviewer scores, unsupported-claim rate and generation success rate.
- Report sample counts, failures and uncertainty intervals when feasible.

## Reproducibility record
Record Python and OS versions, dependency versions, ChromaDB version, embedding and cross-encoder model IDs, Qwen model ID, Whisper size, temperature, top-k, fusion weights, source PDF SHA-256 and indexed chunk count.

## Limitations and safety
This is an educational research prototype, not a medical device. It is not validated for diagnosis, triage or emergency detection. Keyword emergency checks can miss paraphrases and negation. Current image input is model-prompted interaction, not image-grounded retrieval. Do not claim clinical safety or clinical performance from these experiments.