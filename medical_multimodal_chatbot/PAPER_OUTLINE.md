# Paper outline and writing template

## Proposed title
From Speech to Evidence: Measuring Cross-Modal Error Propagation in a Medical Retrieval-Augmented Chatbot

## Abstract (write after experiments)
Background: Medical information chatbots increasingly accept speech as well as text, but speech recognition errors may change the evidence retrieved by a retrieval-augmented generation (RAG) system.
Objective: Measure how transcription differences affect medical terminology, retrieval results, and evidence-grounded answer generation.
Methods: Describe the source corpus, manually reviewed question set, Whisper configuration, dense/BM25/hybrid/reranking methods, Qwen model settings, and independent answer-review rubric.
Results: Report only measured sample sizes, WER, retrieval metrics, answer-review scores, error counts, and uncertainty estimates. Do not fill this section with expected or illustrative numbers.
Conclusion: State what the measured experiments support and identify limits in corpus coverage, model configuration, sample size, language, and clinical validity.

## 1. Introduction
Motivate accessibility through speech and the importance of reliable evidence retrieval in medical-information systems. Define the research gap narrowly: the effect of speech recognition errors on downstream evidence retrieval, not a claim that no medical multimodal chatbot exists.

## 2. Related work
Review medical RAG, speech recognition in health-related language, multimodal medical assistants, and evaluation of retrieval-grounded generation. Search IEEE Xplore, PubMed, Scopus, Web of Science, ACM Digital Library, arXiv, and Google Scholar. Record search strings, dates, inclusion criteria, and exclusions.

## 3. System architecture
Describe user text/audio input, Whisper transcription, retrieval engine, medical-document chunks, Qwen answer generation, and optional Piper speech output. Explain the image path accurately: current image input is model prompt input, not retrieved image evidence.

## 4. Methods
Describe corpus origin and permission, PDF parsing and chunking, embedding model, BM25 tokenization, fusion weights, reranker model, top-k, question construction, manual relevance annotation, speech recording protocol, and answer scoring rubric. Preserve exact software and model versions.

## 5. Experimental design
Experiment A: dense vs BM25 vs hybrid vs hybrid+reranker. Experiment B: paired typed vs spoken questions and transcription error propagation. Experiment C: no-RAG vs RAG answers with blinded evidence-support review.

## 6. Results
Insert actual tables and figures from the committed CSV files. Include failed generations and missing audio as failures, not silently excluded observations. Provide per-question and aggregate values.

## 7. Discussion
Interpret effects, discuss cases where retrieval rankings change, analyze medical terminology errors, compare results to prior work, and avoid causal or clinical claims beyond the experimental design.

## 8. Limitations and ethics
Discuss the single-source corpus, small sample, language/accent coverage, automatic versus human labels, model/API variability, non-clinical validation, data permissions, privacy, and limited keyword safety rules.

## 9. Conclusion
Summarize only demonstrated findings and future work.

## Tables and figures to prepare
- Table 1: corpus and evaluation question characteristics.
- Table 2: dense/BM25/hybrid/reranked retrieval metrics.
- Table 3: paired speech WER and retrieval overlap.
- Table 4: reviewer scores and unsupported-claim counts.
- Figure 1: system architecture.
- Figure 2: retrieval metrics by strategy.
- Figure 3: WER versus retrieval overlap.
- Figure 4: answer evidence-support distribution.

## Publication integrity
Do not fabricate values, overstate novelty, describe provisional relevance labels as expert-verified, or claim clinical effectiveness. Report negative and null findings. Confirm source-PDF licensing and institutional ethics requirements before submitting.