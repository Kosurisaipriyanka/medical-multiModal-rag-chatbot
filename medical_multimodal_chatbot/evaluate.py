import json
import pandas as pd
import numpy as np
import chromadb

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from before_rag_answer import before_rag_answer
from after_rag_answer import after_rag_answer


# ============================================================
# 1. SETTINGS
# ============================================================

DATASET = "evaluation_dataset_with_chunks.json"

CHROMA_FOLDER = "chroma_db"

COLLECTION_NAME = "medical_documents"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

TOP_K = 5


# ============================================================
# 2. LOAD EVALUATION DATASET
# ============================================================

print()
print("==========================================")
print("       MEDICAL RAG EVALUATION")
print("==========================================")

print()
print("Loading evaluation dataset...")

with open(DATASET, "r", encoding="utf-8") as file:
    dataset = json.load(file)


if isinstance(dataset, dict) and "questions" in dataset:

    evaluation_questions = dataset["questions"]

else:

    raise ValueError(
        "evaluation_dataset_with_chunks.json must contain a 'questions' list."
    )


print(
    "Evaluation questions:",
    len(evaluation_questions)
)


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

print()
print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Embedding model loaded.")


# ============================================================
# 4. CONNECT TO CHROMADB
# ============================================================

print()
print("Connecting to ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=CHROMA_FOLDER
)

try:

    collection = chroma_client.get_collection(
        name=COLLECTION_NAME
    )

except Exception as e:

    raise RuntimeError(
        f"""
ChromaDB collection '{COLLECTION_NAME}' was not found.

Make sure you have already executed:

python ingest.py

Error:
{e}
"""
    )


print("ChromaDB collection loaded.")

print(
    "Collection count:",
    collection.count()
)


# ============================================================
# 5. LOAD CHROMADB IDS ONLY ONCE
# ============================================================

print()
print("Loading ChromaDB chunk IDs...")

try:

    existing_ids = set(
        collection.get(
            include=[]
        )["ids"]
    )

except Exception as e:

    raise RuntimeError(
        f"Could not load ChromaDB IDs.\nError: {e}"
    )


print(
    "Loaded",
    len(existing_ids),
    "chunk IDs."
)


# ============================================================
# 6. SEMANTIC SIMILARITY
# ============================================================

def semantic_similarity(
    generated_answer,
    reference_answer
):

    if not generated_answer:
        return None

    if not reference_answer:
        return None

    generated_embedding = embedding_model.encode(
        [generated_answer]
    )

    reference_embedding = embedding_model.encode(
        [reference_answer]
    )

    score = cosine_similarity(
        generated_embedding,
        reference_embedding
    )[0][0]

    return float(score)


# ============================================================
# 7. RETRIEVE CHUNKS FOR EVALUATION
# ============================================================

def retrieve_chunk_ids(question):

    query_embedding = (
        embedding_model
        .encode(question)
        .tolist()
    )

    results = collection.query(
        query_embeddings=[
            query_embedding
        ],
        n_results=TOP_K
    )

    ids = results.get(
        "ids",
        [[]]
    )

    if not ids:
        return []

    if not ids[0]:
        return []

    return ids[0]


# ============================================================
# 8. PRECISION@K
# ============================================================

def precision_at_k(
    retrieved_chunks,
    relevant_chunks
):

    if not retrieved_chunks:
        return 0.0

    relevant_set = set(
        relevant_chunks
    )

    retrieved_set = set(
        retrieved_chunks
    )

    relevant_retrieved = (
        retrieved_set
        .intersection(
            relevant_set
        )
    )

    precision = (
        len(relevant_retrieved)
        /
        TOP_K
    )

    return precision


# ============================================================
# 9. RECALL@K
# ============================================================

def recall_at_k(
    retrieved_chunks,
    relevant_chunks
):

    if not relevant_chunks:
        return 0.0

    relevant_set = set(
        relevant_chunks
    )

    retrieved_set = set(
        retrieved_chunks
    )

    relevant_retrieved = (
        retrieved_set
        .intersection(
            relevant_set
        )
    )

    recall = (
        len(relevant_retrieved)
        /
        len(relevant_set)
    )

    return recall


# ============================================================
# 10. F1@K
# ============================================================

def f1_at_k(
    precision,
    recall
):

    if (
        precision + recall
        == 0
    ):

        return 0.0

    return (
        2
        *
        precision
        *
        recall
        /
        (
            precision
            +
            recall
        )
    )


# ============================================================
# 11. EVALUATION
# ============================================================

results = []


for index, item in enumerate(
    evaluation_questions
):

    question = item[
        "question"
    ]

    reference_answer = item[
        "reference_answer"
    ]

    relevant_chunks = item.get(
        "relevant_chunks",
        []
    )


    print()
    print(
        "=========================================="
    )

    print(
        f"Question {index + 1}/{len(evaluation_questions)}"
    )

    print(
        "Question:",
        question
    )


    # ========================================================
    # BEFORE-RAG
    # ========================================================

    print()
    print(
        "Generating Before-RAG answer..."
    )

    before_error = ""
    try:
        before_answer = before_rag_answer(question)
        before_success = bool(before_answer and before_answer.strip() and before_answer.strip() != "No answer generated.")
        if not before_success:
            before_error = "Model returned an empty answer."
    except Exception as e:

        print(
            "Before-RAG error:"
        )

        print(e)

        before_answer = ""
        before_error = str(e)
        before_success = False


    # ========================================================
    # AFTER-RAG
    # ========================================================

    print()
    print(
        "Generating After-RAG answer..."
    )

    after_error = ""
    try:
        after_answer = after_rag_answer(question)
        after_success = bool(after_answer and after_answer.strip() and after_answer.strip() != "I could not generate an answer.")
        if not after_success:
            after_error = "Model returned an empty answer."
    except Exception as e:

        print(
            "After-RAG error:"
        )

        print(e)

        after_answer = ""
        after_error = str(e)
        after_success = False


    # ========================================================
    # SEMANTIC SIMILARITY
    # ========================================================

    before_similarity = (
        semantic_similarity(
            before_answer,
            reference_answer
        )
    )

    after_similarity = (
        semantic_similarity(
            after_answer,
            reference_answer
        )
    )


    # ========================================================
    # RETRIEVAL
    # ========================================================

    print()
    print(
        "Evaluating retrieved chunks..."
    )

    retrieved_chunks = (
        retrieve_chunk_ids(
            question
        )
    )


    print(
        "Retrieved chunks:"
    )

    for chunk in retrieved_chunks:

        print(
            " -",
            chunk
        )


    # ========================================================
    # CHECK GROUND TRUTH CHUNKS
    # ========================================================

    valid_relevant_chunks = []

    invalid_relevant_chunks = []


    for chunk in relevant_chunks:

        if chunk in existing_ids:

            valid_relevant_chunks.append(
                chunk
            )

        else:

            invalid_relevant_chunks.append(
                chunk
            )


    if invalid_relevant_chunks:

        print()
        print(
            "WARNING:"
        )

        print(
            "These relevant chunk IDs were not found in ChromaDB:"
        )

        for chunk in invalid_relevant_chunks:

            print(
                " -",
                chunk
            )


    # ========================================================
    # RETRIEVAL METRICS
    # ========================================================

    precision = precision_at_k(
        retrieved_chunks,
        valid_relevant_chunks
    )

    recall = recall_at_k(
        retrieved_chunks,
        valid_relevant_chunks
    )

    f1 = f1_at_k(
        precision,
        recall
    )


    # ========================================================
    # IMPROVEMENT
    # ========================================================

    if (
        before_similarity is not None
        and after_similarity is not None
    ):

        similarity_improvement = (
            after_similarity
            -
            before_similarity
        )

    else:

        similarity_improvement = None


    # ========================================================
    # PRINT QUESTION RESULTS
    # ========================================================

    print()

    if before_similarity is not None:

        print(
            f"Before-RAG similarity: "
            f"{before_similarity:.4f}"
        )

    else:

        print(
            "Before-RAG similarity: N/A"
        )


    if after_similarity is not None:

        print(
            f"After-RAG similarity : "
            f"{after_similarity:.4f}"
        )

    else:

        print(
            "After-RAG similarity : N/A"
        )


    if similarity_improvement is not None:

        print(
            f"Improvement          : "
            f"{similarity_improvement:.4f}"
        )

    else:

        print(
            "Improvement          : N/A"
        )


    print()

    print(
        f"Precision@{TOP_K}     : "
        f"{precision:.4f}"
    )

    print(
        f"Recall@{TOP_K}        : "
        f"{recall:.4f}"
    )

    print(
        f"F1@{TOP_K}            : "
        f"{f1:.4f}"
    )


    # ========================================================
    # STORE RESULTS
    # ========================================================

    results.append({

        "question_id":
            item.get(
                "id",
                f"Q{index + 1:02d}"
            ),

        "category":
            item.get(
                "category",
                ""
            ),

        "question":
            question,

        "reference_answer":
            reference_answer,

        "before_answer":
            before_answer,

        "after_answer":
            after_answer,

        "before_success":
            before_success,

        "before_error":
            before_error,

        "after_success":
            after_success,

        "after_error":
            after_error,

        "before_semantic_similarity":
            before_similarity,

        "after_semantic_similarity":
            after_similarity,

        "semantic_similarity_improvement":
            similarity_improvement,

        "retrieved_chunks":
            " | ".join(
                retrieved_chunks
            ),

        "relevant_chunks":
            " | ".join(
                valid_relevant_chunks
            ),

        f"precision_at_{TOP_K}":
            precision,

        f"recall_at_{TOP_K}":
            recall,

        f"f1_at_{TOP_K}":
            f1
    })


# ============================================================
# 12. CREATE RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# 13. OVERALL ANSWER GENERATION SUCCESS
# ============================================================

before_success_count = int(
    results_df[
        "before_success"
    ].sum()
)

after_success_count = int(
    results_df[
        "after_success"
    ].sum()
)


# ============================================================
# 14. VALID SEMANTIC SCORES
# ============================================================

valid_before_scores = (
    results_df[
        "before_semantic_similarity"
    ]
    .dropna()
)

valid_after_scores = (
    results_df[
        "after_semantic_similarity"
    ]
    .dropna()
)


if len(valid_before_scores) > 0:

    before_score = (
        valid_before_scores.mean()
    )

else:

    before_score = np.nan


if len(valid_after_scores) > 0:

    after_score = (
        valid_after_scores.mean()
    )

else:

    after_score = np.nan


# ============================================================
# 15. FAIR BEFORE VS AFTER COMPARISON
# ============================================================

fair_comparison = results_df[
    results_df[
        "before_semantic_similarity"
    ].notna()
    &
    results_df[
        "after_semantic_similarity"
    ].notna()
].copy()


if len(fair_comparison) > 0:

    fair_before_score = (
        fair_comparison[
            "before_semantic_similarity"
        ].mean()
    )

    fair_after_score = (
        fair_comparison[
            "after_semantic_similarity"
        ].mean()
    )

    absolute_improvement = (
        fair_after_score
        -
        fair_before_score
    )

    if fair_before_score != 0:

        percentage_improvement = (
            absolute_improvement
            /
            fair_before_score
        ) * 100

    else:

        percentage_improvement = np.nan

else:

    fair_before_score = np.nan

    fair_after_score = np.nan

    absolute_improvement = np.nan

    percentage_improvement = np.nan


# ============================================================
# 16. RETRIEVAL PERFORMANCE
# ============================================================

mean_precision = (
    results_df[
        f"precision_at_{TOP_K}"
    ]
    .mean()
)

mean_recall = (
    results_df[
        f"recall_at_{TOP_K}"
    ]
    .mean()
)

mean_f1 = (
    results_df[
        f"f1_at_{TOP_K}"
    ]
    .mean()
)


# ============================================================
# 17. PRINT FINAL RESULTS
# ============================================================

print()
print()
print(
    "=========================================="
)

print(
    "       FINAL MEDICAL RAG RESULTS"
)

print(
    "=========================================="
)

print()

print(
    "Number of questions :",
    len(results_df)
)

print()

print(
    "ANSWER GENERATION"
)

print(
    f"Before-RAG successful: "
    f"{before_success_count} / "
    f"{len(results_df)}"
)

print(
    f"After-RAG successful : "
    f"{after_success_count} / "
    f"{len(results_df)}"
)

print()

print(
    "SEMANTIC SIMILARITY"
)

if not np.isnan(before_score):

    print(
        f"Valid Before-RAG scores: "
        f"{len(valid_before_scores)}"
    )

    print(
        f"Before-RAG score : "
        f"{before_score:.4f}"
    )

else:

    print(
        "Before-RAG score : N/A"
    )


if not np.isnan(after_score):

    print(
        f"Valid After-RAG scores : "
        f"{len(valid_after_scores)}"
    )

    print(
        f"After-RAG score  : "
        f"{after_score:.4f}"
    )

else:

    print(
        "After-RAG score  : N/A"
    )


print()

print(
    "FAIR BEFORE vs AFTER COMPARISON"
)

print(
    f"Questions used: "
    f"{len(fair_comparison)}"
)


if not np.isnan(fair_before_score):

    print(
        f"Before-RAG score     : "
        f"{fair_before_score:.4f}"
    )

    print(
        f"After-RAG score      : "
        f"{fair_after_score:.4f}"
    )

    print(
        f"Absolute improvement : "
        f"{absolute_improvement:.4f}"
    )

    print(
        f"Percentage improvement: "
        f"{percentage_improvement:.2f}%"
    )

else:

    print(
        "Before-RAG score     : N/A"
    )

    print(
        "After-RAG score      : N/A"
    )

    print(
        "Absolute improvement : N/A"
    )

    print(
        "Percentage improvement: N/A"
    )


print()

print(
    "RETRIEVAL PERFORMANCE"
)

print(
    f"Precision@{TOP_K} : "
    f"{mean_precision:.4f}"
)

print(
    f"Recall@{TOP_K}    : "
    f"{mean_recall:.4f}"
)

print(
    f"F1@{TOP_K}        : "
    f"{mean_f1:.4f}"
)

print()

print(
    "=========================================="
)


# ============================================================
# 18. SAVE RESULTS
# ============================================================

OUTPUT_FILE = (
    "evaluation_results.csv"
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print()

print(
    "Results saved to:",
    OUTPUT_FILE
)

print(
    "=========================================="
)