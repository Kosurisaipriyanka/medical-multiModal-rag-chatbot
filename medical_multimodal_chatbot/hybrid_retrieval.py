import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import re


# =========================================================
# 1. SETTINGS
# =========================================================

CHROMA_FOLDER = "chroma_db"
COLLECTION_NAME = "medical_documents"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

SEMANTIC_TOP_K = 10
BM25_TOP_K = 10
FINAL_TOP_K = 5

SEMANTIC_WEIGHT = 0.6
BM25_WEIGHT = 0.4


# =========================================================
# 2. LOAD EMBEDDING MODEL
# =========================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME
)

print("Embedding model loaded successfully.")


# =========================================================
# 3. CONNECT TO CHROMADB
# =========================================================

print("Connecting to ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=CHROMA_FOLDER
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print("ChromaDB connected successfully.")


# =========================================================
# 4. LOAD ALL DOCUMENTS FROM CHROMADB
# =========================================================

print("Loading documents from ChromaDB...")

data = collection.get(
    include=[
        "documents",
        "metadatas"
    ]
)

documents = data["documents"]
metadatas = data["metadatas"]

print(
    "Documents loaded:",
    len(documents)
)


# =========================================================
# 5. TOKENIZATION FOR BM25
# =========================================================

def tokenize(text):
    """
    Convert text into lowercase word tokens.
    """

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


# =========================================================
# 6. CREATE BM25 INDEX
# =========================================================

print("Creating BM25 index...")

tokenized_documents = [
    tokenize(document)
    for document in documents
]

bm25 = BM25Okapi(
    tokenized_documents
)

print("BM25 index created successfully.")


# =========================================================
# 7. NORMALIZE SCORES
# =========================================================

def normalize_scores(scores):
    """
    Min-max normalization.
    Converts scores approximately into 0-1 range.
    """

    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if max_score == min_score:
        return [1.0 for _ in scores]

    return [
        (score - min_score) /
        (max_score - min_score)
        for score in scores
    ]


# =========================================================
# 8. SEMANTIC SEARCH
# =========================================================

def semantic_search(query, top_k=SEMANTIC_TOP_K):

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    results = collection.query(
        query_embeddings=[
            query_embedding
        ],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    semantic_results = []

    for i in range(
        len(results["documents"][0])
    ):

        semantic_results.append({
            "document": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return semantic_results


# =========================================================
# 9. BM25 SEARCH
# =========================================================

def bm25_search(query, top_k=BM25_TOP_K):

    query_tokens = tokenize(query)

    scores = bm25.get_scores(
        query_tokens
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    bm25_results = []

    for index in ranked_indices:

        bm25_results.append({
            "document": documents[index],
            "metadata": metadatas[index],
            "bm25_score": float(scores[index])
        })

    return bm25_results


# =========================================================
# 10. HYBRID SEARCH
# =========================================================

def hybrid_search(
    query,
    semantic_top_k=SEMANTIC_TOP_K,
    bm25_top_k=BM25_TOP_K,
    final_top_k=FINAL_TOP_K
):

    # -----------------------------------------------------
    # Semantic retrieval
    # -----------------------------------------------------

    semantic_results = semantic_search(
        query,
        semantic_top_k
    )

    # -----------------------------------------------------
    # BM25 retrieval
    # -----------------------------------------------------

    bm25_results = bm25_search(
        query,
        bm25_top_k
    )

    # -----------------------------------------------------
    # Normalize BM25 scores
    # -----------------------------------------------------

    bm25_scores = [
        result["bm25_score"]
        for result in bm25_results
    ]

    normalized_bm25 = normalize_scores(
        bm25_scores
    )

    for result, score in zip(
        bm25_results,
        normalized_bm25
    ):
        result["normalized_bm25"] = score

    # -----------------------------------------------------
    # Normalize semantic distance
    #
    # Chroma distance:
    # smaller = better
    # -----------------------------------------------------

    semantic_distances = [
        result["distance"]
        for result in semantic_results
    ]

    if semantic_distances:

        max_distance = max(
            semantic_distances
        )

        min_distance = min(
            semantic_distances
        )

        if max_distance == min_distance:

            normalized_semantic = [
                1.0
                for _ in semantic_distances
            ]

        else:

            normalized_semantic = [
                (
                    max_distance - distance
                ) /
                (
                    max_distance -
                    min_distance
                )
                for distance in semantic_distances
            ]

    else:

        normalized_semantic = []

    # -----------------------------------------------------
    # Store combined results
    # -----------------------------------------------------

    combined = {}

    # -----------------------------------------------------
    # Add semantic results
    # -----------------------------------------------------

    for result, score in zip(
        semantic_results,
        normalized_semantic
    ):

        chunk_id = (
            result["metadata"]["source"]
            + "_"
            + str(
                result["metadata"]["chunk"]
            )
        )

        combined[chunk_id] = {

            "document": result["document"],

            "metadata": result["metadata"],

            "semantic_score": score,

            "bm25_score": 0.0
        }

    # -----------------------------------------------------
    # Add BM25 results
    # -----------------------------------------------------

    for result in bm25_results:

        chunk_id = (
            result["metadata"]["source"]
            + "_"
            + str(
                result["metadata"]["chunk"]
            )
        )

        if chunk_id not in combined:

            combined[chunk_id] = {

                "document": result["document"],

                "metadata": result["metadata"],

                "semantic_score": 0.0,

                "bm25_score":
                    result["normalized_bm25"]
            }

        else:

            combined[chunk_id][
                "bm25_score"
            ] = result[
                "normalized_bm25"
            ]

    # -----------------------------------------------------
    # Calculate hybrid score
    # -----------------------------------------------------

    for result in combined.values():

        result["hybrid_score"] = (

            SEMANTIC_WEIGHT *
            result["semantic_score"]

            +

            BM25_WEIGHT *
            result["bm25_score"]
        )

    # -----------------------------------------------------
    # Sort by hybrid score
    # -----------------------------------------------------

    ranked_results = sorted(
        combined.values(),
        key=lambda x:
            x["hybrid_score"],
        reverse=True
    )

    return ranked_results[
        :final_top_k
    ]


# =========================================================
# 11. TEST
# =========================================================

if __name__ == "__main__":

    queries = [

        "fever causes fever definition fever symptoms",

        "influenza flu symptoms causes",

        "headache causes headache symptoms"
    ]

    for query in queries:

        print()
        print("=" * 80)

        print(
            "HYBRID SEARCH:"
        )

        print(query)

        print("=" * 80)

        results = hybrid_search(
            query
        )

        for rank, result in enumerate(
            results,
            start=1
        ):

            print()
            print(
                f"RANK: {rank}"
            )

            print(
                "HYBRID SCORE:",
                result["hybrid_score"]
            )

            print(
                "SEMANTIC SCORE:",
                result["semantic_score"]
            )

            print(
                "BM25 SCORE:",
                result["bm25_score"]
            )

            print(
                "METADATA:",
                result["metadata"]
            )

            print(
                "CONTENT:"
            )

            print(
                result["document"][:1500]
            )

            print()