from sentence_transformers import CrossEncoder
from hybrid_retrieval import hybrid_search


# =========================================================
# LOAD RERANKER
# =========================================================

print("Loading reranker...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("Reranker loaded successfully.")


# =========================================================
# RERANK
# =========================================================

def rerank(query, documents):

    pairs = [
        [query, document]
        for document in documents
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    query = "influenza flu symptoms causes"

    print()
    print("=" * 80)
    print("QUERY:")
    print(query)
    print("=" * 80)

    # Get candidates from hybrid retrieval
    results = hybrid_search(
        query,
        semantic_top_k=20,
        bm25_top_k=20,
        final_top_k=10
    )

    documents = [
        result["document"]
        for result in results
    ]

    # Rerank
    ranked_results = rerank(
        query,
        documents
    )

    print()
    print("=" * 80)
    print("RERANKED RESULTS")
    print("=" * 80)

    for rank, (document, score) in enumerate(
        ranked_results,
        start=1
    ):

        print()
        print("RANK:", rank)
        print("RERANK SCORE:", score)

        print()
        print(
            document[:1200]
        )

        print("-" * 80)