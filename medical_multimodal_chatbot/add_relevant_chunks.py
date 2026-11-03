import json
import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# SETTINGS
# ============================================================

DATASET = "evaluation_dataset.json"

CHROMA_FOLDER = "chroma_db"

COLLECTION_NAME = "medical_documents"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

NUMBER_OF_RELEVANT_CHUNKS = 3


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("==========================================")
print("ADDING RELEVANT CHUNKS")
print("==========================================")

with open(
    DATASET,
    "r",
    encoding="utf-8"
) as file:

    dataset = json.load(file)


questions = dataset["questions"]

print(
    "Questions:",
    len(questions)
)


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print()
print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Embedding model loaded.")


# ============================================================
# CONNECT TO CHROMADB
# ============================================================

print()
print("Connecting to ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=CHROMA_FOLDER
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print(
    "ChromaDB chunks:",
    collection.count()
)


# ============================================================
# PROCESS EACH QUESTION
# ============================================================

for index, item in enumerate(questions):

    question_id = item["id"]

    question = item["question"]

    reference_answer = item["reference_answer"]

    print()
    print("------------------------------------------")
    print(
        f"{index + 1}/{len(questions)} - {question_id}"
    )
    print(
        "Question:",
        question
    )

    # --------------------------------------------------------
    # Use reference answer as retrieval query
    # --------------------------------------------------------

    query_embedding = (
        embedding_model
        .encode(reference_answer)
        .tolist()
    )

    # --------------------------------------------------------
    # Retrieve candidate relevant chunks
    # --------------------------------------------------------

    results = collection.query(

        query_embeddings=[
            query_embedding
        ],

        n_results=NUMBER_OF_RELEVANT_CHUNKS
    )

    ids = results.get(
        "ids",
        [[]]
    )

    if ids and ids[0]:

        relevant_chunks = ids[0]

    else:

        relevant_chunks = []

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    item["relevant_chunks"] = relevant_chunks

    print(
        "Relevant chunks:"
    )

    for chunk in relevant_chunks:

        print(
            " -",
            chunk
        )


# ============================================================
# SAVE NEW DATASET
# ============================================================

OUTPUT_FILE = "evaluation_dataset_with_chunks.json"

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        dataset,
        file,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# FINISH
# ============================================================

print()
print("==========================================")
print("COMPLETED")
print("==========================================")

print(
    "Questions processed:",
    len(questions)
)

print(
    "Output:",
    OUTPUT_FILE
)

print("==========================================")