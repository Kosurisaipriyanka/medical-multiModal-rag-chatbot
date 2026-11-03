import chromadb


# ============================================================
# SETTINGS
# ============================================================

CHROMA_FOLDER = "chroma_db"
COLLECTION_NAME = "medical_documents"


# ============================================================
# CONNECT TO CHROMADB
# ============================================================

client = chromadb.PersistentClient(
    path=CHROMA_FOLDER
)

collection = client.get_collection(
    name=COLLECTION_NAME
)


# ============================================================
# CHUNK IDS TO INSPECT
# ============================================================

chunk_ids = [
    "Medical_book.pdf_chunk_439",
    "Medical_book.pdf_chunk_1304",
    "Medical_book.pdf_chunk_1228",
    "Medical_book.pdf_chunk_436",
    "Medical_book.pdf_chunk_802"
]


# ============================================================
# GET CHUNKS
# ============================================================

results = collection.get(
    ids=chunk_ids,
    include=["documents", "metadatas"]
)


# ============================================================
# PRINT
# ============================================================

print()
print("==========================================")
print("CHUNK INSPECTION")
print("==========================================")


for i, chunk_id in enumerate(results["ids"]):

    print()
    print("------------------------------------------")
    print("CHUNK ID:")
    print(chunk_id)

    print()
    print("TEXT:")
    print(results["documents"][i])

    print()
    print("METADATA:")
    print(results["metadatas"][i])

    print("------------------------------------------")