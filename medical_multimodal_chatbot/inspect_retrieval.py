import chromadb
from sentence_transformers import SentenceTransformer


CHROMA_FOLDER = "chroma_db"
COLLECTION_NAME = "medical_documents"

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path=CHROMA_FOLDER
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

questions = [
    "fever causes fever definition fever symptoms",
    "influenza flu symptoms causes",
    "headache causes headache symptoms"
]


for question in questions:

    print()
    print("=" * 100)
    print("SEARCH:")
    print(question)
    print("=" * 100)

    embedding = embedding_model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=10
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    ids = results["ids"][0]
    distances = results["distances"][0]

    for i in range(len(documents)):

        print()
        print("-" * 100)

        print("RANK:", i + 1)
        print("ID:", ids[i])
        print("DISTANCE:", distances[i])
        print("METADATA:", metadatas[i])

        print()
        print("CONTENT:")

        print(documents[i][:2000])