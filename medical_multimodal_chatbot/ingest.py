import os
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# =========================================================
# 1. SETTINGS
# =========================================================

DOCUMENT_FOLDER = "medical_docs"
CHROMA_FOLDER = "chroma_db"
COLLECTION_NAME = "medical_documents"

# Chunking settings
CHUNK_SIZE = 350
CHUNK_OVERLAP = 70


# =========================================================
# 2. LOAD EMBEDDING MODEL
# =========================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully.")


# =========================================================
# 3. CONNECT TO CHROMADB
# =========================================================

print("Connecting to ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=CHROMA_FOLDER
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME
)

print("ChromaDB connected successfully.")


# =========================================================
# 4. READ PDF
# =========================================================

def read_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page_number, page in enumerate(reader.pages):

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# =========================================================
# 5. SPLIT TEXT INTO OVERLAPPING CHUNKS
# =========================================================

def create_chunks(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(
            words[start:end]
        )

        if chunk.strip():

            chunks.append(chunk)

        # Move forward while keeping overlap
        start += chunk_size - overlap

    return chunks


# =========================================================
# 6. FIND PDF FILES
# =========================================================

if not os.path.exists(DOCUMENT_FOLDER):

    raise FileNotFoundError(
        f"Folder '{DOCUMENT_FOLDER}' not found."
    )


pdf_files = [
    file
    for file in os.listdir(DOCUMENT_FOLDER)
    if file.lower().endswith(".pdf")
]


if not pdf_files:

    raise FileNotFoundError(
        "No PDF files found inside medical_docs."
    )


print()
print("Found PDF files:")
print()

for file in pdf_files:

    print(" -", file)


# =========================================================
# 7. PROCESS PDF FILES
# =========================================================

documents = []
metadatas = []
ids = []


for filename in pdf_files:

    print()
    print("Processing:", filename)

    pdf_path = os.path.join(
        DOCUMENT_FOLDER,
        filename
    )

    # -----------------------------------------------------
    # Read PDF
    # -----------------------------------------------------

    text = read_pdf(pdf_path)

    if not text.strip():

        print(
            "Warning: No text found in",
            filename
        )

        continue


    # -----------------------------------------------------
    # Create chunks
    # -----------------------------------------------------

    chunks = create_chunks(text)

    print(
        "Chunks created:",
        len(chunks)
    )


    # -----------------------------------------------------
    # Store chunks
    # -----------------------------------------------------

    for index, chunk in enumerate(chunks):

        documents.append(chunk)

        metadatas.append(
            {
                "source": filename,
                "chunk": index
            }
        )

        ids.append(
            f"{filename}_chunk_{index}"
        )


# =========================================================
# 8. CHECK DOCUMENTS
# =========================================================

if not documents:

    raise ValueError(
        "No readable content was extracted from the PDF."
    )


print()
print(
    "Total documents/chunks:",
    len(documents)
)


# =========================================================
# 9. CREATE EMBEDDINGS
# =========================================================

print()
print("Creating embeddings...")
print()


embeddings = embedding_model.encode(
    documents,
    show_progress_bar=True
).tolist()


print()
print("Embeddings created successfully.")


# =========================================================
# 10. STORE DATA IN CHROMADB
# =========================================================

print()
print("Storing data in ChromaDB...")
print()


collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)


# =========================================================
# 11. FINISH
# =========================================================

print()
print("==========================================")
print("       MEDICAL RAG INGESTION COMPLETE")
print("==========================================")

print(
    "PDF files processed:",
    len(pdf_files)
)

print(
    "Total chunks:",
    len(documents)
)

print(
    "Chunk size:",
    CHUNK_SIZE,
    "words"
)

print(
    "Chunk overlap:",
    CHUNK_OVERLAP,
    "words"
)

print(
    "ChromaDB location:",
    CHROMA_FOLDER
)

print("==========================================")