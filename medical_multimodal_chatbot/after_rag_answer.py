import os
import re

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. ENVIRONMENT
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found in .env file."
    )

client = Groq(
    api_key=GROQ_API_KEY
)


# ============================================================
# 2. SETTINGS
# ============================================================

CHROMA_FOLDER = "chroma_db"

COLLECTION_NAME = "medical_documents"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

QWEN_MODEL = "qwen/qwen3.6-27b"

TOP_K = 5

TEMPERATURE = 0.2

MAX_COMPLETION_TOKENS = 1024


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Embedding model loaded.")


# ============================================================
# 4. CONNECT TO CHROMADB
# ============================================================

print("Connecting to ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=CHROMA_FOLDER
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print(
    "ChromaDB collection loaded."
)

print(
    "Collection count:",
    collection.count()
)


# ============================================================
# 5. MULTI-QUERY GENERATION
# ============================================================

def create_multi_queries(question):

    question = question.strip()

    queries = [

        question,

        f"medical information about {question}",

        (
            "clinical symptoms signs causes "
            "diagnosis treatment related to "
            f"{question}"
        )
    ]

    unique_queries = []

    for query in queries:

        if query not in unique_queries:

            unique_queries.append(query)

    return unique_queries


# ============================================================
# 6. RETRIEVE CONTEXT
# ============================================================

def retrieve_context(question):

    queries = create_multi_queries(
        question
    )

    retrieved_documents = []

    retrieved_metadata = []

    # --------------------------------------------------------
    # Multi-query retrieval
    # --------------------------------------------------------

    for query in queries:

        query_embedding = (
            embedding_model
            .encode(query)
            .tolist()
        )

        results = collection.query(

            query_embeddings=[
                query_embedding
            ],

            n_results=TOP_K
        )

        documents = results.get(
            "documents",
            [[]]
        )

        metadatas = results.get(
            "metadatas",
            [[]]
        )

        if not documents:
            continue

        if not documents[0]:
            continue

        for index, document in enumerate(
            documents[0]
        ):

            if not document:
                continue

            # Remove duplicate chunks
            if document in retrieved_documents:
                continue

            retrieved_documents.append(
                document
            )

            if (
                metadatas
                and metadatas[0]
                and index < len(metadatas[0])
            ):

                retrieved_metadata.append(
                    metadatas[0][index]
                )

            else:

                retrieved_metadata.append({})


    # --------------------------------------------------------
    # Limit final context
    # --------------------------------------------------------

    combined = list(
        zip(
            retrieved_documents,
            retrieved_metadata
        )
    )

    combined = combined[:TOP_K]

    if not combined:
        return ""


    # --------------------------------------------------------
    # Format context
    # --------------------------------------------------------

    context_parts = []

    for document, metadata in combined:

        document = document.strip()

        if len(document) > 1500:

            document = document[:1500]

        source = ""

        if metadata:

            source = (
                metadata.get(
                    "source",
                    ""
                )
                or
                metadata.get(
                    "file_name",
                    ""
                )
            )

            page = metadata.get(
                "page",
                None
            )

            if page is not None:

                source += (
                    f", Page {page}"
                )

        if source:

            context_parts.append(

                f"SOURCE: {source}\n"
                f"CONTENT: {document}"

            )

        else:

            context_parts.append(

                f"CONTENT: {document}"

            )


    context = (
        "\n\n---\n\n"
        .join(context_parts)
    )

    return context


# ============================================================
# 7. CLEAN RESPONSE
# ============================================================

def clean_response(text):

    if not text:
        return ""

    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    text = re.sub(
        r"<think>.*$",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    return text.strip()


# ============================================================
# 8. AFTER-RAG ANSWER
# ============================================================

def after_rag_answer(question):

    # --------------------------------------------------------
    # Retrieve medical knowledge
    # --------------------------------------------------------

    context = retrieve_context(
        question
    )

    if context:

        medical_context = (
            "RETRIEVED MEDICAL KNOWLEDGE:\n\n"
            + context
        )

    else:

        medical_context = (
            "RETRIEVED MEDICAL KNOWLEDGE:\n\n"
            "No relevant information was retrieved "
            "from the medical knowledge base."
        )


    # --------------------------------------------------------
    # System prompt
    # --------------------------------------------------------

    system_prompt = """

You are a medical information assistant.

Provide clear, accurate and simple medical
information.

Use the retrieved medical knowledge when
available.

IMPORTANT:

1. Do not provide a definitive diagnosis.

2. Do not claim that the user definitely has
a disease.

3. Do not invent information that is not
supported by the retrieved context when
the context is relevant.

4. Clearly mention when information is
insufficient.

5. Recommend professional medical evaluation
when appropriate.

6. If symptoms may indicate an emergency,
recommend urgent medical attention.

7. Do not reveal internal reasoning.

8. Use simple English.

9. Keep the response concise but informative.

"""


    # --------------------------------------------------------
    # User prompt
    # --------------------------------------------------------

    user_prompt = f"""

{medical_context}

USER QUESTION:

{question}

Answer the user's question using the
retrieved medical knowledge.

Do not provide a definitive diagnosis.
"""


    # --------------------------------------------------------
    # Qwen
    # --------------------------------------------------------

    response = client.chat.completions.create(

        model=QWEN_MODEL,

        messages=[

            {
                "role": "system",
                "content": system_prompt
            },

            {
                "role": "user",
                "content": user_prompt
            }

        ],

        reasoning_effort="none",

        reasoning_format="hidden",

        # SAME AS BEFORE-RAG
        temperature=TEMPERATURE,

        max_completion_tokens=MAX_COMPLETION_TOKENS
    )


    # --------------------------------------------------------
    # Get response
    # --------------------------------------------------------

    answer = response.choices[0].message.content

    if not answer:

        answer = (
            "I could not generate an answer."
        )

    answer = clean_response(
        answer
    )

    return answer