import os
import re
import base64
import mimetypes
import wave
import uuid

import gradio as gr
import whisper
import chromadb

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from piper import PiperVoice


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

PIPER_MODEL = "en_US-lessac-medium.onnx"

TOP_K = 5


# ============================================================
# 3. LOAD WHISPER
# ============================================================

print("Loading Whisper...")

whisper_model = whisper.load_model(
    "base"
)

print("Whisper loaded successfully.")


# ============================================================
# 4. LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Embedding model loaded successfully.")


# ============================================================
# 5. CONNECT TO CHROMADB
# ============================================================

print("Connecting to ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=CHROMA_FOLDER
)

try:

    collection = chroma_client.get_collection(
        name=COLLECTION_NAME
    )

    print("ChromaDB collection loaded.")

    print(
        "Collection count:",
        collection.count()
    )

except Exception as e:

    raise RuntimeError(
        f"""
ChromaDB collection '{COLLECTION_NAME}' was not found.

Please run:

python ingest.py

Error:
{e}
"""
    )


# ============================================================
# 6. LOAD PIPER
# ============================================================

print("Loading Piper...")

if not os.path.exists(PIPER_MODEL):

    raise FileNotFoundError(
        f"""
Piper model not found:

{PIPER_MODEL}

Install it using:

python -m piper.download_voices en_US-lessac-medium
"""
    )

piper_voice = PiperVoice.load(
    PIPER_MODEL
)

print("Piper loaded successfully.")


# ============================================================
# 7. IMAGE → BASE64
# ============================================================

def encode_image(image_path):

    if not image_path:
        return None

    mime_type, _ = mimetypes.guess_type(
        image_path
    )

    if mime_type is None:
        mime_type = "image/jpeg"

    with open(
        image_path,
        "rb"
    ) as image_file:

        encoded = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    return (
        f"data:{mime_type};base64,{encoded}"
    )


# ============================================================
# 8. VOICE → TEXT
# ============================================================

def transcribe_audio(audio_path):

    if not audio_path:
        return ""

    try:

        print("Transcribing voice...")

        result = whisper_model.transcribe(
            audio_path,
            fp16=False
        )

        text = result.get(
            "text",
            ""
        ).strip()

        print(
            "Voice text:",
            text
        )

        return text

    except Exception as e:

        print(
            "Whisper error:",
            e
        )

        return ""


# ============================================================
# 9. CLEAN RESPONSE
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

    text = re.sub(
        r"^\s*#{1,6}\s*",
        "",
        text,
        flags=re.MULTILINE
    )

    text = text.replace(
        "**",
        ""
    )

    text = text.replace(
        "```",
        ""
    )

    text = re.sub(
        r"\n\s*\n\s*\n+",
        "\n\n",
        text
    )

    return text.strip()


# ============================================================
# 10. MULTI-QUERY GENERATION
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

            unique_queries.append(
                query
            )

    return unique_queries


# ============================================================
# 11. RAG RETRIEVAL
# ============================================================

def retrieve_context(question):

    print()
    print("Starting RAG retrieval...")

    queries = create_multi_queries(
        question
    )

    retrieved_documents = []

    retrieved_metadata = []


    # --------------------------------------------------------
    # MULTI-QUERY SEARCH
    # --------------------------------------------------------

    for query in queries:

        print(
            "Searching:",
            query
        )

        # Create embedding
        query_embedding = (
            embedding_model
            .encode(query)
            .tolist()
        )


        # Search ChromaDB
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


            # Avoid duplicate chunks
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

                retrieved_metadata.append(
                    {}
                )


    # --------------------------------------------------------
    # LIMIT FINAL CONTEXT
    # --------------------------------------------------------

    combined = list(
        zip(
            retrieved_documents,
            retrieved_metadata
        )
    )

    combined = combined[:TOP_K]


    if not combined:

        print(
            "No relevant documents found."
        )

        return ""


    # --------------------------------------------------------
    # FORMAT CONTEXT
    # --------------------------------------------------------

    context_parts = []


    for document, metadata in combined:

        document = document.strip()


        # Keep prompt small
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


    print(
        "Retrieved chunks:",
        len(combined)
    )


    return context


# ============================================================
# 12. TEXT → SPEECH
# ============================================================

def text_to_speech(text):

    if not text:
        return None

    try:

        output_file = os.path.abspath(
            f"response_{uuid.uuid4().hex}.wav"
        )


        with wave.open(
            output_file,
            "wb"
        ) as wav_file:

            piper_voice.synthesize_wav(
                text,
                wav_file
            )


        return output_file


    except Exception as e:

        print(
            "Piper error:",
            e
        )

        return None


# ============================================================
# 13. MAIN RAG CHATBOT
# ============================================================

def chatbot(
    question,
    audio,
    image
):

    try:

        # ----------------------------------------------------
        # VOICE → TEXT
        # ----------------------------------------------------

        voice_text = transcribe_audio(
            audio
        )


        # ----------------------------------------------------
        # COMBINE USER INPUT
        # ----------------------------------------------------

        parts = []


        if question:

            parts.append(
                question.strip()
            )


        if voice_text:

            parts.append(
                voice_text.strip()
            )


        user_message = " ".join(
            parts
        ).strip()


        # ----------------------------------------------------
        # IMAGE ONLY
        # ----------------------------------------------------

        if not user_message and image:

            user_message = (
                "Please analyze the uploaded "
                "medical image and describe "
                "the visible findings."
            )


        # ----------------------------------------------------
        # CHECK INPUT
        # ----------------------------------------------------

        if not user_message:

            return (
                "Please enter a question, "
                "record your voice, or upload "
                "an image.",
                None,
                "⚠️ No input provided."
            )


        print()
        print(
            "===================================="
        )

        print(
            "USER QUESTION:"
        )

        print(
            user_message
        )


        # ====================================================
        # RAG RETRIEVAL
        # ====================================================

        context = retrieve_context(
            user_message
        )


        # ====================================================
        # SYSTEM PROMPT
        # ====================================================

        system_prompt = """

You are a medical information assistant.

Provide clear, accurate and simple medical
information.

Use the retrieved medical knowledge when
available.

IMPORTANT:

1. Do not provide a definitive diagnosis.

2. Do not claim that the user definitely has
a disease based only on symptoms.

3. Explain possible medical conditions carefully.

4. Use the retrieved medical information
as the primary source.

5. Do not invent information that is not
supported by the retrieved context when
the context is relevant.

6. Clearly mention when information is
insufficient.

7. Recommend professional medical evaluation
when appropriate.

8. If symptoms may indicate an emergency,
recommend urgent medical attention.

9. Do not reveal internal reasoning.

10. Do not output <think> sections.

11. Use simple English.

12. Do not mention RAG, embeddings,
ChromaDB, prompts or internal implementation.

13. Do not claim to be a doctor.

14. Keep the response concise but informative.
"""


        # ====================================================
        # MEDICAL CONTEXT
        # ====================================================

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


        # ====================================================
        # USER PROMPT
        # ====================================================

        user_prompt = f"""

{medical_context}


USER QUESTION:

{user_message}


Answer the user's question using the
retrieved medical knowledge.

Do not provide a definitive diagnosis.
"""


        # ====================================================
        # MULTIMODAL CONTENT
        # ====================================================

        user_content = [

            {
                "type": "text",
                "text": user_prompt
            }

        ]


        # ----------------------------------------------------
        # ADD IMAGE
        # ----------------------------------------------------

        if image:

            image_data = encode_image(
                image
            )


            if image_data:

                user_content.append(

                    {
                        "type": "image_url",

                        "image_url": {

                            "url": image_data

                        }

                    }

                )


        # ====================================================
        # QWEN
        # ====================================================

        print()
        print(
            "Sending request to Qwen..."
        )


        response = client.chat.completions.create(

            model=QWEN_MODEL,

            messages=[

                {
                    "role": "system",
                    "content": system_prompt
                },

                {
                    "role": "user",
                    "content": user_content
                }

            ],

            reasoning_effort="none",

            reasoning_format="hidden",

            temperature=0.2,

            max_completion_tokens=512
            

        )


        # ====================================================
        # RESPONSE
        # ====================================================

        answer = (
            response
            .choices[0]
            .message
            .content
        )


        if not answer:

            answer = (
                "I could not generate an answer. "
                "Please try again."
            )


        answer = clean_response(
            answer
        )


        print()
        print(
            "ANSWER:"
        )

        print(
            answer
        )

        print(
            "===================================="
        )


        # ====================================================
        # TEXT → SPEECH
        # ====================================================

        voice_response = text_to_speech(
            answer
        )


        return (

            answer,

            voice_response,

            "✅ RAG response generated."

        )


    except Exception as e:

        print()
        print(
            "ERROR:"
        )

        print(
            str(e)
        )


        return (

            "An error occurred while "
            "processing your request.",

            None,

            f"❌ Error: {str(e)}"

        )


# ============================================================
# 14. GRADIO UI
# ============================================================

with gr.Blocks(

    title="Medical RAG Chatbot"

) as demo:


    gr.Markdown(

        """
# 🩺 Medical RAG Chatbot

Medical information assistant using:

📚 Medical Book  
🔎 Multi-Query Retrieval  
🧠 Sentence Transformers  
🗄️ ChromaDB  
🤖 Qwen 3.6 27B  
🎤 Whisper  
🖼️ Medical Images  
🔊 Piper TTS
"""

    )


    # ========================================================
    # QUESTION
    # ========================================================

    question = gr.Textbox(

        label="Your Question",

        placeholder=(
            "Example: What are the symptoms of diabetes?"
        ),

        lines=3

    )


    # ========================================================
    # VOICE
    # ========================================================

    audio = gr.Audio(

        sources=["microphone"],

        type="filepath",

        label="🎤 Voice Input"

    )


    # ========================================================
    # IMAGE
    # ========================================================

    image = gr.Image(

        type="filepath",

        label="🖼️ Optional Medical Image"

    )


    # ========================================================
    # BUTTON
    # ========================================================

    send_button = gr.Button(

        "🩺 Ask",

        variant="primary"

    )


    # ========================================================
    # RESPONSE
    # ========================================================

    answer = gr.Markdown(

        label="Medical Response"

    )


    # ========================================================
    # VOICE RESPONSE
    # ========================================================

    voice_response = gr.Audio(

        label="🔊 Voice Response",

        type="filepath",

        autoplay=True

    )


    # ========================================================
    # STATUS
    # ========================================================

    status = gr.Textbox(

        label="Status",

        interactive=False

    )


    # ========================================================
    # EVENT
    # ========================================================

    send_button.click(

        fn=chatbot,

        inputs=[

            question,

            audio,

            image

        ],

        outputs=[

            answer,

            voice_response,

            status

        ]

    )


# ============================================================
# 15. START
# ============================================================

if __name__ == "__main__":

    print()
    print(
        "=============================================="
    )

    print(
        " MEDICAL RAG CHATBOT"
    )

    print(
        "=============================================="
    )

    print(
        "Medical Book : ENABLED"
    )

    print(
        "Embeddings   : ENABLED"
    )

    print(
        "Multi-Query  : ENABLED"
    )

    print(
        "ChromaDB     : ENABLED"
    )

    print(
        "Qwen         : ENABLED"
    )

    print(
        "Whisper      : ENABLED"
    )

    print(
        "Piper        : ENABLED"
    )

    print(
        "Image Input  : ENABLED"
    )

    print(
        "=============================================="
    )

    demo.launch()