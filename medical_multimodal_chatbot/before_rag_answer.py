import os

from dotenv import load_dotenv
from groq import Groq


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
# 2. MODEL SETTINGS
# ============================================================

QWEN_MODEL = "qwen/qwen3.6-27b"

TEMPERATURE = 0.2

MAX_COMPLETION_TOKENS = 1024


# ============================================================
# 3. BEFORE-RAG ANSWER
# ============================================================

def before_rag_answer(question):

    response = client.chat.completions.create(

        model=QWEN_MODEL,

        messages=[

            {
                "role": "system",

                "content": (
                    "You are a helpful medical AI assistant. "

                    "Provide clear, accurate and simple "
                    "general medical information. "

                    "Do not provide a definitive diagnosis. "

                    "Do not claim that the user definitely "
                    "has a disease. "

                    "Do not reveal internal reasoning. "

                    "Use simple English. "

                    "Keep answers concise but informative."
                )
            },

            {
                "role": "user",

                "content": question
            }

        ],

        # IMPORTANT:
        # Same temperature as After-RAG
        temperature=TEMPERATURE,

        max_completion_tokens=MAX_COMPLETION_TOKENS
    )

    answer = response.choices[0].message.content

    if not answer:
        return "No answer generated."

    return answer.strip()