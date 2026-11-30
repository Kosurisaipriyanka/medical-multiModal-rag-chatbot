"""Quick Groq/Qwen connectivity check before running the full evaluation."""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit(
        "GROQ_API_KEY is missing. Add it to medical_multimodal_chatbot/.env "
        "and do not commit that file."
    )

model = os.getenv("GROQ_MODEL", "qwen/qwen3.6-27b")
client = Groq(api_key=api_key)

print(f"Testing Groq model: {model}")
try:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Reply briefly in simple English."},
            {"role": "user", "content": "Say: Groq connection successful."},
        ],
        temperature=0.2,
        max_completion_tokens=128,
    )
    answer = response.choices[0].message.content
    if not answer or not answer.strip():
        raise RuntimeError("The API request succeeded but returned an empty message.")
    print("\nSUCCESS")
    print(answer.strip())
except Exception as exc:
    print("\nFAILED")
    print(f"{type(exc).__name__}: {exc}")
    raise
