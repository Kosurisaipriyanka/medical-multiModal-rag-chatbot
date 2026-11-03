import os
import base64
import mimetypes
import wave

import gradio as gr
import whisper

from dotenv import load_dotenv
from groq import Groq
from piper import PiperVoice


# =========================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =========================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY is not found in the .env file."
    )

client = Groq(api_key=api_key)


# =========================================================
# 2. LOAD WHISPER
# =========================================================

print("Loading Whisper...")

whisper_model = whisper.load_model("base")

print("Whisper loaded.")


# =========================================================
# 3. LOAD PIPER VOICE MODEL
# =========================================================

PIPER_MODEL = "en_US-lessac-medium.onnx"

if not os.path.exists(PIPER_MODEL):
    raise FileNotFoundError(
        f"{PIPER_MODEL} not found. "
        "Run: python -m piper.download_voices "
        "en_US-lessac-medium"
    )

print("Loading Piper...")

piper_voice = PiperVoice.load(PIPER_MODEL)

print("Piper loaded.")


# =========================================================
# 4. CONVERT IMAGE TO BASE64
# =========================================================

def encode_image(image_path):

    mime_type, _ = mimetypes.guess_type(image_path)

    if mime_type is None:
        mime_type = "image/jpeg"

    with open(image_path, "rb") as image_file:

        base64_image = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    return f"data:{mime_type};base64,{base64_image}"


# =========================================================
# 5. VOICE → TEXT USING WHISPER
# =========================================================

def transcribe_audio(audio_path):

    if audio_path is None:
        return ""

    print("Transcribing audio...")

    result = whisper_model.transcribe(audio_path)

    return result["text"].strip()


# =========================================================
# 6. CLEAN MODEL RESPONSE
# =========================================================

def clean_response(answer):

    if not answer:
        return ""

    if "<think>" in answer and "</think>" in answer:

        answer = answer.split("</think>", 1)[1]

    elif "<think>" in answer:

        answer = answer.split("<think>", 1)[0]

    return answer.strip()


# =========================================================
# 7. TEXT → SPEECH USING PIPER
# =========================================================

def text_to_speech(text):

    if not text:
        return None

    output_file = "response.wav"

    with wave.open(output_file, "wb") as wav_file:

        piper_voice.synthesize_wav(
            text,
            wav_file
        )

    return output_file


# =========================================================
# 8. MAIN CHATBOT FUNCTION
# =========================================================

def chatbot(message, audio, image):

    # -----------------------------------------------------
    # VOICE → TEXT
    # -----------------------------------------------------

    voice_text = transcribe_audio(audio)

    if voice_text:

        if message:

            message = message + "\n" + voice_text

        else:

            message = voice_text


    # -----------------------------------------------------
    # CHECK USER INPUT
    # -----------------------------------------------------

    if not message:

        if image:

            message = "Please describe this image."

        else:

            return (
                "Please enter a question or record your voice.",
                None
            )


    # -----------------------------------------------------
    # PREPARE TEXT CONTENT
    # -----------------------------------------------------

    content = [
        {
            "type": "text",
            "text": message
        }
    ]


    # -----------------------------------------------------
    # ADD IMAGE IF PROVIDED
    # -----------------------------------------------------

    if image:

        image_data = encode_image(image)

        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": image_data
                }
            }
        )


    # -----------------------------------------------------
    # SEND REQUEST TO QWEN THROUGH GROQ
    # -----------------------------------------------------

    response = client.chat.completions.create(

        model="qwen/qwen3.6-27b",

        messages=[

            {
                "role": "system",
                "content": (
                    "You are a helpful medical AI assistant. "
                    "Analyze uploaded images carefully and "
                    "describe only what is visually observable. "
                    "Provide general medical information when "
                    "useful. "
                    "Do not provide a definitive diagnosis. "
                    "Do not reveal internal reasoning. "
                    "Keep answers clear and concise. "
                    "Recommend consulting a qualified healthcare "
                    "professional when appropriate."
                )
            },

            {
                "role": "user",
                "content": content
            }
        ],

        # -------------------------------------------------
        # IMPORTANT FOR EXPERIMENTAL CONTROL
        # Same temperature as After-RAG
        # -------------------------------------------------

        temperature=0.2,

        max_completion_tokens=512
    )


    # =====================================================
    # GET AI RESPONSE
    # =====================================================

    answer = response.choices[0].message.content

    answer = clean_response(answer)


    # =====================================================
    # CONVERT ANSWER TO SPEECH
    # =====================================================

    audio_response = text_to_speech(answer)


    # =====================================================
    # RETURN TEXT + AUDIO
    # =====================================================

    return answer, audio_response


# =========================================================
# 9. GRADIO INTERFACE
# =========================================================

demo = gr.Interface(

    fn=chatbot,

    inputs=[

        gr.Textbox(
            label="Your Question",
            placeholder="Type your question or use voice..."
        ),

        gr.Audio(
            sources=["microphone"],
            type="filepath",
            label="Record Your Question"
        ),

        gr.Image(
            type="filepath",
            label="Upload Image"
        )
    ],

    outputs=[

        gr.Textbox(
            label="AI Response"
        ),

        gr.Audio(
            label="Voice Response",
            type="filepath",
            autoplay=True
        )
    ],

    title="Medical Multimodal AI Chatbot (Before RAG)",

    description=(
        "Ask a question using text or voice and optionally "
        "upload an image."
    )
)


# =========================================================
# 10. LAUNCH APPLICATION
# =========================================================

demo.launch()