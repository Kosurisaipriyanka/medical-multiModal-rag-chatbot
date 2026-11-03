import os
import re
import base64
import mimetypes
import wave
import uuid
import time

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


# ============================================================
# 3. LOAD WHISPER
# ============================================================

print()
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
# 5. CHROMADB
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

    # Remove <think>...</think>
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    # Remove unfinished <think>
    text = re.sub(
        r"<think>.*$",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    # Remove markdown headings
    text = re.sub(
        r"^\s*#{1,6}\s*",
        "",
        text,
        flags=re.MULTILINE
    )

    # Remove bold/italic markdown
    text = text.replace(
        "**",
        ""
    )

    text = text.replace(
        "***",
        ""
    )

    text = text.replace(
        "__",
        ""
    )

    text = text.replace(
        "___",
        ""
    )

    text = text.replace(
        "```",
        ""
    )

    # Remove excessive blank lines
    text = re.sub(
        r"\n\s*\n\s*\n+",
        "\n\n",
        text
    )

    return text.strip()


# ============================================================
# 10. INITIAL PATIENT STATE
# ============================================================

def new_patient_state():

    return {

        "main_symptom": None,

        "duration": None,

        "temperature": None,

        "severity": None,

        "other_symptoms": None,

        "medical_history": None,

        "medications": None,

        "allergies": None,

        "age": None,

        "sex": None,

        "risk_factors": None,

        "questionnaire_started": False,

        "initial_guidance_given": False,

        "basic_questions_answered": False,

        "background_questions_answered": False,

        "questionnaire_complete": False,

        "last_question": None
    }


# ============================================================
# 11. DETECT MAIN SYMPTOM
# ============================================================

def detect_main_symptom(text):

    text_lower = text.lower()

    symptoms = {

        "fever": [
            "fever",
            "high temperature",
            "temperature"
        ],

        "cough": [
            "cough",
            "coughing"
        ],

        "headache": [
            "headache",
            "head pain"
        ],

        "stomach pain": [
            "stomach pain",
            "abdominal pain",
            "belly pain"
        ],

        "chest pain": [
            "chest pain",
            "pain in my chest"
        ],

        "vomiting": [
            "vomiting",
            "throwing up"
        ],

        "diarrhea": [
            "diarrhea",
            "loose motion",
            "loose motions",
            "loose stools"
        ],

        "rash": [
            "rash",
            "skin rash"
        ],

        "sore throat": [
            "sore throat",
            "throat pain"
        ],

        "shortness of breath": [
            "shortness of breath",
            "difficulty breathing",
            "breathing difficulty"
        ],

        "body pain": [
            "body pain",
            "body aches",
            "body ache"
        ],

        "fatigue": [
            "fatigue",
            "tiredness",
            "very tired"
        ],

        "dizziness": [
            "dizziness",
            "dizzy"
        ]

    }

    for symptom, keywords in symptoms.items():

        for keyword in keywords:

            if keyword in text_lower:
                return symptom

    return None


# ============================================================
# 12. EXTRACT PATIENT INFORMATION
# ============================================================

def extract_patient_information(
    text,
    patient
):

    text_lower = text.lower()

    # --------------------------------------------------------
    # Main symptom
    # --------------------------------------------------------

    symptom = detect_main_symptom(
        text
    )

    if symptom and not patient["main_symptom"]:
        patient["main_symptom"] = symptom

    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    duration_patterns = [

        r"\b\d+\s*(day|days)\b",

        r"\b\d+\s*(week|weeks)\b",

        r"\b\d+\s*(month|months)\b",

        r"\b\d+\s*(hour|hours)\b",

        r"\bfor\s+a\s+few\s+days\b",

        r"\bsince\s+yesterday\b",

        r"\bsince\s+last\s+week\b",

        r"\bfor\s+a\s+while\b"

    ]

    for pattern in duration_patterns:

        match = re.search(
            pattern,
            text_lower
        )

        if match:

            patient["duration"] = (
                match.group(0)
            )

            break

    # --------------------------------------------------------
    # Temperature
    # --------------------------------------------------------

    temperature_patterns = [

        r"\b\d{2,3}(?:\.\d+)?\s*°?\s*f\b",

        r"\b\d{2,3}(?:\.\d+)?\s*degrees?\b",

        r"\b\d{2,3}(?:\.\d+)?\s*c\b"

    ]

    for pattern in temperature_patterns:

        match = re.search(
            pattern,
            text_lower
        )

        if match:

            patient["temperature"] = (
                match.group(0)
            )

            break

    # --------------------------------------------------------
    # Age
    # --------------------------------------------------------

    age_patterns = [

        r"\b(\d{1,3})\s*(?:years old|year old|yo)\b",

        r"\bi am\s+(\d{1,3})\b",

        r"\biam\s+(\d{1,3})\b"

    ]

    for pattern in age_patterns:

        match = re.search(
            pattern,
            text_lower
        )

        if match:

            patient["age"] = (
                match.group(1)
            )

            break

    # --------------------------------------------------------
    # Severity
    # --------------------------------------------------------

    severity_words = [
        "mild",
        "moderate",
        "severe"
    ]

    for word in severity_words:

        if word in text_lower:

            patient["severity"] = word

            break

    # --------------------------------------------------------
    # Other symptoms
    # --------------------------------------------------------

    symptom_words = [

        "cough",
        "cold",
        "sore throat",
        "headache",
        "body pain",
        "body aches",
        "vomiting",
        "diarrhea",
        "loose motions",
        "stomach pain",
        "abdominal pain",
        "rash",
        "dizziness",
        "weakness",
        "fatigue",
        "blurred vision",
        "shortness of breath",
        "difficulty breathing"

    ]

    found_other_symptoms = []

    for word in symptom_words:

        if word in text_lower:

            if word != patient.get(
                "main_symptom"
            ):

                found_other_symptoms.append(
                    word
                )

    if found_other_symptoms:

        patient["other_symptoms"] = (
            ", ".join(
                dict.fromkeys(
                    found_other_symptoms
                )
            )
        )

    return patient


# ============================================================
# 13. SAVE GROUPED QUESTIONNAIRE ANSWER
# ============================================================

def save_questionnaire_answer(
    text,
    patient
):

    if not text:
        return patient

    text = text.strip()

    if not text:
        return patient

    field = patient.get(
        "last_question"
    )

    # --------------------------------------------------------
    # Basic symptom information
    # --------------------------------------------------------

    if field == "basic_information":

        patient = extract_patient_information(
            text,
            patient
        )

        # Even if some information was not
        # detected by regex, preserve the answer.
        if not patient.get(
            "other_symptoms"
        ):

            patient["other_symptoms"] = text

        patient[
            "basic_questions_answered"
        ] = True

    # --------------------------------------------------------
    # Background information
    # --------------------------------------------------------

    elif field == "background_information":

        text_lower = text.lower()

        # Medical history
        patient[
            "medical_history"
        ] = text

        # Medication
        if (
            "no medication" in text_lower
            or "not taking" in text_lower
            or "no medicines" in text_lower
        ):

            patient[
                "medications"
            ] = "None reported"

        # Allergies
        if (
            "no allergy" in text_lower
            or "no allergies" in text_lower
        ):

            patient[
                "allergies"
            ] = "None reported"

        patient[
            "background_questions_answered"
        ] = True

    return patient


# ============================================================
# 14. CHECK EMERGENCY RED FLAGS
# ============================================================

def check_red_flags(text):

    text_lower = text.lower()

    red_flags = [

        "severe chest pain",

        "difficulty breathing",

        "cannot breathe",

        "can't breathe",

        "loss of consciousness",

        "unconscious",

        "severe bleeding",

        "vomiting blood",

        "coughing blood",

        "face drooping",

        "slurred speech",

        "sudden weakness",

        "seizure",

        "not waking up",

        "difficult to wake"

    ]

    detected = []

    for flag in red_flags:

        if flag in text_lower:

            detected.append(
                flag
            )

    return detected


# ============================================================
# 15. FAST INITIAL GUIDANCE
# ============================================================

def generate_initial_guidance(
    user_message,
    patient
):

    symptom = patient.get(
        "main_symptom"
    )

    # --------------------------------------------------------
    # FEVER
    # --------------------------------------------------------

    if symptom == "fever":

        return """Fever can happen with many conditions, including infections. The temperature and other symptoms are important for understanding what may be going on.

For now:

• Check your temperature and note the reading.
• Drink plenty of fluids and get adequate rest.
• Eat light food if you feel able to.
• Avoid strenuous activity while you have a fever.

Please tell me these 5 things:

1. Your temperature
2. Since when you have had the fever
3. Any cough, cold, sore throat, headache, or body pain
4. Any vomiting, loose motions, or stomach pain
5. Whether you have taken any medicine already (name and dose)

If you have difficulty breathing, severe chest pain, confusion, severe weakness, persistent vomiting, severe dehydration, a seizure, or you are difficult to wake, seek urgent medical care."""

    # --------------------------------------------------------
    # COUGH
    # --------------------------------------------------------

    if symptom == "cough":

        return """A cough can occur with several conditions, including infections and irritation of the airways. Other symptoms and how long the cough has been present are important.

For now:

• Stay hydrated.
• Get adequate rest.
• Avoid smoke and other airway irritants.

Please tell me these 5 things:

1. Since when you have had the cough
2. Whether it is dry or produces mucus
3. Any fever, sore throat, chest pain, wheezing, or breathing difficulty
4. Whether you have taken any medicine
5. Whether you have any existing medical conditions

If you have severe breathing difficulty, severe chest pain, coughing blood, confusion, or severe weakness, seek urgent medical care."""

    # --------------------------------------------------------
    # HEADACHE
    # --------------------------------------------------------

    if symptom == "headache":

        return """Headaches can have many possible causes. The location, severity, duration, and other symptoms are important.

For now:

• Rest in a quiet environment.
• Drink enough fluids.
• Avoid strenuous activity if it makes the headache worse.

Please tell me these 5 things:

1. Since when you have had the headache
2. How severe it is: mild, moderate, or severe
3. Where the pain is located
4. Whether you have fever, vomiting, dizziness, vision changes, weakness, or neck stiffness
5. Whether you have taken any medicine

If you develop a sudden severe headache, confusion, weakness, difficulty speaking, seizure, or loss of consciousness, seek urgent medical care."""

    # --------------------------------------------------------
    # CHEST PAIN
    # --------------------------------------------------------

    if symptom == "chest pain":

        return """Chest pain can have many possible causes, and some causes require urgent medical evaluation.

Please tell me these 5 things:

1. When did the chest pain start?
2. How severe is it: mild, moderate, or severe?
3. Where exactly is the pain?
4. Are you experiencing difficulty breathing, sweating, dizziness, nausea, or pain spreading to your arm, shoulder, jaw, or back?
5. Have you taken any medicine?

If the chest pain is severe, worsening, or associated with difficulty breathing, fainting, sweating, or pain spreading to the arm, jaw, back, or shoulder, seek urgent medical care."""

    # --------------------------------------------------------
    # STOMACH PAIN
    # --------------------------------------------------------

    if symptom == "stomach pain":

        return """Stomach pain can have several possible causes. The location, duration, severity, and associated symptoms are important.

Please tell me these 5 things:

1. Where exactly is the pain?
2. Since when have you had it?
3. How severe is the pain?
4. Do you have vomiting, diarrhea, fever, or blood in the stool?
5. Have you taken any medicine?

If the pain is severe, rapidly worsening, or associated with fainting, severe vomiting, or blood in vomit or stool, seek urgent medical care."""

    # --------------------------------------------------------
    # GENERIC
    # --------------------------------------------------------

    if symptom:

        return f"""You mentioned {symptom}. There can be several possible causes, and more information is needed before providing useful medical information.

Please tell me these 5 things:

1. Since when have you had this symptom?
2. How severe is it: mild, moderate, or severe?
3. What other symptoms are you experiencing?
4. Have you taken any medicine already?
5. Do you have any existing medical conditions?

If you develop severe symptoms such as difficulty breathing, severe chest pain, loss of consciousness, severe bleeding, seizure, or severe weakness, seek urgent medical care."""

    # --------------------------------------------------------
    # No symptom detected
    # --------------------------------------------------------

    return """I can help you understand your symptoms, but I need a little more information first.

Please tell me:

1. What symptom are you experiencing?
2. Since when have you had it?
3. How severe is it?
4. What other symptoms are present?
5. Have you taken any medicine already?

If you have severe difficulty breathing, severe chest pain, loss of consciousness, severe bleeding, seizure, or severe weakness, seek urgent medical care."""


# ============================================================
# 16. SECOND GROUPED QUESTION
# ============================================================

def background_question():

    return """Thank you. I have the basic symptom information.

Before I provide the medical information, please tell me these 4 things:

1. Your age
2. Any existing medical conditions or relevant medical history
3. Any medicines you are currently taking
4. Any known allergies

You can answer all four together, for example:

"I am 21 years old, I have no medical conditions, I am not taking any medicines, and I have no known allergies."""


# ============================================================
# 17. FORMAT PATIENT PROFILE
# ============================================================

def format_patient_profile(
    patient
):

    lines = []

    field_names = {

        "main_symptom":
            "Main symptom",

        "duration":
            "Duration",

        "temperature":
            "Temperature",

        "severity":
            "Severity",

        "other_symptoms":
            "Other symptoms",

        "medical_history":
            "Medical history",

        "medications":
            "Current medications",

        "allergies":
            "Allergies",

        "age":
            "Age",

        "sex":
            "Sex",

        "risk_factors":
            "Risk factors"

    }

    for key, label in field_names.items():

        value = patient.get(
            key
        )

        if value is not None and value != "":

            lines.append(
                f"{label}: {value}"
            )

    return "\n".join(
        lines
    )


# ============================================================
# 18. OPTIMIZED RAG RETRIEVAL
# ============================================================

def retrieve_context(
    question
):

    if not question:
        return ""

    start = time.time()

    try:

        print()
        print(
            "RAG search started..."
        )

        # ONE embedding instead of three
        query_embedding = (
            embedding_model.encode(
                question,
                normalize_embeddings=True
            ).tolist()
        )

        results = collection.query(

            query_embeddings=[
                query_embedding
            ],

            # Only 2 documents
            n_results=2
        )

        documents = results.get(
            "documents",
            [[]]
        )

        metadatas = results.get(
            "metadatas",
            [[]]
        )

        if not documents or not documents[0]:

            print(
                "No RAG results found."
            )

            return ""

        context_parts = []

        for index, document in enumerate(
            documents[0]
        ):

            if not document:
                continue

            document = document.strip()

            # Keep context small
            if len(document) > 1000:

                document = (
                    document[:1000]
                    + "..."
                )

            source = ""

            if (
                metadatas
                and metadatas[0]
                and index < len(metadatas[0])
            ):

                metadata = (
                    metadatas[0][index]
                )

                if metadata:

                    source = (
                        metadata.get(
                            "source",
                            ""
                        )
                        or metadata.get(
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
            "\n\n---\n\n".join(
                context_parts
            )
        )

        print(
            "RAG completed in:",
            round(
                time.time() - start,
                2
            ),
            "seconds"
        )

        return context

    except Exception as e:

        print(
            "RAG error:",
            e
        )

        return ""


# ============================================================
# 19. TEXT → SPEECH
# ============================================================

def text_to_speech(
    text
):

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
# 20. FINAL QWEN RESPONSE
# ============================================================

def generate_final_answer(
    patient,
    user_message,
    history,
    image,
    context
):

    patient_profile = (
        format_patient_profile(
            patient
        )
    )

    # --------------------------------------------------------
    # System prompt
    # --------------------------------------------------------

    system_prompt = """
You are a careful medical information assistant.

Your purpose is to help users understand their
symptoms using the provided medical knowledge.

IMPORTANT:

1. Use the provided medical knowledge whenever relevant.

2. Consider the patient profile and conversation history.

3. Do not claim a definitive diagnosis.

4. Do not say that the patient definitely has a disease
based only on symptoms.

5. Explain possible conditions associated with the symptoms.

6. Explain what information supports or does not support
those possibilities.

7. Explain when medical evaluation or testing may be needed.

8. If information is insufficient, clearly say so.

9. If urgent symptoms are present, recommend urgent
medical evaluation.

10. Do not reveal internal reasoning.

11. Do not output <think> sections.

12. Do not use ###, **, ***, __, or ```.

13. Use simple English.

14. Do not claim to be a doctor.

15. Do not mention embeddings, ChromaDB, RAG, prompts,
or internal implementation.

16. Do not invent medical information that is not supported
by the provided medical context.

17. Clearly distinguish general medical information from
a diagnosis.

18. Keep the answer organized and easy to understand.
"""

    # --------------------------------------------------------
    # Medical context
    # --------------------------------------------------------

    if context:

        medical_context = (
            "RELEVANT MEDICAL KNOWLEDGE:\n\n"
            + context
        )

    else:

        medical_context = (
            "RELEVANT MEDICAL KNOWLEDGE:\n\n"
            "No relevant information was found "
            "in the current medical knowledge base."
        )

    # --------------------------------------------------------
    # User content
    # --------------------------------------------------------

    user_text = f"""
{medical_context}

PATIENT PROFILE:

{patient_profile}

CONVERSATION HISTORY:

{history[-8:]}

CURRENT USER MESSAGE:

{user_message}

Provide a clear medical-information response.

Do not give a definitive diagnosis.

Include:

1. What the symptoms may be associated with
2. Important symptoms or findings to watch for
3. When medical evaluation may be appropriate
4. Urgent warning signs if relevant
"""

    user_content = [

        {
            "type": "text",
            "text": user_text
        }

    ]

    # --------------------------------------------------------
    # Image
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # QWEN
    # --------------------------------------------------------

    print()
    print(
        "Sending request to Qwen..."
    )

    qwen_start = time.time()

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

        max_completion_tokens=450
    )

    print(
        "Qwen completed in:",
        round(
            time.time() - qwen_start,
            2
        ),
        "seconds"
    )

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

    return clean_response(
        answer
    )


# ============================================================
# 21. CHATBOT
# ============================================================

def chatbot(
    question,
    audio,
    image,
    history,
    patient
):

    total_start = time.time()

    try:

        # ----------------------------------------------------
        # Initialize
        # ----------------------------------------------------

        if history is None:

            history = []

        if patient is None:

            patient = new_patient_state()

        # ----------------------------------------------------
        # Voice → Text
        # ONLY run Whisper when audio exists
        # ----------------------------------------------------

        voice_text = ""

        if audio:

            voice_start = time.time()

            voice_text = (
                transcribe_audio(
                    audio
                )
            )

            print(
                "Whisper completed in:",
                round(
                    time.time()
                    - voice_start,
                    2
                ),
                "seconds"
            )

        # ----------------------------------------------------
        # Combine input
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
        # Image only
        # ----------------------------------------------------

        if not user_message and image:

            user_message = (
                "Please analyze the uploaded "
                "medical image and describe the "
                "visible findings."
            )

        # ----------------------------------------------------
        # No input
        # ----------------------------------------------------

        if not user_message:

            return (

                history,

                "",

                None,

                "Please enter a question, record "
                "your voice, or upload an image.",

                patient
            )

        # ----------------------------------------------------
        # Add user message
        # ----------------------------------------------------

        history.append(

            {
                "role": "user",
                "content": user_message
            }

        )

        # ----------------------------------------------------
        # Emergency check
        # ----------------------------------------------------

        red_flags = check_red_flags(
            user_message
        )

        if red_flags:

            emergency_answer = """Some of the symptoms you described may require urgent medical attention.

Please seek immediate medical care or contact your local emergency service.

Do not rely on this chatbot to determine whether a condition is an emergency."""

            history.append(

                {
                    "role": "assistant",
                    "content": emergency_answer
                }

            )

            # Generate emergency voice
            voice = text_to_speech(
                emergency_answer
            )

            print(
                "Total time:",
                round(
                    time.time()
                    - total_start,
                    2
                ),
                "seconds"
            )

            return (

                history,

                "",

                voice,

                "⚠️ Urgent medical guidance provided.",

                patient
            )

        # ====================================================
        # EXTRACT INFORMATION
        # ====================================================

        patient = extract_patient_information(
            user_message,
            patient
        )

        # ====================================================
        # SAVE PREVIOUS GROUPED ANSWER
        # ====================================================

        if patient.get(
            "questionnaire_started"
        ):

            patient = save_questionnaire_answer(
                user_message,
                patient
            )

        # ====================================================
        # START QUESTIONNAIRE
        # ====================================================

        if not patient[
            "questionnaire_started"
        ]:

            patient[
                "questionnaire_started"
            ] = True

            # ------------------------------------------------
            # FIRST RESPONSE
            # FAST LOCAL RESPONSE
            # ------------------------------------------------

            initial_answer = (
                generate_initial_guidance(
                    user_message,
                    patient
                )
            )

            patient[
                "initial_guidance_given"
            ] = True

            patient[
                "last_question"
            ] = "basic_information"

            history.append(

                {
                    "role": "assistant",
                    "content": initial_answer
                }

            )

            # IMPORTANT:
            # No Piper here.
            # This makes first response much faster.

            print()
            print(
                "Initial response generated locally."
            )

            print(
                "Total time:",
                round(
                    time.time()
                    - total_start,
                    2
                ),
                "seconds"
            )

            return (

                history,

                "",

                None,

                "🩺 Collecting symptom information...",

                patient
            )

        # ====================================================
        # BASIC QUESTIONS COMPLETED
        # ====================================================

        if (
            patient.get(
                "basic_questions_answered"
            )
            and not patient.get(
                "background_questions_answered"
            )
        ):

            patient[
                "last_question"
            ] = "background_information"

            background = background_question()

            history.append(

                {
                    "role": "assistant",
                    "content": background
                }

            )

            print(
                "Asking background questions."
            )

            print(
                "Total time:",
                round(
                    time.time()
                    - total_start,
                    2
                ),
                "seconds"
            )

            return (

                history,

                "",

                None,

                "🩺 Collecting background information...",

                patient
            )

        # ====================================================
        # BACKGROUND QUESTIONS COMPLETED
        # ====================================================

        if patient.get(
            "background_questions_answered"
        ):

            patient[
                "questionnaire_complete"
            ] = True

            patient[
                "last_question"
            ] = None

        # ====================================================
        # QUESTIONNAIRE COMPLETE
        # ====================================================

        patient_profile = (
            format_patient_profile(
                patient
            )
        )

        print()
        print(
            "=============================================="
        )

        print(
            "PATIENT PROFILE"
        )

        print(
            patient_profile
        )

        print(
            "=============================================="
        )

        # ====================================================
        # RAG QUERY
        # ====================================================

        rag_query = f"""
Patient profile:

{patient_profile}

Current patient message:

{user_message}

Find medical information relevant to
this patient's symptoms.
"""

        print()
        print(
            "Retrieving medical context..."
        )

        context = retrieve_context(
            rag_query
        )

        # ====================================================
        # FINAL QWEN ANSWER
        # ====================================================

        answer = generate_final_answer(

            patient=patient,

            user_message=user_message,

            history=history,

            image=image,

            context=context
        )

        # ====================================================
        # ADD ANSWER
        # ====================================================

        history.append(

            {
                "role": "assistant",
                "content": answer
            }

        )

        # ====================================================
        # PIPER ONLY FOR FINAL ANSWER
        # ====================================================

        print(
            "Generating final voice response..."
        )

        voice_response = text_to_speech(
            answer
        )

        # ====================================================
        # FINISHED
        # ====================================================

        print()
        print(
            "=============================================="
        )

        print(
            "TOTAL RESPONSE TIME:",
            round(
                time.time()
                - total_start,
                2
            ),
            "seconds"
        )

        print(
            "=============================================="
        )

        return (

            history,

            "",

            voice_response,

            "✅ Medical response generated.",

            patient
        )

    # ========================================================
    # ERROR
    # ========================================================

    except Exception as e:

        print()
        print(
            "CHATBOT ERROR:"
        )

        print(
            str(e)
        )

        error_answer = (
            "An error occurred while processing "
            "your request. Please try again."
        )

        if history is None:

            history = []

        history.append(

            {
                "role": "assistant",
                "content": error_answer
            }

        )

        return (

            history,

            "",

            None,

            f"❌ Error: {str(e)}",

            patient
        )


# ============================================================
# 22. FLAG RESPONSE
# ============================================================

def flag_response():

    return (
        "🚩 Response flagged for review."
    )


# ============================================================
# 23. NEW CHAT
# ============================================================

def new_chat():

    return (

        [],

        "",

        None,

        "🆕 New patient session started.",

        new_patient_state(),

        ""
    )


# ============================================================
# 24. CLEAR
# ============================================================

def clear_all():

    return (

        [],

        "",

        None,

        "Ready. Start a new conversation.",

        new_patient_state(),

        "",

        None,

        None
    )


# ============================================================
# 25. GRADIO UI
# ============================================================

with gr.Blocks(
    title="Medical Multimodal RAG Chatbot"
) as demo:

    gr.Markdown(
        """
# 🩺 Medical Multimodal Multi-Query RAG Chatbot

This assistant supports:

📝 Text  
🎤 Voice  
🖼️ Medical images  
💬 Conversation history  
🩺 Adaptive symptom questionnaire  
📚 Medical knowledge retrieval  
🔊 Voice responses  

The chatbot first provides brief guidance and then
collects grouped patient information before generating
a detailed medical-information response.
"""
    )

    # ========================================================
    # STATES
    # ========================================================

    history_state = gr.State(
        []
    )

    patient_state = gr.State(
        new_patient_state()
    )

    # ========================================================
    # CHATBOT
    # ========================================================

    chatbot_ui = gr.Chatbot(
        label="🩺 Medical Conversation",
        height=550
    )

    # ========================================================
    # INPUT AREA
    # ========================================================

    with gr.Row():

        with gr.Column(
            scale=4
        ):

            question = gr.Textbox(

                label="Your Message",

                placeholder=(
                    "Example: I have fever"
                ),

                lines=3
            )

        with gr.Column(
            scale=2
        ):

            audio = gr.Audio(

                sources=[
                    "microphone"
                ],

                type="filepath",

                label="🎤 Voice"
            )

    image = gr.Image(

        type="filepath",

        label="🖼️ Optional Medical Image"
    )

    # ========================================================
    # BUTTONS
    # ========================================================

    with gr.Row():

        send_button = gr.Button(
            "🩺 Send",
            variant="primary"
        )

        new_chat_button = gr.Button(
            "🆕 New Chat"
        )

        clear_button = gr.Button(
            "🗑️ Clear"
        )

    # ========================================================
    # STATUS
    # ========================================================

    status = gr.Textbox(

        label="Status",

        value=(
            "Ready. Start your conversation."
        ),

        interactive=False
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
    # FLAG
    # ========================================================

    flag_button = gr.Button(
        "🚩 Flag Last Response"
    )

    flag_status = gr.Textbox(

        label="Flag Status",

        interactive=False
    )

    # ========================================================
    # SEND
    # ========================================================

    send_event = send_button.click(

        fn=chatbot,

        inputs=[

            question,

            audio,

            image,

            history_state,

            patient_state

        ],

        outputs=[

            history_state,

            question,

            voice_response,

            status,

            patient_state

        ]

    )

    # Update visible chatbot
    send_event.then(

        fn=lambda history: history,

        inputs=history_state,

        outputs=chatbot_ui

    )

    # ========================================================
    # NEW CHAT
    # ========================================================

    new_chat_event = new_chat_button.click(

        fn=new_chat,

        inputs=[],

        outputs=[

            chatbot_ui,

            question,

            voice_response,

            status,

            patient_state,

            flag_status

        ]

    )

    new_chat_event.then(

        fn=lambda: [],

        inputs=[],

        outputs=history_state

    )

    # ========================================================
    # CLEAR
    # ========================================================

    clear_event = clear_button.click(

        fn=clear_all,

        inputs=[],

        outputs=[

            chatbot_ui,

            question,

            voice_response,

            status,

            patient_state,

            flag_status,

            audio,

            image

        ]

    )

    clear_event.then(

        fn=lambda: [],

        inputs=[],

        outputs=history_state

    )

    # ========================================================
    # FLAG
    # ========================================================

    flag_button.click(

        fn=flag_response,

        inputs=[],

        outputs=flag_status

    )


# ============================================================
# 26. START
# ============================================================

if __name__ == "__main__":

    print()

    print(
        "=============================================="
    )

    print(
        " MEDICAL MULTIMODAL RAG CHATBOT"
    )

    print(
        "=============================================="
    )

    print(
        "Text        : ENABLED"
    )

    print(
        "Voice       : ENABLED"
    )

    print(
        "Image       : ENABLED"
    )

    print(
        "Chat History: ENABLED"
    )

    print(
        "Questionnaire: ENABLED"
    )

    print(
        "Multi-Query RAG: OPTIMIZED"
    )

    print(
        "ChromaDB    : ENABLED"
    )

    print(
        "Qwen        : ENABLED"
    )

    print(
        "Whisper     : ENABLED"
    )

    print(
        "Piper       : ENABLED"
    )

    print(
        "=============================================="
    )

    print()

    demo.launch()