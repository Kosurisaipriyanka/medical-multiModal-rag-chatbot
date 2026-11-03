import re


class MedicalQuestionnaire:

    def __init__(self):
        self.reset()

    def reset(self):

        self.patient_data = {
            "main_symptom": None,
            "duration": None,
            "severity": None,
            "temperature": None,
            "other_symptoms": [],
            "medical_history": None,
            "medications": None,
            "allergies": None
        }

        self.current_question = None
        self.completed = False

    # -----------------------------------------------------
    # Detect main symptom
    # -----------------------------------------------------

    def detect_symptom(self, text):

        text = text.lower()

        symptoms = {
            "fever": [
                "fever",
                "temperature",
                "high temperature"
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

            "vomiting": [
                "vomiting",
                "throwing up"
            ],

            "diarrhea": [
                "diarrhea",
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
            ]
        }

        for symptom, keywords in symptoms.items():

            for keyword in keywords:

                if keyword in text:

                    return symptom

        return None

    # -----------------------------------------------------
    # Start questionnaire
    # -----------------------------------------------------

    def start(self, user_message):

        symptom = self.detect_symptom(
            user_message
        )

        if symptom:

            self.patient_data[
                "main_symptom"
            ] = symptom

            return self.next_question()

        return (
            "What symptoms are you experiencing?"
        )

    # -----------------------------------------------------
    # Process patient's answer
    # -----------------------------------------------------

    def process_answer(self, answer):

        if not self.current_question:

            return self.start(answer)

        question = self.current_question

        answer = answer.strip()

        # ---------------------------------------------
        # Duration
        # ---------------------------------------------

        if question == "duration":

            self.patient_data[
                "duration"
            ] = answer

        # ---------------------------------------------
        # Temperature
        # ---------------------------------------------

        elif question == "temperature":

            self.patient_data[
                "temperature"
            ] = answer

        # ---------------------------------------------
        # Severity
        # ---------------------------------------------

        elif question == "severity":

            self.patient_data[
                "severity"
            ] = answer

        # ---------------------------------------------
        # Other symptoms
        # ---------------------------------------------

        elif question == "other_symptoms":

            self.patient_data[
                "other_symptoms"
            ] = [
                x.strip()
                for x in answer.split(",")
                if x.strip()
            ]

        # ---------------------------------------------
        # Medical history
        # ---------------------------------------------

        elif question == "medical_history":

            self.patient_data[
                "medical_history"
            ] = answer

        # ---------------------------------------------
        # Medications
        # ---------------------------------------------

        elif question == "medications":

            self.patient_data[
                "medications"
            ] = answer

        # ---------------------------------------------
        # Allergies
        # ---------------------------------------------

        elif question == "allergies":

            self.patient_data[
                "allergies"
            ] = answer

        return self.next_question()

    # -----------------------------------------------------
    # Decide next question
    # -----------------------------------------------------

    def next_question(self):

        symptom = self.patient_data[
            "main_symptom"
        ]

        # =============================================
        # FEVER
        # =============================================

        if symptom == "fever":

            if not self.patient_data["duration"]:

                self.current_question = "duration"

                return (
                    "How long have you had the fever?"
                )

            if not self.patient_data["temperature"]:

                self.current_question = "temperature"

                return (
                    "What is the highest temperature "
                    "you have recorded?"
                )

            if not self.patient_data["severity"]:

                self.current_question = "severity"

                return (
                    "How severe is the fever? "
                    "For example, mild, moderate, or severe?"
                )

            if not self.patient_data["other_symptoms"]:

                self.current_question = "other_symptoms"

                return (
                    "Do you have any other symptoms? "
                    "For example, cough, headache, "
                    "body pain, vomiting, diarrhea, "
                    "or rash?"
                )

        # =============================================
        # COUGH
        # =============================================

        if symptom == "cough":

            if not self.patient_data["duration"]:

                self.current_question = "duration"

                return (
                    "How long have you had the cough?"
                )

            if not self.patient_data["severity"]:

                self.current_question = "severity"

                return (
                    "How severe is your cough?"
                )

            if not self.patient_data["other_symptoms"]:

                self.current_question = "other_symptoms"

                return (
                    "Do you have any other symptoms, "
                    "such as fever, sore throat, "
                    "chest pain, or difficulty breathing?"
                )

        # =============================================
        # HEADACHE
        # =============================================

        if symptom == "headache":

            if not self.patient_data["duration"]:

                self.current_question = "duration"

                return (
                    "How long have you been having "
                    "the headache?"
                )

            if not self.patient_data["severity"]:

                self.current_question = "severity"

                return (
                    "How severe is the headache "
                    "on a scale from mild to severe?"
                )

            if not self.patient_data["other_symptoms"]:

                self.current_question = "other_symptoms"

                return (
                    "Do you have any other symptoms, "
                    "such as fever, vomiting, dizziness, "
                    "vision changes, or weakness?"
                )

        # =============================================
        # STOMACH PAIN
        # =============================================

        if symptom == "stomach pain":

            if not self.patient_data["duration"]:

                self.current_question = "duration"

                return (
                    "How long have you had the "
                    "stomach pain?"
                )

            if not self.patient_data["severity"]:

                self.current_question = "severity"

                return (
                    "How severe is the stomach pain?"
                )

            if not self.patient_data["other_symptoms"]:

                self.current_question = "other_symptoms"

                return (
                    "Do you have any other symptoms, "
                    "such as vomiting, diarrhea, fever, "
                    "or loss of appetite?"
                )

        # =============================================
        # GENERIC SYMPTOM
        # =============================================

        if not self.patient_data["duration"]:

            self.current_question = "duration"

            return (
                "How long have you been experiencing "
                "this symptom?"
            )

        if not self.patient_data["severity"]:

            self.current_question = "severity"

            return (
                "How severe are your symptoms?"
            )

        if not self.patient_data["other_symptoms"]:

            self.current_question = "other_symptoms"

            return (
                "Are you experiencing any other symptoms?"
            )

        # =============================================
        # MEDICAL HISTORY
        # =============================================

        if self.patient_data[
            "medical_history"
        ] is None:

            self.current_question = "medical_history"

            return (
                "Do you have any existing medical "
                "conditions or medical history "
                "that may be relevant?"
            )

        # =============================================
        # MEDICATIONS
        # =============================================

        if self.patient_data[
            "medications"
        ] is None:

            self.current_question = "medications"

            return (
                "Are you currently taking any "
                "medications?"
            )

        # =============================================
        # ALLERGIES
        # =============================================

        if self.patient_data[
            "allergies"
        ] is None:

            self.current_question = "allergies"

            return (
                "Do you have any known allergies?"
            )

        # =============================================
        # COMPLETE
        # =============================================

        self.current_question = None

        self.completed = True

        return (
            "Thank you. I have collected the basic "
            "information needed. I can now analyze "
            "your symptoms using the medical "
            "knowledge base."
        )

    # -----------------------------------------------------
    # Get patient information
    # -----------------------------------------------------

    def get_patient_data(self):

        return self.patient_data

    # -----------------------------------------------------
    # Check completion
    # -----------------------------------------------------

    def is_complete(self):

        return self.completed