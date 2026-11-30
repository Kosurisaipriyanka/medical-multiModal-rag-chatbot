"""Shared configuration for research scripts and app components."""
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.6-27b")
CHROMA_FOLDER = os.getenv("CHROMA_FOLDER", "chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "medical_documents")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
