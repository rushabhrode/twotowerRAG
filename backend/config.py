# backend/config.py
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env if exists
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Where your ChromaDB persistent directories live
CHROMA_DB_ROOT = BASE_DIR.parent / "chroma_dbs"

# Map model -> Chroma collection/dir name
CHROMA_COLLECTIONS = {
    "v1_1": "msmarco_v1_1",
    "v2_1": "msmarco_v2_1",
    "custom_rnn": "msmarco_custom_rnn",
}

# Model directories (already on disk)
MODELS_ROOT = BASE_DIR.parent / "models"

MODEL_CONFIG = {
    "v1_1": {
        "path": MODELS_ROOT / "v1_1",
        "type": "bert_two_tower",
    },
    "v2_1": {
        "path": MODELS_ROOT / "v2_1",
        "type": "bert_two_tower_lora",
    },
    "custom_rnn": {
        "path": MODELS_ROOT / "custom_rnn",
        "type": "custom_rnn",
    },
}

# LLM (Groq)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-70b-8192")  # example


MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB", "ttna_rag")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "logs")
