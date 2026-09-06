"""Application configuration."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

SECRET_KEY = os.getenv("SECRET_KEY", "dev-agrovision-secret")
DEBUG = os.getenv("FLASK_DEBUG", "true").lower() == "true"

VECTOR_DB = BASE_DIR / "vector_db"
KNOWLEDGE_BASE = BASE_DIR / "data" / "knowledge_base"
MODELS_DIR = BASE_DIR / "models"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
