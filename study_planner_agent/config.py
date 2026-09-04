import os
from datetime import date
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

# Reference date for relative deadline evaluation (defaults to current date 2026-08-24)
REFERENCE_DATE_STR = os.getenv("REFERENCE_DATE", "2026-08-24")

try:
    REFERENCE_DATE = date.fromisoformat(REFERENCE_DATE_STR)
except ValueError:
    REFERENCE_DATE = date(2026, 8, 24)

# Groq Model Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-oss-20b")
MAX_STEPS = int(os.getenv("MAX_STEPS", "10"))
