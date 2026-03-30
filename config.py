import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
LLM_MODEL = os.environ.get("LLM_MODEL", "google_genai:gemini-2.5-pro")

GMAIL_SCOPES = ["https://mail.google.com/"]
CREDENTIALS_FILE = "credentials.json"
TOKEN_FILE = "token.json"

# Gmail API debug log file (override with GMAIL_LOG_FILE in .env)
GMAIL_LOG_FILE = os.environ.get("GMAIL_LOG_FILE", "gmail_service.log")

# afplay playback rate: 1.0 = normal, 1.25–1.5 = faster (set TTS_PLAYBACK_RATE in .env)
try:
    TTS_PLAYBACK_RATE = float(os.environ.get("TTS_PLAYBACK_RATE", "1.25"))
except ValueError:
    TTS_PLAYBACK_RATE = 1.25
TTS_PLAYBACK_RATE = max(0.5, min(3.0, TTS_PLAYBACK_RATE))
