"""JARVIS Config — reads from .env"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

class Config:
    OPENAI_API_KEY:      str  = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL:        str  = os.getenv("OPENAI_MODEL", "gpt-4o")

    USE_ELEVENLABS:      bool = os.getenv("USE_ELEVENLABS", "false").lower() == "true"
    ELEVENLABS_API_KEY:  str  = os.getenv("ELEVENLABS_API_KEY", "")
    ELEVENLABS_VOICE_ID: str  = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")

    WAKE_WORD:           str  = os.getenv("WAKE_WORD", "hey jarvis")
    CAMERA_INDEX:        int  = int(os.getenv("CAMERA_INDEX", "0"))
    VISION_ENABLED:      bool = os.getenv("VISION_ENABLED", "true").lower() == "true"
    BROWSER_HEADLESS:    bool = True   # always headless in desktop mode
