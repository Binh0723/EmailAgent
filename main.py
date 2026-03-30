import io
import os
import sys
import tempfile
import threading
import subprocess

import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as write_wav
from google import genai
from gtts import gTTS
from langchain_core.messages import HumanMessage

from config import GOOGLE_API_KEY, GEMINI_MODEL, TTS_PLAYBACK_RATE
from agent import agent

SAMPLE_RATE = 16000
CHANNELS = 1

gemini_client = genai.Client(api_key=GOOGLE_API_KEY)


def record_audio() -> bytes:
    """Record from mic until the user presses Enter. Returns WAV bytes."""
    print("🎙️  Recording… (press Enter to stop)")
    stop_event = threading.Event()

    def _wait_enter():
        input()
        stop_event.set()

    listener = threading.Thread(target=_wait_enter, daemon=True)
    listener.start()

    frames: list[np.ndarray] = []

    def _callback(indata, _frames, _time, _status):
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="int16",
                        callback=_callback):
        stop_event.wait()

    audio = np.concatenate(frames, axis=0)
    buf = io.BytesIO()
    write_wav(buf, SAMPLE_RATE, audio)
    return buf.getvalue()


def transcribe(audio_bytes: bytes) -> str:
    """Send WAV audio to Gemini and get a transcription."""
    audio_part = genai.types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[audio_part, "Transcribe this audio exactly as spoken."],
    )
    return (response.text or "").strip()


def speak(text: str):
    """Convert text to speech with gTTS and play it."""
    tts = gTTS(text=text, lang="en")
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tts.save(f.name)
        tmp_path = f.name
    try:
        subprocess.run(
            ["afplay", "-r", str(TTS_PLAYBACK_RATE), tmp_path],
            check=True,
        )
    finally:
        os.unlink(tmp_path)


def main():
    messages: list = []
    print("=== Voice Gmail Assistant ===")
    print("Press Enter to start talking, then Enter again to stop.\n")

    while True:
        try:
            input("Press Enter to talk…")
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        wav_bytes = record_audio()

        print("Transcribing…")
        text = transcribe(wav_bytes)
        if not text:
            print("(could not transcribe audio)\n")
            continue
        print(f"You: {text}")

        messages.append(HumanMessage(content=text))
        result = agent.invoke({"messages": messages})
        messages = result["messages"]

        reply = messages[-1].content
        print(f"Assistant: {reply}\n")

        speak(reply)


if __name__ == "__main__":
    main()
