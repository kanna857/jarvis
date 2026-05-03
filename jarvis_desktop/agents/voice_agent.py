"""
Voice Agent
- Continuous background microphone listening
- Wake word: "Hey Jarvis"
- Google STT for transcription
- pyttsx3 (offline) or ElevenLabs TTS
- OpenAI GPT-4o for intelligence
- Calls tray.pulse_icon() when wake word detected
"""

import queue
import time
import threading
import sounddevice as sd
import numpy as np
import speech_recognition as sr
import pyttsx3
import openai
import anthropic
from utils.logger import JarvisLogger
from utils.config import Config


class VoiceAgent:
    WAKE_WORD = "hey jarvis"

    def __init__(self, command_queue: queue.Queue, config: Config):
        self.command_queue = command_queue
        self.config = config
        self.logger = JarvisLogger("Voice")
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8
        self._stop = threading.Event()
        self.on_wake = None  # callback → tray pulse

        # AI Client Selection
        if config.OPENAI_API_KEY.startswith("sk-ant"):
            self.client_type = "anthropic"
            self.client = anthropic.Anthropic(api_key=config.OPENAI_API_KEY)
            self.logger.info("Using Anthropic (Claude) for AI")
        else:
            self.client_type = "openai"
            self.client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
            self.logger.info("Using OpenAI (GPT) for AI")
            
        self.conversation_history = []

        # TTS
        self._init_tts()
        self.logger.success("Voice agent ready")

    def _init_tts(self):
        if self.config.USE_ELEVENLABS:
            try:
                from elevenlabs import ElevenLabs
                self.el = ElevenLabs(api_key=self.config.ELEVENLABS_API_KEY)
                self._tts_mode = "elevenlabs"
                self.logger.success("ElevenLabs TTS loaded")
                return
            except Exception as e:
                self.logger.warning(f"ElevenLabs failed ({e}), falling back to pyttsx3")

        self.tts = pyttsx3.init()
        self.tts.setProperty("rate", 175)
        self.tts.setProperty("volume", 1.0)
        voices = self.tts.getProperty("voices")
        for v in voices:
            if "david" in v.name.lower() or "mark" in v.name.lower() or "zira" in v.name.lower():
                self.tts.setProperty("voice", v.id)
                break
        self._tts_mode = "pyttsx3"
        self.logger.success("pyttsx3 TTS loaded")

    def speak(self, text: str):
        """Speak text aloud — non-blocking via thread"""
        def _do():
            self.logger.info(f"Speaking: {text[:80]}")
            if self._tts_mode == "elevenlabs":
                import pygame, io
                audio = self.el.text_to_speech.convert(
                    voice_id=self.config.ELEVENLABS_VOICE_ID,
                    text=text,
                )
                pygame.mixer.init()
                pygame.mixer.music.load(io.BytesIO(b"".join(audio)))
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.05)
            else:
                self.tts.say(text)
                self.tts.runAndWait()
        threading.Thread(target=_do, daemon=True).start()

    def _listen_once(self, timeout=5, phrase_limit=12) -> str | None:
        """Capture one phrase using sounddevice and return text"""
        fs = 16000  # Sample rate
        channels = 1
        
        try:
            self.logger.info("Listening (via sounddevice)...")
            # Record a chunk of audio
            # Note: For continuous listening, we'd normally use a stream, 
            # but for a "Hey Jarvis" loop, a 5-second buffer is a start.
            duration = timeout
            recording = sd.rec(int(duration * fs), samplerate=fs, channels=channels, dtype='int16')
            sd.wait()  # Wait until recording is finished
            
            # Convert to SpeechRecognition AudioData
            import io
            import wave
            
            byte_io = io.BytesIO()
            with wave.open(byte_io, 'wb') as wav_file:
                wav_file.setnchannels(channels)
                wav_file.setsampwidth(2) # 16-bit
                wav_file.setframerate(fs)
                wav_file.writeframes(recording.tobytes())
            
            byte_io.seek(0)
            with sr.AudioFile(byte_io) as source:
                audio = self.recognizer.record(source)
                
            return self.recognizer.recognize_google(audio).lower()
            
        except Exception as e:
            self.logger.error(f"Sounddevice listening error: {e}")
            time.sleep(2)
            return None

    def listen_loop(self):
        """
        Runs forever in background thread.
        Waits for wake word, then captures the command
        and puts it in command_queue.
        """
        self.logger.info(f"Listening for wake word: '{self.WAKE_WORD}'")
        while not self._stop.is_set():
            text = self._listen_once(timeout=10)
            if not text:
                continue

            if self.WAKE_WORD in text:
                self.logger.success("Wake word detected!")

                # Pulse tray icon (visual feedback)
                if self.on_wake:
                    threading.Thread(target=self.on_wake, daemon=True).start()

                # Short beep (optional — needs winsound)
                try:
                    import winsound
                    winsound.Beep(880, 120)
                except Exception:
                    pass

                # Capture the actual command
                self.logger.info("Waiting for command...")
                command = self._listen_once(timeout=8, phrase_limit=20)

                if command:
                    # Strip re-stated wake word if user said it again
                    command = command.replace(self.WAKE_WORD, "").strip()
                    if command:
                        self.logger.info(f"Command captured: '{command}'")
                        self.command_queue.put(command)
                    else:
                        self.speak("Yes? I'm listening.")
                else:
                    self.speak("I didn't catch that. Try again after saying Hey Jarvis.")

    def ask_ai(self, user_message: str, short_term_memory: list = None) -> str:
        """Query AI (GPT or Claude) with conversation history"""
        system = (
            "You are JARVIS, a personal AI assistant running on the user's Windows PC. "
            "Be concise and direct. Keep replies under 3 sentences unless detail is required. "
            "Never say you can't do something — offer the closest alternative."
        )
        
        if self.client_type == "anthropic":
            messages = []
            if short_term_memory:
                for m in short_term_memory[-10:]:
                    messages.append({"role": m["role"], "content": m["content"]})
            messages.append({"role": "user", "content": user_message})
            
            try:
                resp = self.client.messages.create(
                    model="claude-3-5-sonnet-20240620", # Default to sonnet
                    max_tokens=250,
                    system=system,
                    messages=messages,
                    temperature=0.7,
                )
                reply = resp.content[0].text
                self.conversation_history.append({"role": "assistant", "content": reply})
                return reply
            except Exception as e:
                self.logger.error(f"Anthropic error: {e}")
                return "I'm having trouble reaching my Claude backend right now."
        else:
            messages = [{"role": "system", "content": system}]
            if short_term_memory:
                messages += short_term_memory[-10:]
            messages.append({"role": "user", "content": user_message})

            try:
                resp = self.client.chat.completions.create(
                    model=self.config.OPENAI_MODEL,
                    messages=messages,
                    max_tokens=250,
                    temperature=0.7,
                )
                reply = resp.choices[0].message.content.strip()
                self.conversation_history.append({"role": "assistant", "content": reply})
                return reply
            except Exception as e:
                self.logger.error(f"OpenAI error: {e}")
                return "I'm having trouble reaching my OpenAI backend right now."

    def plan_task(self, task: str) -> list[str]:
        """Break a task into steps using GPT"""
        import json
        raw = self.ask_ai(
            f"Break into 3-5 actionable steps: '{task}'. Return ONLY a JSON string array.",
            system_prompt="You are a planning AI. Output only valid JSON arrays, nothing else."
        )
        try:
            # Strip markdown fences if present
            raw = raw.strip().strip("```json").strip("```").strip()
            return json.loads(raw)
        except Exception:
            return [task]

    def stop(self):
        self._stop.set()
