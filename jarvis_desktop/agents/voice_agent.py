"""
Voice Agent — FAST Edition
- Streaming mic with energy-based VAD (no wasted silence)
- Wake word: "Hey Jarvis"
- Google STT for transcription
- pyttsx3 (offline) or ElevenLabs TTS
- Claude Haiku / OpenAI for speed
"""

import queue
import time
import threading
import io
import wave
import numpy as np
import sounddevice as sd
import speech_recognition as sr
import pyttsx3
from utils.logger import JarvisLogger
from utils.config import Config


class VoiceAgent:
    # ── VAD tuning ────────────────────────────────────────
    SAMPLE_RATE = 16000
    CHANNELS = 1
    CHUNK_SEC = 0.15           # duration of each mic chunk
    ENERGY_THRESHOLD = 400     # RMS above this = speech
    SILENCE_AFTER = 0.7        # seconds of silence to end recording
    PRE_BUFFER_N = 5           # chunks kept before speech starts

    def __init__(self, command_queue: queue.Queue, config: Config):
        self.command_queue = command_queue
        self.config = config
        self.logger = JarvisLogger("Voice")
        self.recognizer = sr.Recognizer()
        self._stop = threading.Event()
        self.on_wake = None

        # AI client
        if config.OPENAI_API_KEY.startswith("sk-ant"):
            import anthropic
            self.client_type = "anthropic"
            self.client = anthropic.Anthropic(api_key=config.OPENAI_API_KEY)
            self.logger.info("Using Anthropic (Claude Haiku)")
        elif config.OPENAI_API_KEY.startswith("AIza"):
            self.client_type = "gemini"
            self.client = None # Using requests
            self.logger.info("Using Google Gemini (Free Tier)")
        elif config.OPENAI_API_KEY.startswith("gsk_"):
            import openai
            self.client_type = "openai"
            self.client = openai.OpenAI(api_key=config.OPENAI_API_KEY, base_url="https://api.groq.com/openai/v1")
            if "gpt" in config.OPENAI_MODEL:
                self.config.OPENAI_MODEL = "llama-3.3-70b-versatile"
            self.logger.info("Using Groq (Free Tier)")
        else:
            import openai
            self.client_type = "openai"
            self.client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
            self.logger.info("Using OpenAI (GPT)")

        self.conversation_history = []
        self._init_tts()
        
        wake_env = config.WAKE_WORD.lower()
        self.wake_words = [wake_env]
        if "hey jarvis" not in self.wake_words: self.wake_words.append("hey jarvis")
        if "jarvis" not in self.wake_words: self.wake_words.append("jarvis")
        self.wake_words.sort(key=len, reverse=True)
        
        self.logger.success("Voice agent ready (FAST mode)")

    # ── TTS ───────────────────────────────────────────────

    def _init_tts(self):
        if self.config.USE_ELEVENLABS:
            try:
                from elevenlabs import ElevenLabs
                self.el = ElevenLabs(api_key=self.config.ELEVENLABS_API_KEY)
                self._tts_mode = "elevenlabs"
                self.logger.success("ElevenLabs TTS loaded")
                return
            except Exception as e:
                self.logger.warning(f"ElevenLabs failed ({e}), falling back")

        self.tts = pyttsx3.init()
        self.tts.setProperty("rate", 185)
        self.tts.setProperty("volume", 1.0)
        for v in self.tts.getProperty("voices"):
            if any(n in v.name.lower() for n in ("david", "mark", "zira")):
                self.tts.setProperty("voice", v.id)
                break
        self._tts_mode = "pyttsx3"

    def speak(self, text: str):
        """Speak text aloud — non-blocking via thread"""
        def _do():
            self.logger.info(f"Speaking: {text[:80]}")
            if self._tts_mode == "elevenlabs":
                import pygame
                audio = self.el.text_to_speech.convert(
                    voice_id=self.config.ELEVENLABS_VOICE_ID, text=text)
                pygame.mixer.init()
                pygame.mixer.music.load(io.BytesIO(b"".join(audio)))
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.05)
            else:
                self.tts.say(text)
                self.tts.runAndWait()
        threading.Thread(target=_do, daemon=True).start()

    # ── Streaming VAD recorder ────────────────────────────

    @staticmethod
    def _rms(chunk: np.ndarray) -> float:
        return float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))

    def _record_vad(self, max_secs: float = 6.0) -> np.ndarray | None:
        """
        Stream mic → detect speech via energy → stop after silence.
        Returns int16 numpy array of JUST the speech, or None.
        """
        chunk_samples = int(self.SAMPLE_RATE * self.CHUNK_SEC)
        max_chunks = int(max_secs / self.CHUNK_SEC)
        silence_limit = int(self.SILENCE_AFTER / self.CHUNK_SEC)

        pre_buf = []
        speech_buf = []
        speech_on = False
        silent_n = 0

        try:
            stream = sd.InputStream(
                samplerate=self.SAMPLE_RATE,
                channels=self.CHANNELS,
                dtype="int16",
                blocksize=chunk_samples,
            )
            stream.start()

            for _ in range(max_chunks):
                if self._stop.is_set():
                    break
                data, _ = stream.read(chunk_samples)
                energy = self._rms(data)

                if not speech_on:
                    pre_buf.append(data.copy())
                    if len(pre_buf) > self.PRE_BUFFER_N:
                        pre_buf.pop(0)
                    if energy > self.ENERGY_THRESHOLD:
                        speech_on = True
                        speech_buf.extend(pre_buf)
                        speech_buf.append(data.copy())
                        silent_n = 0
                else:
                    speech_buf.append(data.copy())
                    if energy < self.ENERGY_THRESHOLD:
                        silent_n += 1
                        if silent_n >= silence_limit:
                            break
                    else:
                        silent_n = 0

            stream.stop()
            stream.close()
        except Exception as e:
            self.logger.error(f"Mic error: {e}")
            return None

        if not speech_on or not speech_buf:
            return None
        return np.concatenate(speech_buf)

    def _transcribe(self, audio: np.ndarray) -> str | None:
        """Convert int16 audio → text via Groq/OpenAI Whisper (fallback to Google STT)"""
        try:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(self.CHANNELS)
                wf.setsampwidth(2)
                wf.setframerate(self.SAMPLE_RATE)
                wf.writeframes(audio.tobytes())
            buf.seek(0)
            
            # Fast Whisper STT using Groq
            if self.client_type == "openai" and hasattr(self, 'client') and self.client:
                try:
                    buf.name = "audio.wav"
                    model_n = "whisper-large-v3-turbo" if "groq" in str(self.client.base_url) else "whisper-1"
                    transcript = self.client.audio.transcriptions.create(
                        model=model_n,
                        file=buf
                    )
                    if transcript.text:
                        return transcript.text.lower()
                except Exception as e:
                    self.logger.warning(f"Whisper STT failed: {e}. Falling back to Google STT.")
                    buf.seek(0)
            
            with sr.AudioFile(buf) as src:
                aud = self.recognizer.record(src)
            return self.recognizer.recognize_google(aud).lower()
        except sr.UnknownValueError:
            return None
        except Exception as e:
            self.logger.error(f"STT error: {e}")
            return None

    def _listen_once(self, timeout=6, phrase_limit=None) -> str | None:
        """Record with VAD and transcribe — skips silence instantly"""
        audio = self._record_vad(max_secs=timeout)
        if audio is None:
            return None
        return self._transcribe(audio)

    # ── Main loop ─────────────────────────────────────────

    def listen_loop(self):
        self.logger.info(f"Listening for wake words: {self.wake_words}")

        while not self._stop.is_set():
            text = self._listen_once(timeout=6)
            if not text:
                continue

            found_wake = next((w for w in self.wake_words if w in text), None)
            if found_wake:
                self.logger.success(f"Wake word detected: '{found_wake}'")

                # Check if command was said together with wake word
                inline = text.replace(found_wake, "").strip()

                if self.on_wake:
                    threading.Thread(target=self.on_wake, daemon=True).start()
                try:
                    import winsound
                    winsound.Beep(880, 120)
                except Exception:
                    pass

                if inline and len(inline) > 2:
                    self.logger.info(f"Inline cmd: '{inline}'")
                    self.command_queue.put(inline)
                else:
                    self.logger.info("Waiting for command...")
                    cmd = self._listen_once(timeout=6)
                    if cmd:
                        cmd = cmd.replace(found_wake, "").strip()
                        if cmd:
                            self.logger.info(f"Command: '{cmd}'")
                            self.command_queue.put(cmd)
                        else:
                            self.speak("Yes?")
                    else:
                        self.speak("Didn't catch that. Try again.")

    # ── AI ────────────────────────────────────────────────

    def ask_ai(self, user_message: str, short_term_memory: list = None) -> str:
        system = (
            "You are JARVIS, a personal AI assistant on the user's Windows PC. "
            "Be concise — max 2 sentences. Never say you can't do something."
        )

        if self.client_type == "anthropic":
            msgs = []
            if short_term_memory:
                for m in short_term_memory[-6:]:
                    msgs.append({"role": m["role"], "content": m["content"]})
            msgs.append({"role": "user", "content": user_message})
            try:
                resp = self.client.messages.create(
                    model="claude-3-5-haiku-latest",
                    max_tokens=120,
                    system=system,
                    messages=msgs,
                    temperature=0.7,
                )
                reply = resp.content[0].text
                self.conversation_history.append({"role": "assistant", "content": reply})
                return reply
            except Exception as e:
                self.logger.error(f"Anthropic error: {e}")
                return "Backend issue — try again."
        elif self.client_type == "gemini":
            import requests
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={self.config.OPENAI_API_KEY}"
            contents = []
            contents.append({"role": "user", "parts": [{"text": "SYSTEM INSTRUCTION: " + system}]})
            contents.append({"role": "model", "parts": [{"text": "Understood."}]})
            if short_term_memory:
                for m in short_term_memory[-6:]:
                    r = "user" if m["role"] == "user" else "model"
                    contents.append({"role": r, "parts": [{"text": m["content"]}]})
            contents.append({"role": "user", "parts": [{"text": user_message}]})
            
            try:
                resp = requests.post(url, json={
                    "contents": contents,
                    "generationConfig": {"temperature": 0.7, "maxOutputTokens": 120}
                })
                resp.raise_for_status()
                reply = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                self.conversation_history.append({"role": "assistant", "content": reply})
                return reply
            except Exception as e:
                self.logger.error(f"Gemini error: {e}")
                return "Backend issue — try again."
        else:
            msgs = [{"role": "system", "content": system}]
            if short_term_memory:
                msgs += short_term_memory[-6:]
            msgs.append({"role": "user", "content": user_message})
            try:
                resp = self.client.chat.completions.create(
                    model=self.config.OPENAI_MODEL,
                    messages=msgs,
                    max_tokens=120,
                    temperature=0.7,
                )
                reply = resp.choices[0].message.content.strip()
                self.conversation_history.append({"role": "assistant", "content": reply})
                return reply
            except Exception as e:
                self.logger.error(f"OpenAI error: {e}")
                return "Backend issue — try again."

    def ask_ai_with_tools(self, user_message: str, tools: list, short_term_memory: list = None):
        system = (
            "You are JARVIS, a personal AI assistant on the user's Windows PC. "
            "You have access to tools to control the PC. Use them when requested. "
            "You can use multiple tools at once if the user asks for multiple things. "
            "If the user asks a conversational question, answer it concisely (max 2 sentences)."
        )

        if self.client_type == "openai":
            msgs = [{"role": "system", "content": system}]
            if short_term_memory:
                msgs += short_term_memory[-6:]
            msgs.append({"role": "user", "content": user_message})
            for attempt in range(2):
                try:
                    resp = self.client.chat.completions.create(
                        model=self.config.OPENAI_MODEL,
                        messages=msgs,
                        tools=tools,
                        tool_choice="auto",
                        max_tokens=200,
                        temperature=0.2, # Lower temp = better tool JSON compliance
                    )
                    msg = resp.choices[0].message
                    if msg.tool_calls:
                        return {"tool_calls": msg.tool_calls, "message": msg}
                    
                    reply = msg.content.strip() if msg.content else "Done."
                    self.conversation_history.append({"role": "assistant", "content": reply})
                    return {"text": reply}
                except Exception as e:
                    if attempt == 0:
                        self.logger.warning(f"Tool format error on attempt 1, retrying: {e}")
                        continue
                    self.logger.error(f"OpenAI tool error: {e}")
                    return {"text": "I had a backend issue processing that tool."}
        
        # Fallback for anthropic/gemini
        return {"text": self.ask_ai(user_message, short_term_memory)}

    def plan_task(self, task: str) -> list[str]:
        import json
        raw = self.ask_ai(
            f"Break into 3-5 actionable steps: '{task}'. Return ONLY a JSON array."
        )
        try:
            raw = raw.strip().strip("```json").strip("```").strip()
            return json.loads(raw)
        except Exception:
            return [task]

    def stop(self):
        self._stop.set()
