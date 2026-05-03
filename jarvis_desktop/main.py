"""
JARVIS - Background System Tray App for Windows
Run this once — Jarvis lives silently in your system tray.
Right-click the tray icon to access controls.
Say "Hey Jarvis" anytime to activate.
"""

import threading
import queue
import sys
import os
import time

# Must be first — suppress console on Windows
if sys.platform == "win32":
    import ctypes
    ctypes.windll.user32.ShowWindow(ctypes.windll.kernel32.GetConsoleWindow(), 0)

from utils.config import Config
from utils.logger import JarvisLogger
from agents.voice_agent import VoiceAgent
from agents.automation_agent import AutomationAgent
from agents.web_agent import WebAgent
from agents.memory_agent import MemoryAgent
from agents.vision_agent import VisionAgent
from agents.emotion_agent import EmotionAgent
from agents.security_agent import SecurityAgent
from tray_app import JarvisTray


class Jarvis:
    def __init__(self):
        self.config = Config()
        self.logger = JarvisLogger()
        self.command_queue = queue.Queue()
        self.running = False
        self.is_muted = False

        self.logger.info("Booting JARVIS...")

        self.memory   = MemoryAgent(self.config)
        self.security = SecurityAgent(self.config)
        self.emotion  = EmotionAgent(self.config)
        self.auto     = AutomationAgent(self.config)
        self.web      = WebAgent(self.config)
        self.vision   = VisionAgent(self.config)
        self.voice    = VoiceAgent(self.command_queue, self.config)

        self.logger.success("All agents online.")

    def process_command(self, command: str) -> str:
        if self.is_muted:
            return ""

        self.logger.info(f"CMD: {command}")

        if not self.security.is_allowed(command):
            return "That action requires your confirmation. Please try again and confirm."

        mood = self.emotion.analyze_text(command)
        cmd  = command.lower()

        # Vision
        if any(k in cmd for k in ["screen", "see", "look", "what's on", "read", "ocr", "error on"]):
            result = self.vision.handle_command(cmd)

        # Web
        elif any(k in cmd for k in ["search", "google", "youtube", "find online", "browse"]):
            result = self.web.handle_command(cmd)

        # Automation / apps
        elif any(k in cmd for k in ["open", "launch", "close", "type", "click",
                                     "screenshot", "scroll", "file", "folder", "run"]):
            result = self.auto.handle_command(cmd)

        # Memory
        elif any(k in cmd for k in ["remember", "recall", "forget", "memory"]):
            result = self.memory.handle_command(cmd)

        # Mute/unmute
        elif "mute" in cmd or "be quiet" in cmd or "silence" in cmd:
            self.is_muted = True
            return "Muted. Say 'Hey Jarvis unmute' or use the tray icon."

        elif "unmute" in cmd or "wake up" in cmd:
            self.is_muted = False
            return "I'm back. How can I help?"

        # Autonomous task
        elif any(k in cmd for k in ["find cheapest", "book", "email me", "schedule", "remind"]):
            result = self._autonomous_task(cmd)

        # Fallback: AI
        else:
            result = self.voice.ask_ai(command, self.memory.get_short_term())

        if mood == "stressed":
            result = "Take a breath — " + result

        self.memory.store(command, result)
        return result

    def _autonomous_task(self, task: str) -> str:
        steps = self.voice.plan_task(task)
        results = []
        for step in steps:
            s = step.lower()
            if "search" in s:
                results.append(self.web.search(step))
            elif "open" in s:
                results.append(self.auto.handle_command(step))
            elif "email" in s:
                results.append(self.web.send_email_draft(step))
        return "Done. " + " | ".join(r for r in results[:3] if r)

    def command_loop(self):
        """Main loop: pull commands from queue and respond"""
        while self.running:
            try:
                command = self.command_queue.get(timeout=0.1)
                response = self.process_command(command)
                if response:
                    self.voice.speak(response)
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Command loop error: {e}")

    def start(self):
        self.running = True

        # Voice listener thread (wake word → STT)
        threading.Thread(target=self.voice.listen_loop, daemon=True, name="VoiceListener").start()

        # Vision loop thread (optional)
        if self.config.VISION_ENABLED:
            threading.Thread(target=self.vision.run_background, daemon=True, name="Vision").start()

        # Command processor thread
        threading.Thread(target=self.command_loop, daemon=True, name="CmdLoop").start()

        self.logger.success("JARVIS running in background. Listening for 'Hey Jarvis'...")

    def stop(self):
        self.running = False
        self.voice.stop()
        self.vision.stop()
        self.logger.info("JARVIS shutdown complete.")


def main():
    jarvis = Jarvis()
    jarvis.start()

    # Hand control to the system tray (blocks until user quits)
    tray = JarvisTray(jarvis)
    tray.run()  # blocking — stays alive here

    jarvis.stop()
    sys.exit(0)


if __name__ == "__main__":
    main()
