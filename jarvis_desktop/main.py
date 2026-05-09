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
        self.vision   = VisionAgent(self.config) if self.config.VISION_ENABLED else None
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

        # Hardcoded overrides for mute
        if "mute jarvis" in cmd or "be quiet" in cmd:
            self.is_muted = True
            return "Muted."
        elif "unmute" in cmd or "wake up" in cmd:
            self.is_muted = False
            return "I'm back. How can I help?"

        # Let the LLM decide what tools to call!
        response = self.voice.ask_ai_with_tools(command, tools=self.get_tools(), short_term_memory=self.memory.get_short_term())
        
        result_text = ""
        if "tool_calls" in response:
            import json
            for tool_call in response["tool_calls"]:
                name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments)
                except:
                    args = {}
                
                tool_result = self._execute_tool(name, args)
                result_text += tool_result + " "
        else:
            result_text = response.get("text", "Done.")

        if mood == "stressed":
            result_text = "Take a breath — " + result_text

        self.memory.store(command, result_text.strip())
        return result_text.strip()

    def get_tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "open_app",
                    "description": "Opens a Windows application or executable by name.",
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string", "description": "Name of the app (e.g. 'notepad', 'chrome')"}},
                        "required": ["name"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "open_website",
                    "description": "Opens a website in the default browser.",
                    "parameters": {
                        "type": "object",
                        "properties": {"site": {"type": "string", "description": "URL or name of the site (e.g. 'youtube.com')"}},
                        "required": ["site"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "type_text",
                    "description": "Types text using the keyboard.",
                    "parameters": {
                        "type": "object",
                        "properties": {"text": {"type": "string", "description": "Text to type"}},
                        "required": ["text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "system_command",
                    "description": "Executes a system-level command.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string", 
                                "enum": ["close_window", "minimize_window", "maximize_window", "lock_screen", "screenshot", "volume_up", "volume_down", "mute_volume", "media_play_pause", "media_next", "media_prev", "shutdown", "restart", "abort_shutdown", "get_system_status"]
                            }
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "set_brightness",
                    "description": "Sets the screen brightness to a specific percentage.",
                    "parameters": {
                        "type": "object",
                        "properties": {"level": {"type": "integer", "description": "Brightness percentage (0-100)"}},
                        "required": ["level"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search_web",
                    "description": "Searches the web for a query.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string", "description": "Search query"}},
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "analyze_screen",
                    "description": "Takes a screenshot and uses AI to answer a question about what is visible on the screen.",
                    "parameters": {
                        "type": "object",
                        "properties": {"question": {"type": "string", "description": "Question to ask the AI about the screen"}},
                        "required": ["question"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search_file_contents",
                    "description": "Searches local documents for a keyword or phrase.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "The text to search for"},
                            "search_dir": {"type": "string", "description": "Optional specific directory to search (defaults to Documents)"}
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "execute_python_code",
                    "description": "Writes and executes a python script locally to perform complex tasks. Returns the output.",
                    "parameters": {
                        "type": "object",
                        "properties": {"script_code": {"type": "string", "description": "The complete Python code to execute"}},
                        "required": ["script_code"]
                    }
                }
            }
        ]

    def _execute_tool(self, name: str, args: dict) -> str:
        self.logger.info(f"Executing tool: {name} with args {args}")
        try:
            if name == "open_app": return self.auto.open_app(args["name"])
            elif name == "open_website": return self.auto.open_website(args["site"])
            elif name == "type_text": return self.auto.type_text(args["text"])
            elif name == "system_command":
                cmd = args["command"]
                if cmd == "close_window": return self.auto.close_active_window()
                elif cmd == "minimize_window": return self.auto.minimize_window()
                elif cmd == "maximize_window": return self.auto.maximize_window()
                elif cmd == "lock_screen": return self.auto.lock_screen()
                elif cmd == "screenshot": return self.auto.screenshot()
                elif cmd == "volume_up": return self.auto.volume_up()
                elif cmd == "volume_down": return self.auto.volume_down()
                elif cmd == "mute_volume": return self.auto.mute_volume()
                elif cmd == "media_play_pause": return self.auto.media_play_pause()
                elif cmd == "media_next": return self.auto.media_next()
                elif cmd == "media_prev": return self.auto.media_prev()
                elif cmd == "shutdown": return self.auto.shutdown()
                elif cmd == "restart": return self.auto.restart()
                elif cmd == "abort_shutdown": return self.auto.abort_shutdown()
                elif cmd == "get_system_status": return self.auto.get_system_status()
            elif name == "set_brightness": return self.auto.set_brightness(args["level"])
            elif name == "search_web": return self.web.search(args["query"])
            elif name == "analyze_screen":
                if self.vision: return self.vision.analyze_screen_with_ai(self.voice.client, args.get("question", "What's on the screen?"))
                return "Vision agent is not enabled."
            elif name == "search_file_contents":
                return self.auto.search_file_contents(args["query"], args.get("search_dir"))
            elif name == "execute_python_code":
                return self.auto.execute_python_code(args["script_code"])
        except Exception as e:
            return f"Error executing {name}: {e}"
        return "Executed."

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
        if self.vision and self.config.VISION_ENABLED:
            threading.Thread(target=self.vision.run_background, daemon=True, name="Vision").start()

        # Command processor thread
        threading.Thread(target=self.command_loop, daemon=True, name="CmdLoop").start()

        self.logger.success("JARVIS running in background. Listening for 'Hey Jarvis'...")

    def stop(self):
        self.running = False
        self.voice.stop()
        if self.vision:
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
