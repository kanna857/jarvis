"""
Web Agent — Headless browser automation (no visible window)
"""

import time
import requests
from urllib.parse import quote_plus
from utils.logger import JarvisLogger
from utils.config import Config


class WebAgent:
    def __init__(self, config: Config):
        self.config = config
        self.logger = JarvisLogger("WebAgent")
        self.driver = None

    def _init_driver(self) -> bool:
        if self.driver:
            return True
        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options
            from selenium.webdriver.chrome.service import Service
            from webdriver_manager.chrome import ChromeDriverManager

            opts = Options()
            opts.add_argument("--headless=new")   # invisible — no window
            opts.add_argument("--no-sandbox")
            opts.add_argument("--disable-dev-shm-usage")
            opts.add_argument("--disable-gpu")
            opts.add_argument("--log-level=3")
            opts.add_experimental_option("excludeSwitches", ["enable-logging"])

            svc = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=svc, options=opts)
            self.logger.success("Headless Chrome ready")
            return True
        except Exception as e:
            self.logger.error(f"Chrome init failed: {e}")
            return False

    def search(self, query: str) -> str:
        """Quick search via DuckDuckGo API"""
        try:
            url = f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1"
            r = requests.get(url, timeout=6)
            d = r.json()
            result = d.get("AbstractText") or d.get("Answer") or ""
            if result:
                return result[:350]
        except Exception:
            pass
        # Fallback: headless page text
        return self.get_page_text(f"https://duckduckgo.com/?q={quote_plus(query)}")

    def get_page_text(self, url: str) -> str:
        if not self._init_driver():
            return "Browser unavailable."
        self.driver.get(url)
        time.sleep(2)
        from selenium.webdriver.common.by import By
        try:
            return self.driver.find_element(By.TAG_NAME, "body").text[:600]
        except Exception:
            return "Could not read page."

    def open_url_visible(self, url: str) -> str:
        """Open in default browser (visible to user)"""
        import webbrowser
        webbrowser.open(url)
        return f"Opened {url} in your browser."

    def send_email_draft(self, content: str) -> str:
        url = f"https://mail.google.com/mail/?view=cm&fs=1&body={quote_plus(content)}"
        return self.open_url_visible(url)

    def handle_command(self, cmd: str) -> str:
        c = cmd.lower()

        if "youtube" in c:
            q = c.replace("youtube", "").replace("search", "").replace("on", "").strip()
            url = f"https://youtube.com/results?search_query={quote_plus(q)}" if q else "https://youtube.com"
            return self.open_url_visible(url)

        elif "search" in c or "google" in c or "find" in c:
            q = (c.replace("search", "").replace("google", "").replace("find", "")
                  .replace("online", "").replace("on the web", "").strip())
            result = self.search(q)
            return result or f"No results found for '{q}'."

        elif "email" in c:
            return self.send_email_draft(cmd)

        else:
            q = c.strip()
            return self.search(q)

    def close(self):
        if self.driver:
            self.driver.quit()
            self.driver = None
