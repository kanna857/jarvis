"""
Vision Agent (Background Mode)
- No visible window
- Screenshot capture + OCR
- GPT-4o Vision for screen understanding
- Face/object detection on request
- Webcam runs hidden, frames stored in memory
"""

import cv2
import numpy as np
import threading
import time
import base64
from utils.logger import JarvisLogger
from utils.config import Config


class VisionAgent:
    def __init__(self, config: Config):
        self.config = config
        self.logger = JarvisLogger("Vision")
        self.cap = None
        self.running = False
        self.current_frame = None
        self._stop = threading.Event()

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._init_mediapipe()
        self._init_yolo()
        self.logger.success("Vision agent ready (background mode)")

    def _init_mediapipe(self):
        try:
            import mediapipe as mp
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                max_num_hands=1,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.7,
            )
            self.mp_available = True
        except ImportError:
            self.mp_available = False

    def _init_yolo(self):
        try:
            from ultralytics import YOLO
            self.yolo = YOLO("yolov8n.pt")
            self.yolo_available = True
        except ImportError:
            self.yolo_available = False

    def run_background(self):
        """
        Silently capture webcam frames in the background.
        No cv2.imshow — purely in-memory.
        """
        self.cap = cv2.VideoCapture(self.config.CAMERA_INDEX)
        if not self.cap.isOpened():
            self.logger.warning("Webcam not available — vision capture disabled.")
            return
        self.running = True
        self.logger.info("Webcam capturing silently...")
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = frame
            time.sleep(0.05)  # ~20 fps
        self.cap.release()

    def capture_screenshot(self) -> np.ndarray:
        """Capture full screen without opening any window"""
        import pyautogui
        from PIL import Image
        pil_img = pyautogui.screenshot()
        frame = np.array(pil_img)
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def run_ocr(self, image: np.ndarray = None) -> str:
        """Run OCR on screen or given image"""
        try:
            import pytesseract
            if image is None:
                image = self.capture_screenshot()
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            text = pytesseract.image_to_string(gray)
            return text.strip()
        except ImportError:
            return "Tesseract not installed."
        except Exception as e:
            return f"OCR error: {e}"

    def analyze_screen_with_ai(self, openai_client, question: str = "What's on the screen?") -> str:
        """Send screenshot to GPT-4o / Groq Vision"""
        screen = self.capture_screenshot()
        _, buf = cv2.imencode(".jpg", screen, [cv2.IMWRITE_JPEG_QUALITY, 70])
        b64 = base64.b64encode(buf).decode("utf-8")
        try:
            model_n = "gpt-4o"
            if hasattr(openai_client, "base_url") and "groq" in str(openai_client.base_url):
                model_n = "meta-llama/llama-4-scout-17b-16e-instruct"
                
            resp = openai_client.chat.completions.create(
                model=model_n,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }],
                max_tokens=400,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"Vision AI error: {e}"

    def count_faces(self) -> int:
        if self.current_frame is None:
            return 0
        gray = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
        return len(faces)

    def detect_objects(self) -> list[str]:
        if not self.yolo_available or self.current_frame is None:
            return []
        results = self.yolo(self.current_frame, verbose=False)
        labels = []
        for r in results:
            for box in r.boxes:
                labels.append(self.yolo.names[int(box.cls)])
        return list(set(labels))[:8]

    def detect_gesture(self) -> str | None:
        if not self.mp_available or self.current_frame is None:
            return None
        rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        lm = result.multi_hand_landmarks[0].landmark
        if lm[4].y < lm[3].y and all(lm[f].y > lm[f-2].y for f in [8, 12, 16, 20]):
            return "thumbs_up"
        if all(lm[f].y < lm[f-2].y for f in [8, 12, 16, 20]):
            return "open_palm"
        return None

    def handle_command(self, cmd: str) -> str:
        if any(k in cmd for k in ["screen", "what's on", "error", "read"]):
            text = self.run_ocr()
            if text:
                return f"I can read: {text[:300]}"
            return "Screen appears to have no readable text."
        elif "face" in cmd or "who" in cmd:
            n = self.count_faces()
            return f"I detect {n} face{'s' if n != 1 else ''} in the webcam view."
        elif "object" in cmd or "see" in cmd or "look" in cmd:
            objs = self.detect_objects()
            return f"I can see: {', '.join(objs)}." if objs else "No objects detected."
        elif "gesture" in cmd:
            g = self.detect_gesture()
            return f"Gesture detected: {g}." if g else "No gesture detected."
        return "Vision command not understood."

    def stop(self):
        self._stop.set()
        if self.cap:
            self.cap.release()
