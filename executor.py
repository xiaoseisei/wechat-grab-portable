"""v4 executor: consumes action_queue, sends reply on sender match."""

from __future__ import annotations

import random
import threading
import time
from queue import Queue

from models import ChatMessage, Config


class ExecutorThread(threading.Thread):
    def __init__(self, config: Config, action_queue: Queue,
                 status_callback: callable, stop_event: threading.Event):
        super().__init__(name="ExecutorThread", daemon=True)
        self.config = config
        self.action_queue = action_queue
        self.status_callback = status_callback
        self.stop_event = stop_event
        self._cooldown_until = 0.0

    def run(self):
        while not self.stop_event.is_set():
            try:
                msg = self.action_queue.get(timeout=0.5)
            except Exception:
                continue

            if time.time() < self._cooldown_until:
                self.status_callback("detect", {
                    "name": msg.sender,
                    "has_avatar": True,
                    "content": "",
                    "mode": "cooldown",
                })
                continue

            self.status_callback("detect", {
                "name": msg.sender,
                "has_avatar": True,
                "content": "",
                "mode": "trigger",
            })
            self._send_reply()

            if self.config.stop_after_match:
                self.status_callback("log", "stop after match")
                self.status_callback("stop_request", None)
                break

    def _send_reply(self):
        replies = [r.strip() for r in self.config.replies if r.strip()]
        if not replies or not self.config.click_point:
            self.status_callback("log", "cannot send reply: missing text or click point")
            return

        text = random.choice(replies)
        x, y = self.config.click_point["x"], self.config.click_point["y"]

        try:
            import ctypes
            import pyperclip

            user32 = ctypes.windll.user32

            user32.SetCursorPos(x, y)
            time.sleep(0.005)
            user32.mouse_event(0x0002, 0, 0, 0, 0)
            user32.mouse_event(0x0004, 0, 0, 0, 0)

            pyperclip.copy(text)
            time.sleep(0.005)
            user32.keybd_event(0x11, 0, 0, 0)
            user32.keybd_event(ord("V"), 0, 0, 0)
            user32.keybd_event(ord("V"), 0, 0x0002, 0)
            user32.keybd_event(0x11, 0, 0x0002, 0)

            time.sleep(0.005)
            user32.keybd_event(0x0D, 0, 0, 0)
            user32.keybd_event(0x0D, 0, 0x0002, 0)

            self._cooldown_until = time.time() + 1.2
            self.status_callback("log", f"sent reply: {text[:60]}")

        except Exception as e:
            self.status_callback("log", f"send failed: {e}")
