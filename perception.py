"""v4 perception: ImageGrab capture + full-frame absdiff change detection.

The user selects a region → that entire region is compared frame-to-frame.
If enough pixels changed → enqueue the frame for cognition.
"""

from __future__ import annotations

import threading
import time
from queue import Queue
from typing import Optional

from PIL import Image

from models import Config, Frame
from cognition import frame_changed


class CameraThread(threading.Thread):
    """Capture via PIL.ImageGrab, compare full frame with absdiff."""

    def __init__(self, config: Config, frame_queue: Queue, stop_event: threading.Event):
        super().__init__(name="CameraThread", daemon=True)
        self.config = config
        self.frame_queue = frame_queue
        self.stop_event = stop_event
        self._frame_id = 0
        self._prev_img: Optional[Image.Image] = None
        self.last_frame: Optional[Image.Image] = None

    def run(self):
        from PIL import ImageGrab
        r = self.config.region
        bbox = (r["left"], r["top"], r["left"] + r["width"], r["top"] + r["height"])

        idle_count = 0

        while not self.stop_event.is_set():
            try:
                img = ImageGrab.grab(bbox=bbox)
            except Exception as e:
                print(f"[Camera] grab error: {e}")
                time.sleep(0.5)
                continue

            self._frame_id += 1
            self.last_frame = img
            frame = Frame(image=img, timestamp=time.time(), frame_id=self._frame_id)

            if self._prev_img is None:
                self._prev_img = img
                print(f"[Camera] #{self._frame_id} baseline (first frame)")
                self.frame_queue.put(frame)
                time.sleep(self.config.poll_interval_active)
                continue

            changed = frame_changed(img, self._prev_img, self.config.change_threshold)

            if changed:
                self._prev_img = img
                idle_count = 0
                print(f"[Camera] #{self._frame_id} CHANGED → enqueue")
                self.frame_queue.put(frame)
                time.sleep(self.config.poll_interval_active)
            else:
                idle_count += 1
                # Refresh reference every ~2.5s to track gradual scroll
                if idle_count % 8 == 0:
                    self._prev_img = img
                time.sleep(self.config.poll_interval_idle)
