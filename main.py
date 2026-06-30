"""微信抢单 v4 — 事件触发引擎

Architecture:
  CameraThread (capture + bottom-zone absdiff)
    → Frame_Queue (only on change)
    → WorkerPool (avatar→name OCR→keyword match)
    → Action_Queue
    → ExecutorThread (send reply)
"""

from __future__ import annotations

import ctypes
import sys
import threading
from pathlib import Path
from queue import Queue

import tkinter as tk

try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)
except Exception:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

from models import Config
from perception import CameraThread
from worker import WorkerPool
from ocr_engine import OcrEngine
from executor import ExecutorThread
from gui import App


def main():
    # Clean Pitch subdirs, preserve user folders
    pitch = Path(__file__).parent / "Pitch"
    pitch.mkdir(exist_ok=True)
    import shutil
    for sub in ["整体", "头像", "名字", "内容"]:
        subdir = pitch / sub
        if subdir.exists():
            shutil.rmtree(subdir)
        subdir.mkdir(exist_ok=True)

    config = Config.load()

    frame_queue: Queue = Queue(maxsize=10)
    action_queue: Queue = Queue(maxsize=100)
    stop_event = threading.Event()

    ocr = OcrEngine()

    camera: CameraThread = None
    workers: WorkerPool = None
    executor: ExecutorThread = None

    def on_start(cfg: Config):
        nonlocal camera, workers, executor
        stop_event.clear()
        config.region = cfg.region
        config.click_point = cfg.click_point

        camera = CameraThread(config, frame_queue, stop_event)
        camera.start()

        workers = WorkerPool(config, frame_queue, action_queue,
                             stop_event, ocr, app.status_callback)
        workers.start()

        executor = ExecutorThread(config, action_queue,
                                  app.status_callback, stop_event)
        executor.start()

    def on_stop():
        stop_event.set()
        _drain(frame_queue)
        _drain(action_queue)

    root = tk.Tk()
    app = App(root, config, ocr, on_start, on_stop,
              get_last_frame=lambda: camera.last_frame if camera else None)
    root.mainloop()


def _drain(q: Queue):
    while not q.empty():
        try:
            q.get_nowait()
        except Exception:
            break


if __name__ == "__main__":
    main()
