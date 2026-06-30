from __future__ import annotations

import threading
import time
from pathlib import Path
from queue import Queue

from models import ChatMessage, Config, Frame
from ocr_engine import OcrEngine
from cognition import (
    EVENT_BAND_MIN_HEIGHT,
    SCROLL_MATCH_MAX_MEAN_DIFF,
    bubble_transition_signal,
    detect_avatars,
    detect_message_bubbles,
    estimate_vertical_shift,
    event_band_top_for_shift,
    extract_sender_name,
    msg_key,
    pick_avatar_for_event,
    sender_matches,
    TriggerGuard,
)


def _is_existing_avatar_after_shift(
    avatar,
    previous_avatars,
    scroll_shift: float,
    tolerance: float = 24.0,
) -> bool:
    shift = max(0.0, float(scroll_shift))
    for prev in previous_avatars:
        if abs(avatar.center_y - (prev.center_y - shift)) <= tolerance:
            return True
    return False


def _is_settled_frame(
    bottom_y: float,
    previous_bottom_y: float | None,
    scroll_shift: float,
    avatar_count: int,
    previous_avatar_count: int | None,
    max_bottom_delta: float = 10.0,
    max_scroll_shift: float = 2.0,
) -> bool:
    if previous_bottom_y is None or previous_avatar_count is None:
        return False
    return (
        abs(bottom_y - previous_bottom_y) <= max_bottom_delta
        and abs(scroll_shift) <= max_scroll_shift
        and avatar_count == previous_avatar_count
    )


class WorkerPool:
    def __init__(self, config: Config, frame_queue: Queue, action_queue: Queue,
                 stop_event: threading.Event, ocr: OcrEngine, status_callback: callable):
        self.config = config
        self.frame_queue = frame_queue
        self.action_queue = action_queue
        self.stop_event = stop_event
        self.ocr = ocr
        self.status_callback = status_callback
        self._threads: list[threading.Thread] = []
        self._guard = TriggerGuard(ttl=config.dedup_ttl)
        self._baseline_until = time.time() + 3.0
        self._prev_frame_image = None
        self._prev_avatars = []
        self._settle_frames = 0
        self._settle_active = False
        self._settle_bottom_y: float | None = None
        self._settle_avatar_count: int | None = None
        self._suppress_until = 0.0
        self._suppress_sender: str | None = None

    def start(self):
        t = threading.Thread(target=self._worker_loop, name="Cognition", daemon=True)
        t.start()
        self._threads.append(t)

    def _worker_loop(self):
        frame_count = 0
        while not self.stop_event.is_set():
            try:
                frame = self.frame_queue.get(timeout=1.0)
                frame_count += 1
            except Exception:
                self._guard.expire()
                continue

            is_baseline = time.time() < self._baseline_until
            try:
                self._process_frame(frame, is_baseline)
            except Exception as e:
                self.status_callback("log", f"[Cognition] frame#{frame.frame_id} error: {e}")

        self.status_callback("log", f"[stopped] processed {frame_count} frames")

    def _arm_settle(self, bottom_y: float, avatar_count: int):
        self._settle_active = True
        self._settle_frames = 0
        self._settle_bottom_y = bottom_y
        self._settle_avatar_count = avatar_count

    def _update_settle(self, bottom_y: float, scroll_shift: float, avatar_count: int) -> bool:
        if not self._settle_active:
            return True

        if _is_settled_frame(
            bottom_y,
            self._settle_bottom_y,
            scroll_shift,
            avatar_count,
            self._settle_avatar_count,
        ):
            self._settle_frames += 1
        else:
            self._settle_frames = 0

        self._settle_bottom_y = bottom_y
        self._settle_avatar_count = avatar_count
        if self._settle_frames >= 3:
            self._settle_active = False
            return True
        return False

    def _arm_suppress(self, sender: str, seconds: float = 1.5):
        self._suppress_sender = sender.replace(" ", "").lower()
        self._suppress_until = time.time() + seconds

    def _is_suppressed(self, sender: str) -> bool:
        if self._suppress_sender is None:
            return False
        if time.time() >= self._suppress_until:
            return False
        return self._suppress_sender == sender.replace(" ", "").lower()

    def _bubble_gate_state(
        self,
        current_bubbles: list[dict],
        previous_bubbles: list[dict] | None,
        event_band_top: float | None = None,
    ) -> tuple[bool, str]:
        if previous_bubbles is None:
            return False, "right_new=0 left_new=0 band_changed=0"
        has_new_right_green, has_new_left_white, left_event_band_changed = bubble_transition_signal(
            current_bubbles,
            previous_bubbles,
            event_band_top=event_band_top,
        )
        detail = (
            f"right_new={int(has_new_right_green)} "
            f"left_new={int(has_new_left_white)} "
            f"band_changed={int(left_event_band_changed)}"
        )
        return has_new_right_green and not has_new_left_white and not left_event_band_changed, detail

    def _log_skip(
        self,
        frame_id: int,
        reason: str,
        name: str | None = None,
        extra: str = "",
    ):
        label = f"[frame#{frame_id}]"
        if name:
            label += f" {name}"
        message = f"{label} skipped ({reason})"
        if extra:
            message += f" {extra}"
        self.status_callback("log", message)

    def _process_frame(self, frame: Frame, is_baseline: bool):
        img = frame.image
        previous_img = self._prev_frame_image

        try:
            pitch = Path(__file__).parent / "Pitch"
            pitch.mkdir(exist_ok=True)
            if frame.frame_id % 5 == 0 or is_baseline:
                img.save(pitch / f"frame_{frame.frame_id:04d}.png")
        except Exception:
            pass

        avatars = detect_avatars(img)
        self.status_callback("log", f"[frame#{frame.frame_id}] avatars={len(avatars)}")
        if not avatars:
            self._log_skip(frame.frame_id, "未检测到头像")
            self._prev_frame_image = img
            return

        bubbles = detect_message_bubbles(img)

        event_band_top = max(0, img.height - EVENT_BAND_MIN_HEIGHT)
        scroll_shift = 0
        if previous_img is not None and previous_img.size == img.size:
            scroll_shift, scroll_score = estimate_vertical_shift(
                img,
                previous_img,
                max_shift=min(img.height // 2, 160),
            )
            if scroll_shift > 0 and scroll_score <= SCROLL_MATCH_MAX_MEAN_DIFF:
                event_band_top = event_band_top_for_shift(img.height, scroll_shift)
                self.status_callback(
                    "log",
                    f"[frame#{frame.frame_id}] scroll dy={scroll_shift} score={scroll_score:.1f}",
                )

        bottom_av = pick_avatar_for_event(avatars, event_band_top)
        if bottom_av is None:
            self._prev_frame_image = img
            return

        name = extract_sender_name(img, bottom_av, self.ocr, bubbles=bubbles)
        if not name:
            self._log_skip(frame.frame_id, "OCR未识别到姓名")
            self._prev_frame_image = img
            return

        if not sender_matches(name, self.config.sender_keywords):
            self._log_skip(frame.frame_id, "姓名不匹配关键词", name)
            self._prev_frame_image = img
            return

        key = msg_key(name, bottom_av.center_y)
        self.status_callback("detect", {
            "name": name,
            "has_avatar": True,
            "content": "",
            "mode": "observe",
            "key": key,
        })

        if is_baseline:
            self.status_callback("log", f"[baseline] record {name}")
            self._arm_settle(bottom_av.center_y, len(avatars))
            self._prev_avatars = avatars
            self._prev_frame_image = img
            return

        if self._settle_active:
            settled = self._update_settle(bottom_av.center_y, scroll_shift, len(avatars))
            if not settled:
                self._log_skip(
                    frame.frame_id,
                    "轻微抖动，继续观察",
                    name,
                    f"stable_frames={self._settle_frames} dy={scroll_shift:.1f}",
                )

        if _is_existing_avatar_after_shift(bottom_av, self._prev_avatars, scroll_shift):
            self._log_skip(frame.frame_id, "旧消息被滚动顶上来", name, f"key={key}")
            self._arm_settle(bottom_av.center_y, len(avatars))
            self._prev_avatars = avatars
            self._prev_frame_image = img
            return

        previous_bubbles = detect_message_bubbles(previous_img) if previous_img is not None and previous_img.size == img.size else None
        if self._is_suppressed(name) and self._should_suppress_for_bubbles(
            bubbles,
            previous_bubbles,
            event_band_top=event_band_top,
        ):
            self._log_skip(frame.frame_id, "自我发送，右侧绿色气泡新增", name, f"key={key}")
            self._prev_avatars = avatars
            self._prev_frame_image = img
            return

        block_reason, block_detail = self._guard.describe_block(key, name, bottom_av.center_y)
        if block_reason:
            self._log_skip(frame.frame_id, block_reason, name, f"{block_detail} key={key}")
            self._prev_avatars = avatars
            self._prev_frame_image = img
            return

        self._guard.mark_triggered(key, name, bottom_av.center_y)
        self._arm_suppress(name)
        self.status_callback("log", f"[trigger] {name} -> ActionQueue key={key}")

        try:
            from ocr_engine import compact_text
            ts = time.strftime("%H%M%S")
            d = Path(__file__).parent / "Pitch"
            d.mkdir(parents=True, exist_ok=True)
            img.save(d / f"trigger_{ts}_{compact_text(name)[:8]}.png")
        except Exception:
            pass

        msg = ChatMessage(
            sender=name,
            anchor_y=bottom_av.center_y,
            msg_bbox=bottom_av.bbox,
            timestamp=frame.timestamp,
            key=key,
        )
        self.action_queue.put(msg)
        self._prev_avatars = avatars
        self._prev_frame_image = img
