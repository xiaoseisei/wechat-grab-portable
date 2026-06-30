"""v4 cognition: avatar detection, sender OCR, and event alignment."""

from __future__ import annotations

import hashlib
import time

import cv2
import numpy as np
from PIL import Image

from models import AvatarAnchor, ChatMessage, Config
from ocr_engine import OcrEngine, compact_text, normalize_text

AVATAR_SCAN_RATIO = 0.18
AVATAR_DIAMETER_RANGE = (28, 56)
AVATAR_CONTOUR_AREA_RANGE = (500, 3500)
AVATAR_HEADER_Y = 70
AVATAR_MIN_Y_SPACING = 20

NAME_ABOVE_AVATAR_OFFSET = 55
NAME_RIGHT_EXTEND = 150
NAME_REGION_HEIGHT = 24

EVENT_BAND_MIN_HEIGHT = 72
SCROLL_MATCH_MAX_MEAN_DIFF = 28.0

COMMON_UI_LABELS = {
    "\u641c\u7d22",  # 搜索
    "\u6587\u4ef6",  # 文件
    "\u804a\u5929\u8bb0\u5f55",  # 聊天记录
    "\u5c0f\u7a0b\u5e8f",  # 小程序
    "\u89c6\u9891\u53f7",  # 视频号
    "\u76f4\u64ad",  # 直播
    "\u670b\u53cb\u5708",  # 朋友圈
    "\u89c6\u9891",  # 视频
    "\u56fe\u7247",  # 图片
    "\u8bed\u97f3",  # 语音
    "\u7ea2\u5305",  # 红包
    "\u8f6c\u8d26",  # 转账
    "\u4f4d\u7f6e",  # 位置
    "\u540d\u7247",  # 名片
    "\u6536\u85cf",  # 收藏
    "\u5361\u5305",  # 卡包
    "\u8bbe\u7f6e",  # 设置
    "\u9000\u51fa",  # 退出
    "\u66f4\u591a",  # 更多
    "\u5206\u4eab",  # 分享
    "\u7f6e\u9876",  # 置顶
    "\u5220\u9664",  # 删除
}


def detect_avatars(img: Image.Image) -> list[AvatarAnchor]:
    """Find avatar icons on the left side using edge detection + contour analysis."""
    rgb = np.asarray(img, dtype=np.uint8)
    h, w = rgb.shape[:2]
    scan_w = int(w * AVATAR_SCAN_RATIO)
    left_strip = rgb[:, :scan_w]

    gray = cv2.cvtColor(left_strip, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    kernel = np.ones((3, 3), dtype=np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    avatars: list[AvatarAnchor] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < AVATAR_CONTOUR_AREA_RANGE[0] or area > AVATAR_CONTOUR_AREA_RANGE[1]:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        if y < AVATAR_HEADER_Y:
            continue
        if cw < AVATAR_DIAMETER_RANGE[0] or cw > AVATAR_DIAMETER_RANGE[1]:
            continue
        if ch < AVATAR_DIAMETER_RANGE[0] or ch > AVATAR_DIAMETER_RANGE[1]:
            continue
        aspect = max(cw, ch) / max(min(cw, ch), 1)
        if aspect > 1.8:
            continue
        avatars.append(AvatarAnchor(
            center_y=y + ch / 2.0,
            bbox=(float(x), float(y), float(x + cw), float(y + ch)),
        ))

    avatars.sort(key=lambda a: a.center_y)

    if len(avatars) > 1:
        merged = [avatars[0]]
        for cur in avatars[1:]:
            prev = merged[-1]
            if abs(cur.center_y - prev.center_y) < AVATAR_MIN_Y_SPACING:
                prev_w = prev.bbox[2] - prev.bbox[0]
                prev_h = prev.bbox[3] - prev.bbox[1]
                cur_w = cur.bbox[2] - cur.bbox[0]
                cur_h = cur.bbox[3] - cur.bbox[1]
                prev_aspect = abs(prev_w / max(prev_h, 1) - 1)
                cur_aspect = abs(cur_w / max(cur_h, 1) - 1)
                if cur_aspect < prev_aspect:
                    merged[-1] = cur
            else:
                merged.append(cur)
        return merged
    return avatars


def _is_ui_label(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    if len(t) == 1 and t.isascii() and t.isalpha():
        return True
    if t in COMMON_UI_LABELS:
        return True
    if t.startswith("[") and t.endswith("]"):
        return True
    if "XD:" in t:
        return True
    return False


def _is_content_like_label(text: str) -> bool:
    t = normalize_text(text)
    if not t:
        return True
    lowered = compact_text(t)
    if ":" in t or "：" in t:
        return True
    if any(token in lowered for token in ("抖音名字", "抖音号", "userid", "合作码", "手机号")):
        return True
    digit_count = sum(ch.isdigit() for ch in t)
    if digit_count >= 8:
        return True
    return False


def _bubble_bbox(bubble: dict) -> tuple[float, float, float, float]:
    bbox = bubble.get("bbox", (0.0, 0.0, 0.0, 0.0))
    return float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])


def _bubble_matches(cur: dict, prev: dict, overlap_threshold: float, center_tolerance: float) -> bool:
    if cur.get("side") != prev.get("side"):
        return False

    ax1, ay1, ax2, ay2 = _bubble_bbox(cur)
    bx1, by1, bx2, by2 = _bubble_bbox(prev)
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    if inter_w > 0 and inter_h > 0:
        cur_area = max((ax2 - ax1) * (ay2 - ay1), 1.0)
        prev_area = max((bx2 - bx1) * (by2 - by1), 1.0)
        overlap = (inter_w * inter_h) / min(cur_area, prev_area)
        if overlap >= overlap_threshold:
            return True

    cur_cx = (ax1 + ax2) / 2.0
    cur_cy = (ay1 + ay2) / 2.0
    prev_cx = (bx1 + bx2) / 2.0
    prev_cy = (by1 + by2) / 2.0
    return abs(cur_cx - prev_cx) <= 48.0 and abs(cur_cy - prev_cy) <= center_tolerance


def detect_message_bubbles(img: Image.Image) -> list[dict]:
    """Detect rough left white / right green bubble regions for gating only."""
    rgb = np.asarray(img, dtype=np.uint8)
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    left_band = hsv[:, : int(w * 0.55)]
    right_band = hsv[:, int(w * 0.45) :]

    # Adaptive white bubble threshold based on background V value
    bg_x = min(w - 1, int(w * 0.4)) if w > 0 else 0
    bg_y = min(h - 1, 80) if h > 0 else 0
    bg_v = hsv[bg_y, bg_x][2] if h > 0 and w > 0 else 240
    
    if bg_v > 247:
        # White background -> white bubbles are actually gray shapes
        white_mask = cv2.inRange(left_band, (0, 0, 220), (180, 40, 245))
    else:
        # Gray background -> white bubbles are white shapes
        white_mask = cv2.inRange(left_band, (0, 0, 244), (180, 40, 255))

    green_mask = cv2.inRange(right_band, (35, 20, 120), (95, 255, 255))

    kernel = np.ones((5, 5), dtype=np.uint8)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)

    def _extract(mask: np.ndarray, x_offset: int, side: str) -> list[dict]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bubbles: list[dict] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 220:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 28 or bh < 18:
                continue
            bubbles.append({
                "side": side,
                "bbox": (float(x + x_offset), float(y), float(x + x_offset + bw), float(y + bh)),
                "area": float(area),
            })
        return bubbles

    bubbles = _extract(white_mask, 0, "left_white")
    bubbles.extend(_extract(green_mask, int(w * 0.45), "right_green"))
    return bubbles


def bubble_gate_signal(bubbles: list[dict]) -> tuple[bool, bool]:
    """Return (has_right_green, has_left_white) for worker gating."""
    has_right_green = any(b["side"] == "right_green" for b in bubbles)
    has_left_white = any(b["side"] == "left_white" for b in bubbles)
    return has_right_green, has_left_white


def bubble_transition_signal(
    current_bubbles: list[dict],
    previous_bubbles: list[dict],
    event_band_top: float | None = None,
    overlap_threshold: float = 0.35,
    center_tolerance: float = 18.0,
) -> tuple[bool, bool, bool]:
    """Return new right-green / left-white signals and whether the left event band changed."""
    current_right = [b for b in current_bubbles if b.get("side") == "right_green"]
    current_left = [b for b in current_bubbles if b.get("side") == "left_white"]
    previous_right = [b for b in previous_bubbles if b.get("side") == "right_green"]
    previous_left = [b for b in previous_bubbles if b.get("side") == "left_white"]

    def _new_bubbles(current: list[dict], previous: list[dict]) -> list[dict]:
        used = [False] * len(previous)
        new_items: list[dict] = []
        for bubble in current:
            matched = False
            for idx, prev in enumerate(previous):
                if used[idx]:
                    continue
                if _bubble_matches(bubble, prev, overlap_threshold, center_tolerance):
                    used[idx] = True
                    matched = True
                    break
            if not matched:
                new_items.append(bubble)
        return new_items

    new_right_green = _new_bubbles(current_right, previous_right)
    new_left_white = _new_bubbles(current_left, previous_left)
    if event_band_top is None:
        left_event_band_changed = bool(new_left_white)
    else:
        left_event_band_changed = any(_bubble_bbox(b)[3] >= event_band_top for b in new_left_white)

    return bool(new_right_green), bool(new_left_white), left_event_band_changed

def extract_sender_name(img: Image.Image, avatar: AvatarAnchor, ocr: OcrEngine, bubbles: list[dict] | None = None) -> str:
    """OCR only the compact sender crop above/right of the avatar, excluding bubble regions."""
    w, h = img.width, img.height
    y_avatar_top = int(avatar.bbox[1])
    # The nickname starts next to the avatar, in y range [y_avatar_top - 5, y_avatar_top + 24]
    y1 = max(0, y_avatar_top - 5)
    y2 = min(h, y_avatar_top + 24)

    if bubbles is None:
        bubbles = detect_message_bubbles(img)

    ax1, ay1, ax2, ay2 = avatar.bbox
    avatar_h = ay2 - ay1
    associated_bubble = None
    min_dist_y = float("inf")
    for b in bubbles:
        if b["side"] != "left_white":
            continue
        bx1, by1, bx2, by2 = b["bbox"]
        if bx1 >= ax1:
            dist_y = abs(by1 - ay1)
            if dist_y < avatar_h * 1.5:
                if dist_y < min_dist_y:
                    min_dist_y = dist_y
                    associated_bubble = b

    if associated_bubble is not None:
        by1 = associated_bubble["bbox"][1]
        y2 = max(y1 + 10, min(y2, int(by1)))

    if y1 >= y2:
        return ""

    cx = int((avatar.bbox[0] + avatar.bbox[2]) / 2)
    x1 = cx
    x2 = min(w, cx + NAME_RIGHT_EXTEND)
    if x1 >= x2:
        return ""

    region = img.crop((x1, y1, x2, y2))
    if region.width <= 0 or region.height <= 0:
        return ""

    from PIL import ImageDraw
    draw = ImageDraw.Draw(region)
    for b in bubbles:
        bx1, by1, bx2, by2 = b["bbox"]
        ox1 = max(0, int(bx1 - x1))
        oy1 = max(0, int(by1 - y1))
        ox2 = min(region.width, int(bx2 - x1))
        oy2 = min(region.height, int(by2 - y1))
        if ox1 < ox2 and oy1 < oy2:
            draw.rectangle([ox1, oy1, ox2, oy2], fill=(255, 255, 255))

    # Add 10px white border padding to help text detector find the narrow line stably
    from PIL import ImageOps
    region = ImageOps.expand(region, border=10, fill=(255, 255, 255))

    max_w, max_h = 200, 80
    scale = min(2.0, max_w / max(region.width, 1), max_h / max(region.height, 1))
    scale = max(1.0, scale)
    region = region.resize(
        (max(1, int(region.width * scale)), max(1, int(region.height * scale))),
        Image.LANCZOS,
    )

    lines = ocr.recognize(region)
    if not lines:
        return ""

    sorted_lines = sorted(lines, key=lambda r: r["pixel_bbox"][1])
    for line in sorted_lines:
        label = normalize_text(line.get("label", ""))
        if not label or _is_ui_label(label) or _is_content_like_label(label):
            continue
        if label.isdigit():
            continue
        if len(compact_text(label)) <= 12:
            return label
    return ""

def frame_changed(
    current: Image.Image,
    previous: Image.Image,
    threshold: float,
) -> bool:
    """Compare two full frames using absdiff. Returns True if changed enough."""
    cur = np.asarray(current.convert("L"), dtype=np.int16)
    prev = np.asarray(previous.convert("L"), dtype=np.int16)

    if cur.shape != prev.shape:
        return True

    diff = np.abs(cur - prev)
    ratio = float((diff > 18).sum()) / float(diff.size)
    if ratio >= threshold:
        return True

    # Spatial concentration check: a localised change (e.g. one new message
    # bubble) may fall below the global threshold on a large frame.  Divide
    # the frame into cells and fire if any single cell is dense enough.
    h, w = diff.shape
    cell_h, cell_w = 50, 80
    local_threshold = threshold * 2.5
    for y in range(0, h, cell_h):
        for x in range(0, w, cell_w):
            cell = diff[y:y + cell_h, x:x + cell_w]
            cell_ratio = float((cell > 18).sum()) / float(cell.size)
            if cell_ratio >= local_threshold:
                return True
    return False


def estimate_vertical_shift(
    current: Image.Image,
    previous: Image.Image,
    max_shift: int = 120,
) -> tuple[int, float]:
    """Estimate how many pixels the chat list moved upward."""
    cur = np.asarray(current.convert("L"), dtype=np.int16)
    prev = np.asarray(previous.convert("L"), dtype=np.int16)

    if cur.shape != prev.shape:
        return 0, float("inf")

    h, _ = cur.shape
    max_shift = max(0, min(int(max_shift), h - 1))

    best_shift = 0
    best_score = float("inf")
    for dy in range(0, max_shift + 1):
        overlap = h - dy
        if overlap <= 0:
            break
        diff = np.abs(cur[:overlap] - prev[dy:dy + overlap])
        score = float(diff.mean())
        if score < best_score:
            best_score = score
            best_shift = dy

    return best_shift, best_score


def event_band_top_for_shift(frame_height: int, shift: int) -> int:
    band_height = max(EVENT_BAND_MIN_HEIGHT, int(shift))
    return max(0, frame_height - band_height)


def pick_avatar_for_event(
    avatars: list[AvatarAnchor],
    event_band_top: float,
    event_band_bottom: float | None = None,
) -> AvatarAnchor | None:
    """Choose the lowest avatar that overlaps the active event band."""
    if not avatars:
        return None

    candidates = [
        av for av in avatars
        if av.bbox[3] >= event_band_top and (
            event_band_bottom is None or av.bbox[1] <= event_band_bottom
        )
    ]
    if not candidates:
        candidates = avatars

    return max(candidates, key=lambda av: (av.bbox[3], av.center_y))


def msg_key(sender: str, avatar_y: float) -> str:
    band = int(avatar_y / 20) * 20
    raw = f"{compact_text(sender)}||{band}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


class TriggerGuard:
    """Prevent same sender re-triggering within TTL."""

    def __init__(self, ttl: float = 8.0, same_sender_gap: float = 40.0):
        self._ttl = ttl
        self._same_sender_gap = same_sender_gap
        self._triggered: dict[str, float] = {}
        self._recent_sender_y: dict[str, tuple[float, float]] = {}

    def describe_block(
        self,
        key: str,
        sender: str | None = None,
        avatar_y: float | None = None,
    ) -> tuple[str, str]:
        now = time.time()
        expiry = self._triggered.get(key)
        if expiry is not None and now < expiry:
            return "还在冷却", f"ttl_left={max(0.0, expiry - now):.1f}s"

        if sender is not None and avatar_y is not None:
            recent = self._recent_sender_y.get(sender)
            if recent is not None:
                recent_until, recent_y = recent
                delta_y = abs(avatar_y - recent_y)
                if now < recent_until and delta_y < self._same_sender_gap:
                    return "同人重复触发", f"delta_y={delta_y:.1f} gap_limit={self._same_sender_gap:.1f}"
        return "", ""

    def can_trigger(
        self,
        key: str,
        sender: str | None = None,
        avatar_y: float | None = None,
    ) -> bool:
        reason, _ = self.describe_block(key, sender, avatar_y)
        return not reason

    def mark_triggered(
        self,
        key: str,
        sender: str | None = None,
        avatar_y: float | None = None,
    ):
        expiry = time.time() + self._ttl
        self._triggered[key] = expiry
        if sender is not None and avatar_y is not None:
            self._recent_sender_y[sender] = (expiry, avatar_y)

    def expire(self):
        now = time.time()
        stale = [k for k, v in self._triggered.items() if now >= v]
        for k in stale:
            del self._triggered[k]
        stale_sender = [k for k, (expiry, _) in self._recent_sender_y.items() if now >= expiry]
        for k in stale_sender:
            del self._recent_sender_y[k]

def sender_matches(sender: str, keywords: list[str]) -> bool:
    sk = sender.replace(" ", "").lower()
    if not sk:
        return False
    for kw in keywords:
        kwk = kw.replace(" ", "").lower()
        if kwk and (kwk in sk or sk in kwk):
            return True
    return False


