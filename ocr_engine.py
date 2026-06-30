from __future__ import annotations

import io
import re as _re
from typing import Optional

import cv2
import numpy as np
from PIL import Image


def normalize_text(text: str) -> str:
    text = (text or "").replace(chr(65279), " ").replace(chr(8203), " ")
    text = text.replace("\r", " ").replace("\n", " ")
    text = _re.sub(r"\s+", " ", text)
    return text.strip()


def compact_text(text: str) -> str:
    return _re.sub(r"\s+", "", normalize_text(text)).lower()


def _filter_by_whitelist(text: str, whitelist: str) -> str:
    """Keep only characters present in whitelist."""
    if not whitelist:
        return text
    allowed = set(whitelist)
    return "".join(c for c in text if c in allowed)


class OcrEngine:
    """OCR engine using RapidOCR/PP-OCRv4 backend.

    PP-OCRv4 is accurate for low-contrast Chinese text.
    Initialized on the creating thread (should be main thread) to
    avoid Python 3.14 DLL loading issues from background threads.
    """

    supports_full_frame = True

    def __init__(self, use_winrt: bool = False):
        self._use_winrt = use_winrt
        self._winrt = None
        self._rapid = None

        if use_winrt:
            from winrt.windows.media.ocr import OcrEngine as WinOcr
            engine = WinOcr.try_create_from_user_profile_languages()
            if not engine:
                langs = WinOcr.available_recognizer_languages
                engine = WinOcr.try_create_from_language(langs[0])
            self._winrt = engine
        else:
            from rapidocr import RapidOCR
            self._rapid = RapidOCR()

    def _pil_to_bitmap(self, img: Image.Image):
        from winrt.windows.graphics.imaging import BitmapDecoder
        from winrt.windows.storage.streams import InMemoryRandomAccessStream, DataWriter
        buf = io.BytesIO()
        img.save(buf, format='BMP')
        stream = InMemoryRandomAccessStream()
        writer = DataWriter(stream)
        writer.write_bytes(buf.getvalue())
        writer.store_async().get()
        writer.detach_stream()
        stream.seek(0)
        return BitmapDecoder.create_async(stream).get().get_software_bitmap_async().get()

    def _enhance(self, img: Image.Image) -> Image.Image:
        """Standard CLAHE enhancement for WinRT OCR."""
        arr = np.asarray(img, dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        blur = cv2.GaussianBlur(enhanced, (0, 0), 0.8)
        sharpened = cv2.addWeighted(enhanced, 1.3, blur, -0.3, 0)
        return Image.fromarray(sharpened).convert("RGB")

    def recognize(self, img: Image.Image, char_whitelist: str = "") -> list[dict]:
        """OCR a PIL image using PP-OCRv4 (or WinRT if configured).

        Args:
            img: PIL Image in RGB.
            char_whitelist: If set, only keep these characters in output labels.

        Returns:
            list of dicts: {"label": str, "confidence": float, "pixel_bbox": [x1,y1,x2,y2]}
        """
        if self._use_winrt:
            return self._recognize_winrt(img, char_whitelist)
        return self._recognize_ppocr(img, char_whitelist)

    def _recognize_ppocr(self, img: Image.Image, char_whitelist: str = "") -> list[dict]:
        """PP-OCRv4 via RapidOCR backend."""
        output = self._rapid(np.asarray(img))
        results = []
        if output.boxes is not None:
            for box, txt, score in zip(output.boxes, output.txts, output.scores):
                text = normalize_text(txt)
                if not text:
                    continue
                if char_whitelist:
                    text = _filter_by_whitelist(text, char_whitelist)
                    text = normalize_text(text)
                    if not text:
                        continue
                xs = box[:, 0]
                ys = box[:, 1]
                results.append({
                    "label": text,
                    "confidence": float(score),
                    "pixel_bbox": [float(xs.min()), float(ys.min()),
                                   float(xs.max()), float(ys.max())],
                })
        return results

    def _recognize_winrt(self, img: Image.Image, char_whitelist: str = "") -> list[dict]:
        """Windows WinRT OCR fallback."""
        processed = self._enhance(img)
        bitmap = self._pil_to_bitmap(processed)
        result = self._winrt.recognize_async(bitmap).get()
        results = []
        for line in result.lines:
            text = normalize_text(line.text)
            if not text:
                continue
            if char_whitelist:
                text = _filter_by_whitelist(text, char_whitelist)
                text = normalize_text(text)
                if not text:
                    continue
            words = list(line.words) if line.words else []
            if not words:
                continue
            x = float(min(w.bounding_rect.x for w in words))
            y = float(min(w.bounding_rect.y for w in words))
            right = float(max(w.bounding_rect.x + w.bounding_rect.width for w in words))
            bottom = float(max(w.bounding_rect.y + w.bounding_rect.height for w in words))
            results.append({
                "label": text,
                "confidence": 0.90,
                "pixel_bbox": [x, y, right, bottom],
            })
        return results

    def recognize_text(self, img: Image.Image, char_whitelist: str = "") -> str:
        """Convenience: OCR and return concatenated text."""
        blocks = self.recognize(img, char_whitelist)
        return " ".join(b["label"] for b in blocks)
