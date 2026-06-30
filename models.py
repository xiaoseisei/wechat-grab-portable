from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

CONFIG_PATH = Path(__file__).parent / "config.json"


@dataclass(frozen=True)
class Frame:
    image: 'Image.Image'
    timestamp: float
    frame_id: int


@dataclass(frozen=True)
class AvatarAnchor:
    center_y: float
    bbox: tuple[float, float, float, float]  # (left, top, right, bottom)


@dataclass(frozen=True)
class ChatMessage:
    sender: str
    anchor_y: float
    msg_bbox: tuple[float, float, float, float]
    timestamp: float
    key: str


@dataclass
class Config:
    region: Optional[dict] = None
    click_point: Optional[dict] = None
    sender_keywords: list[str] = field(default_factory=list)
    replies: list[str] = field(default_factory=list)
    stop_after_match: bool = True
    poll_interval_idle: float = 0.3
    poll_interval_active: float = 0.08
    change_threshold: float = 0.008
    dedup_ttl: float = 8.0

    def save(self):
        CONFIG_PATH.write_text(
            json.dumps(self.__dict__, ensure_ascii=False, indent=2),
            encoding="utf-8")

    @classmethod
    def load(cls) -> Config:
        if CONFIG_PATH.exists():
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        return cls()

    def apply_runtime_from(self, other: Config):
        self.region = other.region
        self.click_point = other.click_point
        self.sender_keywords = list(other.sender_keywords)
        self.replies = list(other.replies)
        self.stop_after_match = other.stop_after_match
        self.poll_interval_idle = other.poll_interval_idle
        self.poll_interval_active = other.poll_interval_active
        self.change_threshold = other.change_threshold
        self.dedup_ttl = other.dedup_ttl

    def validate(self) -> list[str]:
        errors = []
        if not self.region:
            errors.append("请先框选消息流区域")
        if not self.click_point:
            errors.append("请先标注输入框位置")
        if not self.sender_keywords:
            errors.append("请配置至少一个发送人关键词")
        return errors
