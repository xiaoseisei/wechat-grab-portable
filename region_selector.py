"""屏幕区域框选工具：拖拽选矩形区域后返回坐标。"""

from __future__ import annotations

import logging
import tkinter as tk
from dataclasses import dataclass
from typing import Callable, Optional

log = logging.getLogger(__name__)


@dataclass
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def cx(self) -> int:
        return (self.left + self.right) // 2

    @property
    def cy(self) -> int:
        return (self.top + self.bottom) // 2

    def is_valid(self, min_size: int = 10) -> bool:
        return self.width >= min_size and self.height >= min_size


class RegionSelector:
    """全屏遮罩 + 拖拽，返回 Box。"""

    def __init__(
        self,
        parent: tk.Tk,
        on_done: Callable[[Optional[Box]], None],
        hint: str = "拖动鼠标框选右侧消息流区域，不要包含左侧会话列表、顶部栏或底部输入框（Esc 取消）",
    ):
        self._parent = parent
        self._on_done = on_done
        self._hint = hint
        self._root: Optional[tk.Toplevel] = None
        self._canvas: Optional[tk.Canvas] = None
        self._start_x = 0
        self._start_y = 0
        self._rect_id: Optional[int] = None
        self._result: Optional[Box] = None

    def show(self) -> None:
        self._root = tk.Toplevel(self._parent)
        self._root.attributes("-fullscreen", True)
        self._root.attributes("-alpha", 0.30)
        self._root.configure(bg="black")
        self._root.attributes("-topmost", True)
        self._root.title("区域选择")

        self._canvas = tk.Canvas(self._root, cursor="cross", bg="black", highlightthickness=0)
        self._canvas.pack(fill=tk.BOTH, expand=True)

        sw = self._root.winfo_screenwidth()
        self._canvas.create_text(
            sw // 2, 40,
            text=self._hint,
            fill="yellow",
            font=("Microsoft YaHei", 16, "bold"),
        )

        self._canvas.bind("<Button-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)
        self._root.bind("<Escape>", lambda _e: self._finish(None))
        self._root.protocol("WM_DELETE_WINDOW", lambda: self._finish(None))

        self._root.grab_set()
        self._root.wait_window()

    def _on_press(self, event: tk.Event) -> None:
        self._start_x = event.x_root
        self._start_y = event.y_root
        if self._rect_id is not None:
            self._canvas.delete(self._rect_id)
            self._rect_id = None

    def _on_drag(self, event: tk.Event) -> None:
        if self._rect_id is not None:
            self._canvas.delete(self._rect_id)
        x1 = min(self._start_x, event.x_root)
        y1 = min(self._start_y, event.y_root)
        x2 = max(self._start_x, event.x_root)
        y2 = max(self._start_y, event.y_root)
        self._rect_id = self._canvas.create_rectangle(
            x1, y1, x2, y2,
            outline="red", width=2, dash=(4, 2),
        )

    def _on_release(self, event: tk.Event) -> None:
        x1 = min(self._start_x, event.x_root)
        y1 = min(self._start_y, event.y_root)
        x2 = max(self._start_x, event.x_root)
        y2 = max(self._start_y, event.y_root)
        self._finish(Box(left=x1, top=y1, right=x2, bottom=y2))

    def _finish(self, box: Optional[Box]) -> None:
        self._result = box
        try:
            if self._root is not None:
                self._root.destroy()
        except Exception:
            pass
        try:
            self._on_done(box)
        except Exception as e:
            log.warning("on_done callback failed: %s", e)


def select_region(parent: tk.Tk, on_done: Callable[[Optional[Box]], None]) -> None:
    RegionSelector(parent=parent, on_done=on_done).show()


def select_point(parent: tk.Tk, on_done: Callable[[Optional[Box]], None]) -> None:
    RegionSelector(
        parent=parent,
        on_done=on_done,
        hint="请标注输入框位置，消息流区域仍需另外框选（Esc 取消）",
    ).show()
