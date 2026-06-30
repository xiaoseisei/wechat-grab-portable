"""v4 minimal GUI: config + region select + start/stop + log."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque

import tkinter as tk
from tkinter import ttk, scrolledtext

from models import Config
from region_selector import select_region, select_point


class App:
    def __init__(self, root: tk.Tk, config: Config, ocr,
                 on_start: callable, on_stop: callable,
                 get_last_frame: callable = lambda: None):
        self.root = root
        self.config = config
        self.ocr = ocr
        self.on_start = on_start
        self.on_stop = on_stop
        self._get_last_frame = get_last_frame
        self.running = False
        self.msg_queue: queue.Queue = queue.Queue()
        self._seen_keys: set[str] = set()
        self._seen_order: deque[str] = deque(maxlen=500)
        self._build()
        self._load_config()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(200, self._poll_msg_queue)

    def _build(self):
        self.root.title("微信抢单 v4 - 事件触发")
        self.root.geometry("1000x730")
        self.root.minsize(800, 580)

        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        cfg_frame = ttk.LabelFrame(main, text="配置", padding=8)
        cfg_frame.pack(fill=tk.X)

        ttk.Label(cfg_frame, text="发送人关键词：").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.var_keywords = tk.StringVar()
        ttk.Entry(cfg_frame, textvariable=self.var_keywords, width=30).grid(row=0, column=1, sticky=tk.EW, pady=2, padx=4)
        ttk.Label(cfg_frame, text="用 | 分隔").grid(row=0, column=2, sticky=tk.W)

        ttk.Label(cfg_frame, text="回复文本：").grid(row=1, column=0, sticky=tk.NW, pady=2)
        self.reply_text = tk.Text(cfg_frame, height=3, width=45, wrap=tk.WORD)
        self.reply_text.grid(row=1, column=1, columnspan=2, sticky=tk.EW, pady=2)

        ttk.Label(cfg_frame, text="变化灵敏度：").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.var_threshold = tk.StringVar(value="0.008")
        ttk.Entry(cfg_frame, textvariable=self.var_threshold, width=8).grid(row=2, column=1, sticky=tk.W, pady=2, padx=4)
        ttk.Label(cfg_frame, text="(0.005=极敏感 0.02=较稳)").grid(row=2, column=2, sticky=tk.W)

        ttk.Label(cfg_frame, text="触发冷却：").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.var_dedup_ttl = tk.StringVar(value="8.0")
        ttk.Entry(cfg_frame, textvariable=self.var_dedup_ttl, width=8).grid(row=3, column=1, sticky=tk.W, pady=2, padx=4)
        ttk.Label(cfg_frame, text="秒，防止同一发送人连续触发").grid(row=3, column=2, sticky=tk.W)

        reg_frame = ttk.LabelFrame(main, text="屏幕区域", padding=6)
        reg_frame.pack(fill=tk.X, pady=(8, 0))

        ttk.Label(reg_frame, text="消息流区域：").grid(row=0, column=0, sticky=tk.W)
        self.var_region = tk.StringVar(value="未设置")
        ttk.Label(reg_frame, textvariable=self.var_region, foreground="#666").grid(row=0, column=1, sticky=tk.W, padx=4)
        ttk.Button(reg_frame, text="框选", command=self._pick_region).grid(row=0, column=2, padx=2)

        ttk.Label(reg_frame, text="输入框：").grid(row=1, column=0, sticky=tk.W, pady=4)
        self.var_click = tk.StringVar(value="未设置")
        ttk.Label(reg_frame, textvariable=self.var_click, foreground="#666").grid(row=1, column=1, sticky=tk.W, padx=4)
        ttk.Button(reg_frame, text="标注", command=self._pick_click).grid(row=1, column=2, padx=2)

        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=(8, 0))

        self.btn_start = ttk.Button(btn_frame, text="启动", command=self._on_start)
        self.btn_start.pack(side=tk.LEFT, padx=2)
        self.btn_stop = ttk.Button(btn_frame, text="停止", command=self._on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=2)

        self.var_stop_after = tk.BooleanVar(value=self.config.stop_after_match)
        ttk.Checkbutton(btn_frame, text="命中后停止", variable=self.var_stop_after).pack(side=tk.LEFT, padx=8)
        ttk.Button(btn_frame, text="保存", command=self._on_save).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="测试", command=self._on_test).pack(side=tk.LEFT, padx=2)

        tbl_frame = ttk.LabelFrame(main, text="检测记录", padding=4)
        tbl_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        cols = ("time", "sender", "mode")
        self.tree = ttk.Treeview(tbl_frame, columns=cols, show="headings", height=10)
        self.tree.heading("time", text="时间")
        self.tree.heading("sender", text="发送人")
        self.tree.heading("mode", text="模式")
        self.tree.column("time", width=80)
        self.tree.column("sender", width=180)
        self.tree.column("mode", width=120)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb = ttk.Scrollbar(tbl_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.tag_configure("match", background="#d6f5d6")
        self.tree.tag_configure("obs", background="#fff")

        log_frame = ttk.LabelFrame(main, text="日志", padding=4)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        self.log = scrolledtext.ScrolledText(log_frame, height=6, state=tk.DISABLED, wrap=tk.WORD)
        self.log.pack(fill=tk.BOTH, expand=True)
        self.log.tag_config("match", foreground="#0a7d27", font=("Microsoft YaHei", 9, "bold"))
        self.log.tag_config("normal", foreground="#222")
        self.log.tag_config("error", foreground="#c00")

    def _load_config(self):
        self.var_keywords.set(" | ".join(self.config.sender_keywords))
        self.reply_text.delete("1.0", tk.END)
        if self.config.replies:
            self.reply_text.insert("1.0", self.config.replies[0])
        self.var_threshold.set(str(self.config.change_threshold))
        self.var_dedup_ttl.set(str(self.config.dedup_ttl))
        if self.config.region:
            r = self.config.region
            self.var_region.set(f"({r['left']},{r['top']}) {r['width']}x{r['height']}")
        if self.config.click_point:
            c = self.config.click_point
            self.var_click.set(f"({c['x']}, {c['y']})")

    def _collect(self) -> Config:
        try:
            threshold = float(self.var_threshold.get())
        except ValueError:
            threshold = 0.008

        try:
            dedup_ttl = float(self.var_dedup_ttl.get())
        except ValueError:
            dedup_ttl = 8.0

        return Config(
            region=self.config.region,
            click_point=self.config.click_point,
            sender_keywords=[s.strip() for s in self.var_keywords.get().split("|") if s.strip()],
            replies=[self.reply_text.get("1.0", tk.END).rstrip()],
            stop_after_match=self.var_stop_after.get(),
            change_threshold=threshold,
            dedup_ttl=dedup_ttl,
        )

    def _pick_region(self):
        def done(box):
            if box is None:
                return
            self.config.region = {"left": box.left, "top": box.top,
                                  "width": box.width, "height": box.height}
            self.var_region.set(f"({box.left},{box.top}) {box.width}x{box.height}")
            self._log(f"框选消息流区域 {box.width}x{box.height} @({box.left},{box.top})")
        self.root.after(300, lambda: select_region(self.root, done))

    def _pick_click(self):
        def done(box):
            if box is None:
                return
            self.config.click_point = {"x": box.cx, "y": box.cy}
            self.var_click.set(f"({box.cx}, {box.cy})")
            self._log(f"标注输入框 ({box.cx}, {box.cy})")
        self.root.after(300, lambda: select_point(self.root, done))

    def _on_start(self):
        cfg = self._collect()
        errs = cfg.validate()
        if errs:
            for e in errs:
                self._log(e, "error")
            return
        cfg.save()
        self.config.apply_runtime_from(cfg)
        self.running = True
        self._seen_keys.clear()
        self._seen_order.clear()
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        for row in self.tree.get_children():
            self.tree.delete(row)
        self.on_start(cfg)
        self._log(f"启动 (灵敏度 {cfg.change_threshold}, 冷却 {cfg.dedup_ttl}s)")
        self.root.after(200, self._poll_msg_queue)

    def _on_stop(self):
        self.running = False
        self.on_stop()
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self._log("停止")

    def _on_save(self):
        cfg = self._collect()
        cfg.save()
        self.config.apply_runtime_from(cfg)
        self._load_config()
        self._log("已保存")

    def _on_test(self):
        cfg = self._collect()
        if not cfg.region:
            self._log("请先框选消息流区域", "error")
            return
        self._log("测试中...")

        def run():
            from PIL import Image
            import numpy as np
            import mss
            from ocr_engine import OcrEngine
            from cognition import detect_avatars, extract_sender_name, sender_matches

            _ocr = OcrEngine()
            try:
                r = cfg.region
                with mss.mss() as sct:
                    shot = sct.grab({"left": r["left"], "top": r["top"],
                                     "width": r["width"], "height": r["height"]})
                img = Image.fromarray(np.array(shot)[:, :, :3][:, :, ::-1])

                avatars = detect_avatars(img)
                self.msg_queue.put(("log", (f"头像: {len(avatars)} 个", "normal")))

                for av in avatars:
                    name = extract_sender_name(img, av, _ocr)
                    tag = "✓" if name and sender_matches(name, cfg.sender_keywords) else "  "
                    self.msg_queue.put(("log", (f"  {tag} y={av.bbox[1]:.0f}-{av.bbox[3]:.0f} -> {name!r}", "normal")))

                self.msg_queue.put(("log", ("测试完成", "normal")))
            except Exception as e:
                self.msg_queue.put(("log", (f"错误: {e}", "error")))
            self.msg_queue.put(("test_done", None))

        threading.Thread(target=run, daemon=True).start()
        self.root.after(200, self._poll_msg_queue)

    def _on_close(self):
        self._on_stop()
        self.root.destroy()

    def _log(self, msg: str, tag: str = "normal"):
        self.log.config(state=tk.NORMAL)
        self.log.insert(tk.END, f"[{time.strftime('%H:%M:%S')}] {msg}\n", tag)
        self.log.see(tk.END)
        self.log.config(state=tk.DISABLED)

    def status_callback(self, typ: str, *args):
        self.msg_queue.put((typ, args))

    def _poll_msg_queue(self):
        try:
            while True:
                typ, args = self.msg_queue.get_nowait()
                if typ == "log":
                    tag = args[1] if len(args) > 1 else "normal"
                    self._log(str(args[0]), tag)
                elif typ == "detect":
                    data = args[0]
                    key = str(data.get("key", ""))
                    if key in self._seen_keys:
                        continue
                    if len(self._seen_order) == self._seen_order.maxlen:
                        old = self._seen_order.popleft()
                        self._seen_keys.discard(old)
                    self._seen_order.append(key)
                    self._seen_keys.add(key)

                    ts = time.strftime("%H:%M:%S")
                    self.tree.insert("", 0, values=(
                        ts, data.get("name", ""), data.get("mode", "")),
                        tags=("match",) if data.get("mode") == "trigger" else ("obs",))

                    if data.get("mode") == "trigger":
                        self._log(f"触发 -> {data.get('name', '')}", "match")
                elif typ == "test_done":
                    pass
        except queue.Empty:
            pass
        if self.running:
            self.root.after(200, self._poll_msg_queue)
