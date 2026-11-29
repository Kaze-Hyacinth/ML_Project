"""Desktop RPC product detector for a local webcam or an image file."""
import argparse
import json
import multiprocessing
import os
import sys
import threading
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from queue import Empty, Full, Queue
from time import perf_counter

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps

FROZEN = getattr(sys, "frozen", False)
ROOT = Path(sys._MEIPASS) if FROZEN else Path(__file__).resolve().parents[1]
APP_DATA = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "RPC-Checkout"
WEIGHTS = ROOT / "outputs/rpc_syn_45000/weights/best.pt"
CATALOG = ROOT / "data/processed/rpc/products.json"
PRICE_LIST = ROOT / "configs/rpc_prices.json"
if FROZEN:
    editable_prices = Path(sys.executable).with_name("rpc_prices.json")
    if editable_prices.is_file():
        PRICE_LIST = editable_prices
PALETTE = ("#39dfb5", "#ffcb69", "#79adff", "#f699c5", "#c4abff", "#abe47e")


@dataclass(frozen=True)
class ModelProfile:
    label: str
    weights: Path
    catalog: Path

    def is_available(self):
        return self.weights.is_file() and self.catalog.is_file()


MODEL_PROFILES = {
    "20": ModelProfile("20 类商品", ROOT / "outputs/rpc20_syn_render_ft_synval/weights/best.pt",
                       ROOT / "data/processed/rpc20_syn/products.json"),
    "200": ModelProfile("200 类商品", WEIGHTS, CATALOG),
}


@dataclass(frozen=True)
class Detection:
    box: tuple
    name: str
    confidence: float
    class_id: int


@dataclass(frozen=True)
class BillLine:
    name: str
    quantity: int
    unit_price: Decimal | None

    @property
    def subtotal(self):
        return None if self.unit_price is None else self.unit_price * self.quantity


def load_prices(price_path, catalog_path):
    config = json.loads(price_path.read_text(encoding="utf-8-sig"))
    if config["currency"] != "CNY":
        raise ValueError("价目表的 currency 必须为 CNY。")
    by_model = {}
    for item in config["items"]:
        model_name = item["model_name"]
        if model_name in by_model:
            raise ValueError(f"价目表中存在重复商品：{model_name}")
        try:
            price = Decimal(str(item["price_cny"]))
            if not price.is_finite() or price <= 0 or price != price.quantize(Decimal("0.01")):
                raise InvalidOperation
        except InvalidOperation as exc:
            raise ValueError(f"{model_name} 的单价必须是最多两位小数的正数。") from exc
        by_model[model_name] = price
    catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
    return {item["class_id"]: by_model[item["model_name"]] for item in catalog
            if item["model_name"] in by_model}


def make_bill(detections, prices):
    quantities = Counter(item.class_id for item in detections)
    names = {item.class_id: item.name for item in detections}
    lines = tuple(
        BillLine(names[class_id], quantities[class_id], prices.get(class_id))
        for class_id in sorted(quantities)
    )
    total = None if any(line.unit_price is None for line in lines) else sum(
        (line.subtotal for line in lines), Decimal("0.00")
    )
    return lines, total


def format_price(amount):
    return "未定价" if amount is None else f"¥{amount:.2f}"


class Detector:
    def __init__(self, weights, catalog, device, imgsz):
        for path in weights, catalog:
            if not path.is_file():
                raise FileNotFoundError(f"文件不存在：{path}")
        runtime = APP_DATA / "runtime" if FROZEN else ROOT / "offline/runtime"
        runtime.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(runtime))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        import torch
        from ultralytics import YOLO

        self.device = (0 if torch.cuda.is_available() else "cpu") if device == "auto" else (
            int(device) if device.isdecimal() else device
        )
        self.imgsz = imgsz
        entries = json.loads(catalog.read_text(encoding="utf-8-sig"))
        self.names = {item["class_id"]: item["product_name"] for item in entries}
        expected = {item["class_id"]: item["model_name"] for item in entries}
        self.model = YOLO(str(weights), task="detect")
        if self.model.names != expected:
            raise ValueError("权重类别与商品目录不匹配。")

    def infer(self, bgr, confidence):
        result = self.model.predict(
            source=bgr, imgsz=self.imgsz, conf=confidence, device=self.device, verbose=False
        )[0]
        if result.boxes is None:
            return []
        boxes = result.boxes
        return [
            Detection(tuple(box), self.names[int(cls)], score, int(cls))
            for box, score, cls in zip(
                boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()
            )
        ]


@lru_cache(maxsize=8)
def overlay_font(size):
    fonts = (
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    )
    for path in fonts:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def draw_detections(frame, detections, max_size=None):
    height, width = frame.shape[:2]
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if max_size:
        image.thumbnail(max_size, Image.Resampling.BILINEAR)
    sx, sy = image.width / width, image.height / height
    font = overlay_font(max(14, min(23, image.width // 42)))
    draw = ImageDraw.Draw(image)
    occupied = []
    tags = []
    for item in sorted(detections, key=lambda obj: (obj.box[1], obj.box[0])):
        x0, y0, x1, y1 = item.box
        left, right = [max(0, min(image.width - 1, round(x * sx))) for x in (x0, x1)]
        top, bottom = [max(0, min(image.height - 1, round(y * sy))) for y in (y0, y1)]
        color = PALETTE[item.class_id % len(PALETTE)]
        draw.rectangle((left, top, right, bottom), outline=color, width=2)
        label = f"{item.name} · {item.confidence:.0%}"
        _, text_top, text_right, text_bottom = draw.textbbox((0, 0), label, font=font)
        label_width, label_height = text_right + 12, text_bottom - text_top + 8
        # Try positions around this box; keep labels of nearby items readable.
        candidates = []
        for y in (top - label_height, bottom, top, bottom - label_height):
            for x in (left, right - label_width):
                x = max(0, min(x, image.width - label_width))
                y = max(0, min(y, image.height - label_height))
                candidates.append((x, y, x + label_width, y + label_height))
        def overlap(rect):
            x, y, r, b = rect
            return sum(max(0, min(r, r2) - max(x, x2)) * max(0, min(b, b2) - max(y, y2))
                       for x2, y2, r2, b2 in occupied)
        rect = min(candidates, key=overlap)
        occupied.append(rect)
        tags.append((rect, color, label, text_top))
    for rect, color, label, text_top in tags:
        x, y = rect[:2]
        draw.rounded_rectangle(rect, radius=4, fill="#172731", outline=color)
        draw.text((x + 6, y + 4 - text_top), label, fill="#ffffff", font=font)
    return image


def camera_loop(args, profile, index, stop, frames, messages, confidence):
    capture = None
    try:
        detector = Detector(profile.weights, profile.catalog, args.device, args.imgsz)
        if stop.is_set():
            return
        capture = cv2.VideoCapture(index)
        if not capture.isOpened():
            raise RuntimeError(f"无法打开摄像头 {index}。请检查权限或尝试其他编号。")
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        messages.put(("running", f"摄像头 {index} · 推理设备 {detector.device}"))
        while not stop.is_set():
            started = perf_counter()
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("未能读取摄像头画面。")
            detections = detector.infer(frame, confidence())
            packet = (frame, detections, 1 / max(perf_counter() - started, 1e-6))
            try:
                frames.put_nowait(packet)
            except Full:
                try:
                    frames.get_nowait()
                except Empty:
                    pass
                frames.put_nowait(packet)
    except Exception as exc:
        messages.put(("error", str(exc)))
    finally:
        if capture is not None:
            capture.release()
        messages.put(("stopped", ""))


def run_gui(args, profile, profiles, prices):
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    page, surface, border = "#f2f3ef", "#ffffff", "#d6dcd9"
    ink, muted, accent = "#172932", "#536873", "#194f54"
    stage_bg, pale = "#182a32", "#e5f1ef"
    navy, gold = "#112630", "#ffcb64"
    font = "Microsoft YaHei UI"

    root = tk.Tk()
    root.title("RPC 自助结算")
    root.geometry("1280x760")
    root.minsize(930, 570)
    root.configure(bg=page)

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TButton", font=(font, 10, "bold"), padding=(14, 9),
                    borderwidth=1, relief="flat", background="#eef4f1", foreground=ink,
                    bordercolor=border, focuscolor=accent)
    style.map("TButton", background=[("disabled", "#f2f5f3"), ("active", "#e1ece5")],
              foreground=[("disabled", "#81948a")])
    style.configure("Primary.TButton", foreground="white", background=accent, bordercolor=accent)
    style.map("Primary.TButton", foreground=[("disabled", "#81948a")],
              background=[("disabled", "#e2ebe5"), ("pressed", "#0e4e36"), ("active", "#107753")],
              bordercolor=[("disabled", "#e2ebe5")])
    style.configure("Pay.TButton", font=(font, 12, "bold"), padding=(12, 12),
                    foreground=navy, background=gold, borderwidth=0, focuscolor=navy)
    style.map("Pay.TButton", foreground=[("disabled", "#758587")],
              background=[("disabled", "#dce4e2"), ("pressed", "#eba840"), ("active", "#ffd584")])
    style.configure("TSpinbox", font=(font, 10), padding=(6, 5), background=page,
                    fieldbackground=surface, foreground=ink, bordercolor=border, arrowsize=12)
    style.configure("TCombobox", font=(font, 10), padding=(5, 4), foreground=ink,
                    fieldbackground=surface, bordercolor=border, arrowsize=12)
    style.configure("Horizontal.TScale", background="#6db394", troughcolor="#e1ece5",
                    bordercolor=surface, lightcolor="#6db394", darkcolor="#6db394")
    style.configure("Receipt.Treeview", rowheight=34, font=(font, 10), borderwidth=0,
                    background=surface, fieldbackground=surface, foreground=ink)
    style.configure("Receipt.Treeview.Heading", font=(font, 9, "bold"), foreground=muted,
                    background="#f1f6f3", padding=(6, 9), relief="flat", borderwidth=0)
    style.map("Receipt.Treeview.Heading", background=[("active", "#f1f6f3")])
    style.configure("Vertical.TScrollbar", background="#d9e6df", troughcolor=surface,
                    borderwidth=0, arrowsize=10)

    def label(parent, text, *, bg=surface, fg=ink, size=10, bold=False, **kwargs):
        face = (font, size, "bold" if bold else "normal")
        return tk.Label(parent, text=text, bg=bg, fg=fg, font=face, **kwargs)

    header = tk.Frame(root, bg=navy, padx=22, pady=12)
    header.pack(fill="x")
    mark = tk.Canvas(header, width=46, height=46, bg=navy, highlightthickness=0)
    mark.pack(side="left", padx=(0, 12))
    mark.create_oval(1, 1, 45, 45, fill="#27434a", outline="")
    for x, y, dx, dy in ((13, 13, 5, 5), (33, 13, -5, 5),
                         (13, 33, 5, -5), (33, 33, -5, -5)):
        mark.create_line(x + dx, y, x, y, x, y + dy, fill=gold, width=2, joinstyle="round")
    mark.create_line(17, 23, 29, 23, fill=gold, width=2)
    label(header, "RPC", bg=navy, fg="white", size=20, bold=True).pack(side="left")
    tk.Frame(header, width=1, height=22, bg="#486069").pack(side="left", padx=15)
    label(header, "自助收银台", bg=navy, fg="#e2eae8", size=14, bold=True).pack(side="left")
    clock = label(header, "", bg=navy, fg="#d2dfdf", size=10)
    clock.pack(side="right")

    def tick():
        clock.configure(text=datetime.now().strftime("%Y.%m.%d    %H:%M"))
        root.after(1000, tick)

    tick()
    shell = tk.Frame(root, bg=page, padx=18, pady=16)
    shell.pack(fill="both", expand=True)

    controls = tk.Frame(shell, bg=surface, highlightbackground=border, highlightthickness=1,
                        padx=14, pady=11)
    camera = tk.StringVar(value=str(args.camera))
    label(controls, "摄像头", fg=muted).pack(side="left")
    camera_input = ttk.Spinbox(controls, from_=0, to=16, width=5, textvariable=camera)
    camera_input.pack(side="left", padx=(7, 14))
    label(controls, "置信度", fg=muted).pack(side="left", padx=(18, 8))
    threshold = tk.DoubleVar(value=args.conf)
    threshold_value = args.conf
    threshold_label = label(controls, f"{args.conf:.0%}", fg=accent, bold=True, width=5)

    def change_threshold(value):
        nonlocal threshold_value
        threshold_value = float(value)
        threshold_label.configure(text=f"{threshold_value:.0%}")

    ttk.Scale(controls, from_=0.05, to=0.95, variable=threshold,
              command=change_threshold, length=130).pack(side="left")
    threshold_label.pack(side="left", padx=6)

    content = tk.Frame(shell, bg=page)
    content.pack(fill="both", expand=True)
    content.grid_columnconfigure(0, weight=1)
    content.grid_rowconfigure(0, weight=1)
    camera_panel = tk.Frame(content, bg=surface, padx=12, pady=12,
                            highlightbackground=border, highlightthickness=1)
    camera_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    camera_heading = tk.Frame(camera_panel, bg=surface)
    camera_heading.pack(fill="x", pady=(0, 11))
    label(camera_heading, "实时识别", size=14, bold=True).pack(side="left")
    choices = {entry.label: entry for entry in profiles}
    model_choice = tk.StringVar(value=profile.label)
    model_picker = ttk.Combobox(camera_heading, textvariable=model_choice, width=11,
                                values=tuple(choices), state="readonly")
    model_picker.pack(side="left", padx=(10, 0))
    settings_button = ttk.Button(camera_heading, text="设备设置")
    settings_button.pack(side="right", padx=(8, 0))
    camera_badge = label(camera_heading, "待开启", bg="#eff4f1", fg=muted, padx=10, pady=4, bold=True)
    camera_badge.pack(side="right")
    video = tk.Canvas(camera_panel, bg=stage_bg, highlightthickness=0)
    video.pack(fill="both", expand=True)

    panel = tk.Frame(content, bg=surface, padx=15, pady=14, width=440,
                     highlightbackground=border, highlightthickness=1)
    panel.grid(row=0, column=1, sticky="ns")
    panel.grid_propagate(False)
    panel.grid_columnconfigure(0, weight=1)
    panel.grid_rowconfigure(1, weight=1)
    receipt_heading = tk.Frame(panel, bg=surface)
    receipt_heading.grid(row=0, column=0, sticky="ew", pady=(0, 12))
    receipt_title = tk.Frame(receipt_heading, bg=surface)
    receipt_title.pack(side="left")
    receipt_id = label(receipt_title, "本次订单  #001", fg=muted, size=9)
    receipt_id.pack(anchor="w")
    label(receipt_title, "商品清单", size=17, bold=True).pack(anchor="w")
    count_label = label(receipt_heading, "0 件", bg=pale, fg=accent, bold=True, padx=10, pady=4)
    count_label.pack(side="right")

    table = tk.Frame(panel, bg=surface)
    table.grid(row=1, column=0, sticky="nsew")
    listings = ttk.Treeview(table, columns=("name", "count", "unit", "subtotal"),
                            show="headings", selectmode="none", style="Receipt.Treeview", height=3)
    listings.heading("name", text="商品")
    listings.heading("count", text="件数")
    listings.heading("unit", text="单价")
    listings.heading("subtotal", text="小计")
    listings.column("name", width=195, anchor="w")
    listings.column("count", width=40, anchor="center", stretch=False)
    listings.column("unit", width=66, anchor="e", stretch=False)
    listings.column("subtotal", width=78, anchor="e", stretch=False)
    scroll = ttk.Scrollbar(table, orient="vertical", command=listings.yview)
    listings.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    listings.pack(side="left", fill="both", expand=True)
    listings.tag_configure("alternate", background="#f6f9f7")
    empty_bill = label(table, "还没有识别到商品", fg=muted, size=10, padx=12, pady=6)
    empty_bill.place(relx=0.5, rely=0.48, anchor="center")

    summary = tk.Frame(panel, bg=navy, padx=16, pady=14)
    summary.grid(row=2, column=0, sticky="ew", pady=(12, 0))
    total_heading = label(summary, "预计合计", bg=navy, fg="#d5e4df", bold=True)
    total_heading.pack(anchor="w")
    total_label = tk.Label(summary, text="¥0.00", bg=navy, fg="white",
                           font=("Segoe UI", 34, "bold"))
    total_label.pack(anchor="w")
    billing_hint = label(summary, "演示价 · 请核对商品和数量", bg=navy, fg="#c8d7d8",
                         size=9, anchor="w", wraplength=345, justify="left")
    billing_hint.pack(fill="x", pady=(2, 0))
    actions = tk.Frame(panel, bg=surface)
    actions.grid(row=3, column=0, sticky="ew", pady=(11, 0))
    checkout_button = ttk.Button(actions, text="结算当前画面", style="Pay.TButton", state="disabled")
    checkout_button.pack(side="left", fill="x", expand=True)
    next_button = ttk.Button(actions, text="新一单", state="disabled")
    next_button.pack(side="right", padx=(8, 0))
    footer = tk.Frame(camera_panel, bg=page)
    footer.pack(side="bottom", fill="x", before=video)
    status = label(footer, "等待开启摄像头", bg=page, fg=muted, size=9, anchor="w",
                   wraplength=330, justify="left", padx=8, pady=6)
    status.pack(side="left", fill="x", expand=True)
    camera_action = ttk.Button(footer, text="开启摄像头", style="Primary.TButton")
    camera_action.pack(side="right", padx=4, pady=4)

    def toggle_settings():
        if controls.winfo_manager():
            controls.pack_forget()
            settings_button.configure(text="设备设置")
        else:
            controls.pack(before=content, fill="x", pady=(0, 12))
            settings_button.configure(text="收起设置")

    settings_button.configure(command=toggle_settings)
    frames, messages = Queue(maxsize=1), Queue()
    stop = threading.Event()
    worker = None
    photo = None
    preview_frame = None
    stream_status = ""
    camera_state = "待开启"
    failed = False
    current_bill = make_bill((), prices)
    bill_locked = False
    order_number = 1

    def display_bill(bill):
        lines, total = bill
        listings.delete(*listings.get_children())
        if lines:
            empty_bill.place_forget()
        else:
            empty_bill.place(relx=0.5, rely=0.48, anchor="center")
        for index, line in enumerate(lines):
            listings.insert("", "end", values=(
                line.name, line.quantity, format_price(line.unit_price), format_price(line.subtotal)
            ), tags=("alternate",) if index % 2 else ())
        count_label.configure(text=f"{sum(line.quantity for line in lines)} 件")
        total_heading.configure(text="结算金额" if bill_locked else "预计合计")
        total_label.configure(text=format_price(total), fg=gold if total is None or bill_locked else "white")
        if bill_locked:
            hint = "账单已锁定 · 点击「新一单」继续扫描"
        elif total is None:
            hint = "有商品未定价，请补齐单价后再结算"
        else:
            hint = "演示价 · 请核对商品和数量"
        billing_hint.configure(text=hint)
        checkout_button.configure(state=(
            "normal" if lines and total is not None and not bill_locked and not stop.is_set() else "disabled"
        ))
        next_button.configure(state="normal" if bill_locked else "disabled")

    def checkout():
        nonlocal bill_locked
        lines, total = current_bill
        if bill_locked or not lines or total is None or stop.is_set():
            return
        bill_locked = True
        display_bill(current_bill)
        update_badge()

    def new_order():
        nonlocal bill_locked, current_bill, preview_frame, order_number
        order_number += 1
        receipt_id.configure(text=f"本次订单  #{order_number:03d}")
        bill_locked = False
        current_bill = make_bill((), prices)
        display_bill(current_bill)
        update_badge()
        preview_frame = None
        redraw_video()

    def update_badge():
        model_picker.configure(state="disabled" if bill_locked or camera_state in (
            "连接中", "识别中", "正在停止"
        ) or len(choices) == 1 else "readonly")
        if bill_locked:
            text, bg, fg = "画面已锁定", "#fbefdc", "#81531c"
        elif camera_state == "识别中":
            text, bg, fg = camera_state, pale, accent
        elif camera_state == "连接失败":
            text, bg, fg = camera_state, "#fbebe7", "#a54834"
        else:
            text, bg, fg = camera_state, "#eff4f1", muted
        camera_badge.configure(text=text, bg=bg, fg=fg)

    def redraw_video(_event=None):
        nonlocal photo
        width, height = video.winfo_width(), video.winfo_height()
        x, y = width // 2, height // 2
        video.delete("all")
        if preview_frame is not None:
            frame, detections = preview_frame
            photo = ImageTk.PhotoImage(draw_detections(frame, detections, (max(1, width), max(1, height))))
            video.create_image(x, y, image=photo)
            return
        photo = None
        video.create_oval(x - 40, y - 67, x + 40, y + 13, fill="#233831", outline="")
        video.create_rectangle(x - 20, y - 38, x + 20, y - 13, outline="#9dd7b9", width=2)
        video.create_oval(x - 7, y - 32, x + 7, y - 18, outline="#9dd7b9", width=2)
        video.create_line(x - 12, y - 39, x - 7, y - 44, x + 7, y - 44, x + 12, y - 39,
                          fill="#9dd7b9", width=2)
        video.create_text(x, y + 36, text="开启摄像头查看识别结果", fill="#c6ded0", font=(font, 13))

    video.bind("<Configure>", redraw_video)

    def change_model(_event=None):
        nonlocal profile, prices, preview_frame, current_bill
        selected = choices[model_choice.get()]
        try:
            selected_prices = load_prices(args.prices, selected.catalog)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            model_choice.set(profile.label)
            status.configure(text=f"无法切换模型：{exc}")
            return
        profile = selected
        prices = selected_prices
        preview_frame = None
        current_bill = make_bill((), prices)
        display_bill(current_bill)
        redraw_video()
        status.configure(text=f"已选择 {profile.label} · 开启摄像头开始识别")

    model_picker.bind("<<ComboboxSelected>>", change_model)

    def start_camera():
        nonlocal worker, failed, camera_state
        try:
            index = int(camera.get())
            if index < 0:
                raise ValueError
        except ValueError:
            status.configure(text="请输入有效的摄像头编号。")
            return
        stop.clear()
        failed = False
        camera_action.configure(text="停止摄像头", command=stop_camera, style="TButton")
        camera_input.configure(state="disabled")
        status.configure(text=f"正在加载 {profile.label}模型并打开摄像头…")
        camera_state = "连接中"
        update_badge()
        worker = threading.Thread(
            target=camera_loop, args=(args, profile, index, stop, frames, messages, lambda: threshold_value),
            daemon=True
        )
        worker.start()

    def stop_camera():
        nonlocal camera_state
        stop.set()
        camera_action.configure(state="disabled")
        checkout_button.configure(state="disabled")
        status.configure(text="正在停止摄像头…")
        camera_state = "正在停止"
        update_badge()

    def update_view():
        nonlocal preview_frame, stream_status, failed, current_bill, camera_state
        try:
            frame, detections, fps = frames.get_nowait()
            if not bill_locked and not stop.is_set():
                preview_frame = (frame, detections)
                redraw_video()
                bill = make_bill(detections, prices)
                if bill != current_bill:
                    current_bill = bill
                    display_bill(current_bill)
                if stream_status:
                    status.configure(text=f"{stream_status} · {fps:.1f} FPS")
        except Empty:
            pass
        while not messages.empty():
            kind, message = messages.get_nowait()
            if kind == "running":
                stream_status = message
                status.configure(text=message)
                camera_state = "识别中"
            elif kind == "error":
                failed = True
                status.configure(text=message)
                camera_state = "连接失败"
            else:
                stream_status = ""
                if not bill_locked:
                    preview_frame = None
                    redraw_video()
                    current_bill = make_bill((), prices)
                    display_bill(current_bill)
                if not failed:
                    status.configure(text="摄像头已停止")
                    camera_state = "已停止"
                camera_action.configure(text="开启摄像头", command=start_camera, state="normal", style="Primary.TButton")
                camera_input.configure(state="normal")
            update_badge()
        root.after(30, update_view)

    def close():
        stop.set()
        if worker is not None and worker.is_alive():
            root.after(40, close)
        else:
            root.destroy()

    camera_action.configure(command=start_camera)
    checkout_button.configure(command=checkout)
    next_button.configure(command=new_order)
    update_badge()
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(30, update_view)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_PROFILES, help="RPC model preset (default: 20 when available)")
    parser.add_argument("--weights", type=Path, help="Override the preset's checkpoint path")
    parser.add_argument("--catalog", type=Path, help="Override the preset's product catalog path")
    parser.add_argument("--prices", type=Path, default=PRICE_LIST, help="Editable CNY price list for the GUI")
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA index")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--image", type=Path, help="Check one image without opening the GUI")
    preview_dir = APP_DATA if FROZEN else ROOT / "outputs"
    parser.add_argument("--output", type=Path, default=preview_dir / "rpc_inference_preview.jpg")
    args = parser.parse_args()
    if not 0.05 <= args.conf <= 0.95 or args.imgsz < 32 or args.camera < 0:
        parser.error("Use --conf 0.05–0.95, --imgsz >= 32 and a nonnegative camera index.")
    custom = bool(args.weights or args.catalog)
    model_key = args.model or ("20" if not custom and MODEL_PROFILES["20"].is_available() else "200")
    profile = MODEL_PROFILES[model_key]
    if custom:
        profile = ModelProfile("自定义模型", args.weights or profile.weights, args.catalog or profile.catalog)
    presets = [entry for entry in MODEL_PROFILES.values() if entry.is_available()]
    profiles = presets if profile in presets else [profile, *presets]
    if args.image:
        import numpy as np

        detector = Detector(profile.weights, profile.catalog, args.device, args.imgsz)
        with Image.open(args.image) as source:
            rgb = np.array(ImageOps.exif_transpose(source).convert("RGB"))
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        detections = detector.infer(frame, args.conf)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        draw_detections(frame, detections).save(args.output)
        print(f"{len(detections)} detections: {args.output}")
        for detection in detections:
            print(f"{detection.name} {detection.confidence:.0%}")
    else:
        try:
            if not profile.is_available():
                raise FileNotFoundError(f"模型或商品目录缺失：{profile.weights} / {profile.catalog}")
            prices = load_prices(args.prices, profile.catalog)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if FROZEN:
                raise ValueError(f"无法初始化模型和价目表：{exc}") from exc
            parser.error(f"无法初始化模型和价目表：{exc}")
        run_gui(args, profile, profiles, prices)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    # A windowed Windows executable has no standard streams.
    for stream in ("stdout", "stderr"):
        if getattr(sys, stream) is None:
            setattr(sys, stream, open(os.devnull, "w", encoding="utf-8"))
    try:
        main()
    except Exception as exc:
        if FROZEN:
            from tkinter import messagebox

            log = APP_DATA / "startup-error.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(traceback.format_exc(), encoding="utf-8")
            if "--image" not in sys.argv:
                messagebox.showerror("RPC 自助收银台", f"{exc}\n\n错误详情：{log}")
            raise SystemExit(1) from exc
        raise
