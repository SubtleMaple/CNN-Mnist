#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2022/4/26
# @Author  : zhangyunfei
# @File    : mnist_draw.py
# @Software: PyCharm
"""
    MNIST 手写数字识别 - 手写板 GUI
    用鼠标在画布上写数字，模型实时给出识别结果和各类别概率。
"""

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageOps, ImageTk
import torch
from torchvision import transforms
import numpy as np
import os
import sys

# 确保脚本能找到同目录下的模块（mnist_infer）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
os.chdir(SCRIPT_DIR)

from mnist_infer import Pred


class HandwritingBoard:
    """基于 tkinter 的手写板，用于 MNIST 手写数字识别。"""

    CANVAS_SIZE = 280       # 画布显示尺寸（最终缩放为 28×28 送入模型）
    BRUSH_RADIUS = 8        # 笔刷半径（画起来流畅）
    MODEL_INPUT_SIZE = 28   # 模型要求的输入尺寸

    def __init__(self):
        self.window = tk.Tk()
        self.window.title("MNIST 手写数字识别")
        self.window.resizable(False, False)

        # ---- 初始化绘图表面（PIL Image）----
        self._init_image()

        # ---- 加载训练好的模型 ----
        self._load_model()

        # ---- 构建 UI ----
        self._build_ui()

        # ---- 鼠标状态 ----
        self._last_pos = None

    # ==================== 初始化 ====================

    def _init_image(self):
        """创建一张白色 PIL 图像作为绘图缓冲区。"""
        self.image = Image.new("RGB", (self.CANVAS_SIZE, self.CANVAS_SIZE), "white")
        self.draw = ImageDraw.Draw(self.image)

    def _load_model(self):
        """加载训练好的 CNN 模型。"""
        try:
            self.predictor = Pred()
            self.model_loaded = True
        except Exception as e:
            self.predictor = None
            self.model_loaded = False
            print(f"[警告] 模型加载失败: {e}")

    # ==================== UI 搭建 ====================

    def _build_ui(self):
        """搭建 tkinter 用户界面。"""
        main = ttk.Frame(self.window, padding=15)
        main.pack()

        # --- 标题 ---
        ttk.Label(
            main,
            text="在下方方框中用鼠标写一个数字 (0-9)",
            font=("Microsoft YaHei", 12)
        ).pack(pady=(0, 10))

        # --- 画布（加边框） ---
        canvas_frame = tk.Frame(main, bd=2, relief="sunken", bg="gray")
        canvas_frame.pack()

        self.canvas = tk.Canvas(
            canvas_frame,
            width=self.CANVAS_SIZE,
            height=self.CANVAS_SIZE,
            bg="white",
            cursor="crosshair",
            highlightthickness=0
        )
        self.canvas.pack()

        # 提示文字
        self.canvas.create_text(
            self.CANVAS_SIZE // 2, self.CANVAS_SIZE // 2,
            text="在这里写数字", fill="lightgray",
            font=("Microsoft YaHei", 16), tags="hint"
        )

        # 绑定鼠标事件
        self.canvas.bind("<Button-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        # --- 按钮 ---
        btn_frame = ttk.Frame(main)
        btn_frame.pack(pady=10)

        ttk.Button(btn_frame, text="清空", command=self.clear, width=10).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="识别", command=self.predict, width=10).pack(side="left", padx=5)
        
        # 分割线
        ttk.Separator(main, orient="horizontal").pack(fill="x", pady=5)

        # --- 模型输入预览（28×28 放大显示） ---
        preview_frame = ttk.Frame(main)
        preview_frame.pack(pady=5)

        ttk.Label(preview_frame, text="模型看到的 (28×28)：",
                  font=("Microsoft YaHei", 9)).pack(side="left", padx=(0, 10))

        self.preview_img = ImageTk.PhotoImage(
            Image.new("RGB", (140, 140), "gray")
        )
        self.preview_label = ttk.Label(preview_frame, image=self.preview_img)
        self.preview_label.pack(side="left")

        # --- 预测结果 ---
        self.result_var = tk.StringVar(value="等待绘制…")
        ttk.Label(
            main,
            textvariable=self.result_var,
            font=("Microsoft YaHei", 16, "bold"),
            foreground="#1976D2"
        ).pack(pady=5)

        # --- 各类别概率条 ---
        ttk.Label(
            main, text="各类别概率：", font=("Microsoft YaHei", 10, "bold")
        ).pack(anchor="w")

        self.prob_frame = ttk.Frame(main)
        self.prob_frame.pack(fill="x", pady=5)

        self.bars = {}       # digit -> Progressbar
        self.pct_labels = {} # digit -> Label (百分比文字)

        for digit in range(10):
            row = ttk.Frame(self.prob_frame)
            row.pack(fill="x", pady=1)

            ttk.Label(row, text=f"  {digit}  ", width=5, font=("Consolas", 9)).pack(side="left")

            bar = ttk.Progressbar(row, length=220, mode="determinate", maximum=100)
            bar.pack(side="left", padx=3)
            self.bars[digit] = bar

            pct = ttk.Label(row, text="0.0%", width=7, font=("Consolas", 8))
            pct.pack(side="left")
            self.pct_labels[digit] = pct

        # --- 状态栏 ---
        status_text = "模型已加载 ✓" if self.model_loaded else "模型未加载 ✗"
        self.status_var = tk.StringVar(value=status_text)
        ttk.Label(
            main,
            textvariable=self.status_var,
            font=("Microsoft YaHei", 8),
            foreground="gray"
        ).pack(pady=(10, 0))

    # ==================== 鼠标绘图 ====================

    def _on_mouse_down(self, event):
        """鼠标按下 —— 开始绘制。"""
        self._last_pos = (event.x, event.y)
        # 清除提示文字
        self.canvas.delete("hint")

    def _on_mouse_move(self, event):
        """鼠标拖动 —— 持续绘制。"""
        if self._last_pos is None:
            return

        x1, y1 = self._last_pos
        x2, y2 = event.x, event.y
        r = self.BRUSH_RADIUS

        # 在 tkinter 画布上绘制（视觉效果）
        self.canvas.create_oval(
            x2 - r, y2 - r, x2 + r, y2 + r,
            fill="black", outline="black", tags="drawing"
        )
        self.canvas.create_line(
            x1, y1, x2, y2,
            width=self.BRUSH_RADIUS * 2,
            fill="black", capstyle="round", tags="drawing"
        )

        # 在 PIL 图像上绘制（用于最终捕获）
        self.draw.ellipse(
            [x2 - r, y2 - r, x2 + r, y2 + r],
            fill="black"
        )
        self.draw.line(
            [x1, y1, x2, y2],
            fill="black", width=self.BRUSH_RADIUS * 2
        )

        self._last_pos = (x2, y2)

    def _on_mouse_up(self, event):
        """鼠标松开 —— 停止绘制。"""
        self._last_pos = None

    # ==================== 功能按钮 ====================

    def clear(self):
        """清空画布。"""
        self.canvas.delete("drawing")
        self._init_image()
        self.result_var.set("等待绘制…")
        for digit in range(10):
            self.bars[digit]["value"] = 0
            self.pct_labels[digit].config(text="0.0%")
        # 重置预览图
        self.preview_img = ImageTk.PhotoImage(
            Image.new("RGB", (140, 140), "gray")
        )
        self.preview_label.config(image=self.preview_img)

        # 重新显示提示文字
        self.canvas.create_text(
            self.CANVAS_SIZE // 2, self.CANVAS_SIZE // 2,
            text="在这里写数字", fill="lightgray",
            font=("Microsoft YaHei", 16), tags="hint"
        )

    def predict(self):
        """对当前画布内容进行识别。"""
        if not self.model_loaded:
            self.result_var.set("错误：模型未加载")
            return

        # 粗略检查是否为空画布
        extrema = self.image.getextrema()
        if all(ch[0] == 255 for ch in extrema):
            self.result_var.set("请先在画布上写一个数字！")
            return

        # 缩放至模型输入尺寸（28×28）
        img_resized = self.image.resize(
            (self.MODEL_INPUT_SIZE, self.MODEL_INPUT_SIZE),
            Image.LANCZOS
        )

        # 颜色反转：训练数据是白字黑底，画布是黑字白底，需要反转
        img_resized = ImageOps.invert(img_resized)

        # 更新预览图（28×28 放大到 140×140，NEAREST 保持像素可见）
        preview = img_resized.resize((140, 140), Image.NEAREST)
        self.preview_img = ImageTk.PhotoImage(preview)
        self.preview_label.config(image=self.preview_img)

        # 转为张量（与训练时格式一致）
        transform = transforms.ToTensor()
        img_tensor = transform(img_resized)
        img_tensor = img_tensor.view(1, 3, self.MODEL_INPUT_SIZE, self.MODEL_INPUT_SIZE)
        img_tensor = img_tensor.to(self.predictor.device)

        # 前向推理
        with torch.no_grad():
            output = self.predictor.model(img_tensor)
            probs = torch.softmax(output, dim=1).cpu().numpy()[0]
            pred_label = int(np.argmax(probs))
            confidence = probs[pred_label]

        # 更新界面
        self.result_var.set(f"预测结果：{pred_label}   置信度：{confidence:.1%}")

        for digit in range(10):
            self.bars[digit]["value"] = float(probs[digit] * 100)
            self.pct_labels[digit].config(text=f"{probs[digit]:.1%}")

    # ==================== 启动 ====================

    def run(self):
        """启动 tkinter 主循环。"""
        self.window.mainloop()


if __name__ == "__main__":
    app = HandwritingBoard()
    app.run()
