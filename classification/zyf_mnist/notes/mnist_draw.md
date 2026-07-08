# `mnist_draw.py` 逐行笔记

> 文件路径: `classification/zyf_mnist/mnist_draw.py` | 行数: ~288

---

## 文件作用概述

这个文件实现了一个**基于 tkinter 的手写板 GUI 应用**。用户可以用鼠标在画布上写数字（0-9），点击"识别"按钮后，程序把画布内容缩放为 28×28、做颜色反转、送入 CNN 模型推理，最后显示预测结果和 10 个类别的概率条。

这是整个项目的**交互式前端**，让深度学习模型真正"可玩可用"。

---

## 引入的库

### `import tkinter as tk`

| 项目 | 说明 |
|---|---|
| **来源** | Python 标准库（自带，无需安装） |
| **是什么** | Tkinter 是 Python 的标准 GUI 库，底层是 Tcl/Tk 图形工具包 |
| **这里用到** | `tk.Tk()` 创建窗口、`tk.Canvas` 画布、`tk.Frame` 容器、`tk.StringVar` 文本变量 |
| **as tk** | 给模块起别名，后面用 `tk.XXX` 代替 `tkinter.XXX` |

### `from tkinter import ttk`

| 项目 | 说明 |
|---|---|
| **来源** | tkinter 的子模块 |
| **是什么** | ttk（Themed Tkinter）提供了**带主题/样式的控件**，比原生 tkinter 控件更好看 |
| **这里用到** | `ttk.Frame`、`ttk.Label`、`ttk.Button`、`ttk.Separator`、`ttk.Progressbar` |

### `from PIL import Image, ImageDraw, ImageOps, ImageTk`

| 项目 | 说明 |
|---|---|
| **来源** | Pillow |
| `Image` | 创建和操作图片对象。这里创建 280×280 白色画布 |
| `ImageDraw` | 在 Image 上"画图"。这里画黑色笔触（线条+椭圆） |
| `ImageOps` | 图片操作函数集合。这里用 `invert()` 反转颜色 |
| `ImageTk` | 把 PIL Image 转成 tkinter 能显示的 PhotoImage |

### `import torch`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch |
| **这里用到** | `torch.no_grad()` 禁用梯度、`torch.softmax()` 转概率 |

### `from torchvision import transforms`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch torchvision |
| **这里用到** | `transforms.ToTensor()` — PIL Image → Tensor |

### `import numpy as np`

| 项目 | 说明 |
|---|---|
| **来源** | NumPy |
| **这里用到** | `np.argmax()` 找最大值索引 |

### `import os, sys`

| 项目 | 说明 |
|---|---|
| `os` | `os.path.dirname()`、`os.path.abspath()` 获取文件路径；`os.chdir()` 切换工作目录 |
| `sys` | `sys.path.insert()` 添加模块搜索路径 |

### `from mnist_infer import Pred`

| 项目 | 说明 |
|---|---|
| **来源** | 本项目 `mnist_infer.py` |
| **作用** | 导入预测器类，用于加载模型和执行推理 |

---

## 类详解

### `HandwritingBoard` — 手写板应用

**作用**: 封装整个 GUI 应用，包括窗口创建、画布管理、鼠标事件处理、模型推理和结果展示。

**设计思路**: 所有功能都在一个类中，通过 `__init__` 初始化，`run()` 启动。

---

## 逐行代码解释

### 文件头 + 导入

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2022/4/26
# @Author  : zhangyunfei
# @File    : mnist_draw.py
# @Software: PyCharm
```
> 详见 [`__init__.md`](__init__.md)。

```python
"""
    MNIST 手写数字识别 - 手写板 GUI
    用鼠标在画布上写数字，模型实时给出识别结果和各类别概率。
"""
```
- 模块 docstring，描述文件用途

---

```python
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageOps, ImageTk
import torch
from torchvision import transforms
import numpy as np
import os
import sys
```

### 路径设置

```python
# 确保脚本能找到同目录下的模块（mnist_infer）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
```
- `__file__` — 当前脚本的路径（可能是相对路径）
- `os.path.abspath(__file__)` — 转为绝对路径
- `os.path.dirname(...)` — 取目录部分（去掉文件名）
- 结果：`SCRIPT_DIR` = `'d:/项目论文/DL/classification/zyf_mnist'`
- **为什么需要**: 无论从哪里运行这个脚本，都能正确找到同目录下的模块

```python
sys.path.insert(0, SCRIPT_DIR)
```
- `sys.path` — Python 搜索模块的路径列表
- `.insert(0, ...)` — 把脚本目录**插入到搜索列表的最前面**
- 确保 `from mnist_infer import Pred` 能找到 `mnist_infer.py`

```python
os.chdir(SCRIPT_DIR)
```
- `os.chdir(目录)` — 切换当前工作目录
- **为什么需要**: `Pred` 类内部用相对路径 `'checkpoints/best_model.pth'` 加载模型，只有工作目录正确时才能找到文件

```python
from mnist_infer import Pred
```
- 导入预测器类（必须在 `sys.path` 和 `os.chdir` 之后）

---

### 类定义与类常量

```python
class HandwritingBoard:
    """基于 tkinter 的手写板，用于 MNIST 手写数字识别。"""
```

```python
    CANVAS_SIZE = 280       # 画布显示尺寸（最终缩放为 28×28 送入模型）
    BRUSH_RADIUS = 8        # 笔刷半径（画起来流畅）
    MODEL_INPUT_SIZE = 28   # 模型要求的输入尺寸
```
- **类常量**（写在类里但在方法外）：所有实例共享
- `CANVAS_SIZE = 280` — 画布 280×280 像素
  - 为什么是 280：是模型输入 28 的 10 倍，方便书写（太小没法写），又好缩放（恰好 10 倍）
- `BRUSH_RADIUS = 8` — 笔刷半径 8 像素（实际笔触宽 16）
  - 太小 → 笔画细，缩放后看不清
  - 太大 → 笔画粗，细节丢失
- `MODEL_INPUT_SIZE = 28` — 对应 MNIST 的 28×28

---

### `__init__()` — 初始化

```python
    def __init__(self):
```

```python
        self.window = tk.Tk()
```
- `tk.Tk()` — 创建**主窗口**
- 这是整个 GUI 应用的根窗口，所有控件都在它里面
- `Tk` 代表 Tkinter 的 Tk 类（Tcl/Tk 图形工具包的核心）

```python
        self.window.title("MNIST 手写数字识别")
```
- `.title(字符串)` — 设置窗口标题栏文字

```python
        self.window.resizable(False, False)
```
- `.resizable(width, height)` — 设置窗口是否可拖拽调整大小
- `False, False` — 宽度和高度都不可调
- **为什么禁用**: 画布大小是固定的，窗口变了画布不会自动适应，布局会乱

```python
        # ---- 初始化绘图表面（PIL Image）----
        self._init_image()
```
- 调用自定义方法创建白色 PIL 画布

```python
        # ---- 加载训练好的模型 ----
        self._load_model()
```
- 加载 CNN 模型

```python
        # ---- 构建 UI ----
        self._build_ui()
```
- 搭建 tkinter 界面

```python
        # ---- 鼠标状态 ----
        self._last_pos = None
```
- `_last_pos` — 记录上一次鼠标位置（用于画线时的连接）
- `None` 表示鼠标没有按下（初始状态）
- 下划线 `_` 开头是 Python 约定：表示"内部使用，不建议外部访问"

---

### `_init_image()` — 初始化绘图表面

```python
    def _init_image(self):
        """创建一张白色 PIL 图像作为绘图缓冲区。"""
```

```python
        self.image = Image.new("RGB", (self.CANVAS_SIZE, self.CANVAS_SIZE), "white")
```
- `Image.new(模式, 尺寸, 颜色)` — 创建一个新的 PIL Image
- `"RGB"` — RGB 彩色模式
- `(280, 280)` — 画布尺寸
- `"white"` — 初始背景色。Pillow 支持颜色名称字符串
- 结果：一张 280×280 的纯白图片

```python
        self.draw = ImageDraw.Draw(self.image)
```
- `ImageDraw.Draw(image)` — 创建一个"画笔"对象，绑定到 `self.image`
- 之后调用 `self.draw.line(...)`、`self.draw.ellipse(...)` 就能直接在 `self.image` 上画图
- **注意**: Draw 对象会直接修改绑定的 Image，不需要赋值回去

---

### `_load_model()` — 加载模型

```python
    def _load_model(self):
        """加载训练好的 CNN 模型。"""
```

```python
        try:
            self.predictor = Pred()
            self.model_loaded = True
```
- `try:` — 异常处理：尝试执行可能出错的代码
- `Pred()` — 创建预测器，内部加载 `checkpoints/best_model.pth`
- 如果成功 → `self.model_loaded = True`

```python
        except Exception as e:
            self.predictor = None
            self.model_loaded = False
            print(f"[警告] 模型加载失败: {e}")
```
- `except Exception as e:` — 捕获任何异常
- 如果模型文件不存在或损坏，程序不会崩溃，只是标记 `model_loaded = False`
- `f"...{e}"` — f-string（格式化字符串），把变量 `e` 的值嵌入字符串

---

### `_build_ui()` — 搭建界面

```python
    def _build_ui(self):
        """搭建 tkinter 用户界面。"""
```

```python
        main = ttk.Frame(self.window, padding=15)
```
- `ttk.Frame(父容器, ...)` — 创建一个带主题的框架（容器）
- `self.window` — 框架放在主窗口内
- `padding=15` — 框架内边距 15 像素

```python
        main.pack()
```
- `.pack()` — tkinter 的**几何管理器**之一
- 把框架"打包"到父窗口中，自动调整大小和位置
- pack 按顺序堆叠控件（默认从上到下）

---

#### 标题文字

```python
        ttk.Label(
            main,
            text="在下方方框中用鼠标写一个数字 (0-9)",
            font=("Microsoft YaHei", 12)
        ).pack(pady=(0, 10))
```
- `ttk.Label(父容器, text=文字, font=字体)` — 标签控件
- `font=("Microsoft YaHei", 12)` — 微软雅黑，12 号字
- `.pack(pady=(0, 10))` — 上边距 0，下边距 10

---

#### 画布

```python
        canvas_frame = tk.Frame(main, bd=2, relief="sunken", bg="gray")
```
- `tk.Frame(...)` — 原生 tk 框架（不是 ttk，因为 ttk.Frame 不支持 bg 属性）
- `bd=2` — 边框宽度 2 像素
- `relief="sunken"` — 边框样式为"凹陷"效果
- `bg="gray"` — 灰色背景（作为画布的边框色）

```python
        canvas_frame.pack()
```

```python
        self.canvas = tk.Canvas(
            canvas_frame,
            width=self.CANVAS_SIZE,
            height=self.CANVAS_SIZE,
            bg="white",
            cursor="crosshair",
            highlightthickness=0
        )
```
- `tk.Canvas(...)` — **画布控件**，tkinter 的绘图区域
- `width=280, height=280` — 画布大小
- `bg="white"` — 白色背景
- `cursor="crosshair"` — 鼠标移到画布上时显示十字光标
- `highlightthickness=0` — 去掉画布默认的焦点高亮边框

```python
        self.canvas.pack()
```

---

#### 提示文字

```python
        self.canvas.create_text(
            self.CANVAS_SIZE // 2, self.CANVAS_SIZE // 2,
            text="在这里写数字", fill="lightgray",
            font=("Microsoft YaHei", 16), tags="hint"
        )
```
- `.create_text(x, y, ...)` — 在画布上创建文字
- `280//2, 280//2` — 居中位置（140, 140）
- `fill="lightgray"` — 浅灰色文字（作为水印提示）
- `tags="hint"` — 给这个文字打标签
  - 标签相当于给控件分组，之后可以用 `canvas.delete("hint")` 一键删除

---

#### 绑定鼠标事件

```python
        self.canvas.bind("<Button-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)
```
- `.bind(事件, 回调函数)` — 绑定事件处理器
- `<Button-1>` — 鼠标左键按下
- `<B1-Motion>` — 鼠标左键按住并拖动
- `<ButtonRelease-1>` — 鼠标左键松开
- 当事件发生时，tkinter 自动调用对应的回调函数，并传入一个 `Event` 对象（包含鼠标坐标等信息）

---

#### 按钮

```python
        btn_frame = ttk.Frame(main)
        btn_frame.pack(pady=10)
```

```python
        ttk.Button(btn_frame, text="清空", command=self.clear, width=10).pack(
            side="left", padx=5
        )
```
- `ttk.Button(父容器, text=文字, command=回调, width=宽度)` — 按钮控件
- `command=self.clear` — 点击按钮时调用 `self.clear()` 方法
- `width=10` — 按钮宽度（字符数，非像素）
- `.pack(side="left", padx=5)` — 左对齐排列，左右各 5px 间距

```python
        ttk.Button(btn_frame, text="识别", command=self.predict, width=10).pack(
            side="left", padx=5
        )
```
- "识别"按钮，点击时调用 `self.predict()`

---

#### 分隔线

```python
        ttk.Separator(main, orient="horizontal").pack(fill="x", pady=5)
```
- `ttk.Separator(...)` — 分隔线控件
- `orient="horizontal"` — 水平方向
- `.pack(fill="x")` — 水平方向填满整个容器宽度

---

#### 模型输入预览

```python
        preview_frame = ttk.Frame(main)
        preview_frame.pack(pady=5)
```

```python
        ttk.Label(preview_frame, text="模型看到的 (28×28)：",
                  font=("Microsoft YaHei", 9)).pack(side="left", padx=(0, 10))
```
- 预览区域的说明文字

```python
        self.preview_img = ImageTk.PhotoImage(
            Image.new("RGB", (140, 140), "gray")
        )
```
- `ImageTk.PhotoImage(pil_image)` — 把 PIL Image 转成 tkinter 能显示的图片对象
- 初始显示一张 140×140 的灰色占位图（28×28 放大 5 倍）
- **关键**: `PhotoImage` 对象必须保存在实例属性中（`self.preview_img`），否则会被 Python 垃圾回收，导致图片不显示

```python
        self.preview_label = ttk.Label(preview_frame, image=self.preview_img)
```
- 创建一个显示图片的 Label

```python
        self.preview_label.pack(side="left")
```

---

#### 预测结果显示

```python
        self.result_var = tk.StringVar(value="等待绘制…")
```
- `tk.StringVar()` — tkinter 的**字符串变量**
- 绑定到 Label 后，修改 `StringVar` 的值会自动更新 Label 的文字
- `value="等待绘制…"` — 初始默认文字

```python
        ttk.Label(
            main,
            textvariable=self.result_var,
            font=("Microsoft YaHei", 16, "bold"),
            foreground="#1976D2"
        ).pack(pady=5)
```
- `textvariable=self.result_var` — **双向绑定**：`self.result_var` 变了，Label 自动更新
- `foreground="#1976D2"` — 蓝色文字（Material Design Blue 700）

---

#### 概率条

```python
        ttk.Label(
            main, text="各类别概率：", font=("Microsoft YaHei", 10, "bold")
        ).pack(anchor="w")
```
- `anchor="w"` — 靠左对齐（w = west = 西 = 左）

```python
        self.prob_frame = ttk.Frame(main)
        self.prob_frame.pack(fill="x", pady=5)
```
- `fill="x"` — 水平方向填满

```python
        self.bars = {}       # digit -> Progressbar
        self.pct_labels = {} # digit -> Label (百分比文字)
```
- 两个字典，用于存放 10 个进度条和 10 个百分比标签的引用
- 键是 0-9 的数字

```python
        for digit in range(10):
```
- 循环创建 10 行概率条（0 到 9）

```python
            row = ttk.Frame(self.prob_frame)
            row.pack(fill="x", pady=1)
```
- 每行是一个水平框架

```python
            ttk.Label(row, text=f"  {digit}  ", width=5,
                      font=("Consolas", 9)).pack(side="left")
```
- 数字标签：`"  0  "`, `"  1  "`, ..., `"  9  "`
- 使用等宽字体 `Consolas` 保证对齐

```python
            bar = ttk.Progressbar(row, length=220, mode="determinate", maximum=100)
            bar.pack(side="left", padx=3)
            self.bars[digit] = bar
```
- `ttk.Progressbar(...)` — **进度条控件**
- `length=220` — 条长 220 像素
- `mode="determinate"` — 确定模式（有具体值），另一种是 `"indeterminate"`（不确定模式，来回滚动）
- `maximum=100` — 最大值 100（对应百分比）
- 存入 `self.bars` 字典

```python
            pct = ttk.Label(row, text="0.0%", width=7,
                           font=("Consolas", 8))
            pct.pack(side="left")
            self.pct_labels[digit] = pct
```
- 百分比文字（如 `"95.3%"`），初始显示 `"0.0%"`
- 存入 `self.pct_labels` 字典

---

#### 状态栏

```python
        status_text = "模型已加载 ✓" if self.model_loaded else "模型未加载 ✗"
```
- Python **三元表达式**（条件表达式）：`A if 条件 else B`

```python
        self.status_var = tk.StringVar(value=status_text)
        ttk.Label(
            main,
            textvariable=self.status_var,
            font=("Microsoft YaHei", 8),
            foreground="gray"
        ).pack(pady=(10, 0))
```
- 底部状态栏，灰色小字
- 同样使用 `StringVar` 实现动态更新

---

### 鼠标绘图方法

#### `_on_mouse_down()` — 鼠标按下

```python
    def _on_mouse_down(self, event):
        """鼠标按下 —— 开始绘制。"""
```
- `event` — tkinter 自动传入的 Event 对象，包含 `event.x` 和 `event.y`（鼠标坐标）

```python
        self._last_pos = (event.x, event.y)
```
- 记录当前鼠标位置为"上一个位置"
- 存储为 `(x, y)` 元组

```python
        # 清除提示文字
        self.canvas.delete("hint")
```
- `.delete("hint")` — 删除所有带 `tags="hint"` 标签的元素
- 即删除"在这里写数字"的水印文字
- 只删除一次（之后 `tags="hint"` 的元素不存在了，调用也没事）

---

#### `_on_mouse_move()` — 鼠标拖动

```python
    def _on_mouse_move(self, event):
        """鼠标拖动 —— 持续绘制。"""
```

```python
        if self._last_pos is None:
            return
```
- 防御性检查：如果没有记录上次位置（比如鼠标是从画布外拖进来的），直接返回不画

```python
        x1, y1 = self._last_pos
        x2, y2 = event.x, event.y
```
- **元组解包**：取出上一个位置和当前位置的坐标

```python
        r = self.BRUSH_RADIUS
```
- 笔刷半径 = 8

---

##### 在 tkinter 画布上绘制（视觉展示）

```python
        self.canvas.create_oval(
            x2 - r, y2 - r, x2 + r, y2 + r,
            fill="black", outline="black", tags="drawing"
        )
```
- `.create_oval(x1, y1, x2, y2, ...)` — 画一个椭圆形
- 给定外接矩形的左上角和右下角坐标
- `(x2-r, y2-r)` 到 `(x2+r, y2+r)` — 以鼠标位置为中心的圆，半径 r
- `fill="black"` — 填充黑色
- `outline="black"` — 边框黑色
- `tags="drawing"` — 打标签，方便后续用 `canvas.delete("drawing")` 一次性清除所有笔画

```python
        self.canvas.create_line(
            x1, y1, x2, y2,
            width=self.BRUSH_RADIUS * 2,
            fill="black", capstyle="round", tags="drawing"
        )
```
- `.create_line(x1, y1, x2, y2, ...)` — 画一条线
- `width=self.BRUSH_RADIUS * 2` — 线宽 = 16（= 笔刷直径）
- `capstyle="round"` — 线端点样式为圆形（默认是方形，圆形更好看）
- `tags="drawing"` — 同样打标签
- **为什么既画圆又画线**: 鼠标移动速度快时，两个采样点之间距离大，只画圆会有空隙，画线填充这些空隙

---

##### 在 PIL 图像上绘制（数据捕获）

```python
        self.draw.ellipse(
            [x2 - r, y2 - r, x2 + r, y2 + r],
            fill="black"
        )
```
- `ImageDraw.ellipse(bbox, fill)` — 在 PIL 图像上画椭圆
- `bbox` 是 `[x1, y1, x2, y2]` 格式的边界框列表
- **注意**：PIL 的椭圆接受列表，tkinter 的椭圆接受四个独立参数——这是 API 差异

```python
        self.draw.line(
            [x1, y1, x2, y2],
            fill="black", width=self.BRUSH_RADIUS * 2
        )
```
- `ImageDraw.line(xy, fill, width)` — 在 PIL 图像上画线
- `xy` 是坐标列表 `[x1, y1, x2, y2]`

```python
        self._last_pos = (x2, y2)
```
- 更新"上一个位置"为当前位置，供下次调用时连线

---

#### `_on_mouse_up()` — 鼠标松开

```python
    def _on_mouse_up(self, event):
        """鼠标松开 —— 停止绘制。"""
        self._last_pos = None
```
- 把 `_last_pos` 重置为 `None`
- 下次按时开始新的笔画（不会从上次松开的位置连线）

---

### 功能方法

#### `clear()` — 清空画布

```python
    def clear(self):
        """清空画布。"""
```

```python
        self.canvas.delete("drawing")
```
- 删除所有标签为 `"drawing"` 的元素（所有笔画）

```python
        self._init_image()
```
- 重新创建白色 PIL 图像（相当于"换一张新纸"）

```python
        self.result_var.set("等待绘制…")
```
- `StringVar.set(值)` — 更新 StringVar 的值
- 因为 Label 绑定到了这个 StringVar，文字会自动更新

```python
        for digit in range(10):
            self.bars[digit]["value"] = 0
            self.pct_labels[digit].config(text="0.0%")
```
- 把所有概率条归零
- `Progressbar["value"]` — 设置进度条的当前值
- `Label.config(text=...)` — 修改 Label 的文字

```python
        # 重置预览图
        self.preview_img = ImageTk.PhotoImage(
            Image.new("RGB", (140, 140), "gray")
        )
        self.preview_label.config(image=self.preview_img)
```
- 把预览图重置为灰色占位图

```python
        # 重新显示提示文字
        self.canvas.create_text(
            self.CANVAS_SIZE // 2, self.CANVAS_SIZE // 2,
            text="在这里写数字", fill="lightgray",
            font=("Microsoft YaHei", 16), tags="hint"
        )
```
- 重新画上"在这里写数字"的水印

---

#### `predict()` — 识别

```python
    def predict(self):
        """对当前画布内容进行识别。"""
```

```python
        if not self.model_loaded:
            self.result_var.set("错误：模型未加载")
            return
```
- 模型没加载成功时，不执行识别

```python
        # 粗略检查是否为空画布
        extrema = self.image.getextrema()
```
- `Image.getextrema()` — 返回图片的像素值范围
- 对 RGB 图像返回：`((R_min, R_max), (G_min, G_max), (B_min, B_max))`
- 纯白图片：`((255, 255), (255, 255), (255, 255))`
- 有黑色笔画：`((0, 255), (0, 255), (0, 255))`

```python
        if all(ch[0] == 255 for ch in extrema):
```
- `ch[0]` — 每个通道的**最小值**
- 如果三个通道的最小值都是 255 → 所有像素都是纯白 → 没有笔画
- **曾经有个 bug**：用的是 `ch[1]`（最大值），因为总有白色背景，最大值永远是 255，所有画了画也会被误判为空

```python
            self.result_var.set("请先在画布上写一个数字！")
            return
```

---

##### 图片预处理

```python
        # 缩放至模型输入尺寸（28×28）
        img_resized = self.image.resize(
            (self.MODEL_INPUT_SIZE, self.MODEL_INPUT_SIZE),
            Image.LANCZOS
        )
```
- `.resize(尺寸, 重采样方法)` — 缩放图片
- `(28, 28)` — 目标尺寸
- `Image.LANCZOS` — 高质量重采样算法
  - LANCZOS 比 NEAREST（最近邻）和 BILINEAR（双线性）质量更高
  - 适合缩小图片，保留细节

```python
        # 颜色反转：训练数据是白字黑底，画布是黑字白底，需要反转
        img_resized = ImageOps.invert(img_resized)
```
- `ImageOps.invert(image)` — **颜色反转**
- 白色 (255,255,255) → 黑色 (0,0,0)
- 黑色 (0,0,0) → 白色 (255,255,255)
- **这是项目中最关键的预处理步骤！**
- 原因：训练数据是白字黑底，手写板是先黑字白底，不反转的话模型看到的是"反色"的图，完全认不出

```python
        # 更新预览图（28×28 放大到 140×140，NEAREST 保持像素可见）
        preview = img_resized.resize((140, 140), Image.NEAREST)
```
- 把反转后的 28×28 图放大到 140×140 用于预览
- `Image.NEAREST` — 最近邻插值，不模糊，让 28×28 的每个像素都清晰可见
- **为什么用 NEAREST 而不是 LANCZOS**: 我们想看到"模型实际看到的像素"，而不是一个平滑模糊的版本

```python
        self.preview_img = ImageTk.PhotoImage(preview)
        self.preview_label.config(image=self.preview_img)
```
- 更新预览图

---

##### 模型推理

```python
        # 转为张量（与训练时格式一致）
        transform = transforms.ToTensor()
        img_tensor = transform(img_resized)
```
- `ToTensor()` — PIL Image → Tensor
- 形状：`(28, 28, 3)` → `(3, 28, 28)`
- 值域：[0, 255] → [0.0, 1.0]

```python
        img_tensor = img_tensor.view(
            1, 3, self.MODEL_INPUT_SIZE, self.MODEL_INPUT_SIZE
        )
```
- 添加 batch 维度：`(3, 28, 28)` → `(1, 3, 28, 28)`

```python
        img_tensor = img_tensor.to(self.predictor.device)
```
- 移到模型所在的设备

```python
        # 前向推理
        with torch.no_grad():
```
- 禁用梯度计算（推理时不需要）

```python
            output = self.predictor.model(img_tensor)
```
- 调用模型前向传播
- `output` — `(1, 10)` 的 logits

```python
            probs = torch.softmax(output, dim=1).cpu().numpy()[0]
```
- `softmax` → `.cpu()` → `.numpy()` → `[0]` 去掉 batch 维
- `probs` — 10 个概率值的 numpy 数组，如 `array([0.01, 0.02, ..., 0.85, ...])`

```python
            pred_label = int(np.argmax(probs))
```
- `np.argmax(array)` — 找最大值的索引
- `int(...)` — 把 numpy 整数转成 Python 整数

```python
            confidence = probs[pred_label]
```
- 取预测类别的概率（置信度）

---

##### 更新 UI

```python
        # 更新界面
        self.result_var.set(
            f"预测结果：{pred_label}   置信度：{confidence:.1%}"
        )
```
- `{pred_label}` — 预测的数字
- `{confidence:.1%}` — 百分比格式，`.1` 保留 1 位小数，`%` 自动×100 加百分号
- 例如：`"预测结果：3   置信度：85.3%"`

```python
        for digit in range(10):
            self.bars[digit]["value"] = float(probs[digit] * 100)
            self.pct_labels[digit].config(text=f"{probs[digit]:.1%}")
```
- 更新 10 个概率条和百分比文字
- `probs[digit] * 100` — 概率值从 [0,1] 映射到 [0,100]
- `:.1%` — 同样保留 1 位小数的百分比

---

### `run()` — 启动应用

```python
    def run(self):
        """启动 tkinter 主循环。"""
        self.window.mainloop()
```
- `.mainloop()` — tkinter 的**事件循环**
- 进入后程序持续运行，等待用户操作（鼠标点击、按键等），直到窗口关闭
- 这行代码是**阻塞**的：窗口关闭前，`run()` 不会返回

---

### `__main__` 入口

```python
if __name__ == "__main__":
    app = HandwritingBoard()
    app.run()
```
- 创建手写板实例 → 启动

---

## 完整数据流

```
鼠标在 280×280 白色画布上画黑线
    │
    ▼  _on_mouse_move
同时更新两个画布:
  - tkinter Canvas    (视觉展示, 给人看)
  - PIL Image         (数据缓冲, 给模型)
    │
    ▼  点击"识别"按钮 → predict()
    │
280×280 PIL Image (黑字白底)
    │
    ├─ resize(28×28, LANCZOS)     缩放
    ├─ ImageOps.invert()          颜色反转 → 白字黑底
    ├─ 放大到 140×140 (NEAREST)   预览显示
    │
    ├─ transforms.ToTensor()      PIL → Tensor (3,28,28)
    ├─ .view(1,3,28,28)           加 batch 维
    ├─ .to(device)                移到 GPU/CPU
    │
    ├─ model(img)                 前向推理 → (1,10) logits
    ├─ softmax(dim=1)             转概率
    ├─ argmax                     找最大值索引
    │
    └─ 更新 UI:
       - 结果文字  → "预测结果：3   置信度：85.3%"
       - 概率条    → 各数字的 Progressbar
       - 百分比    → 各数字的百分比标签
```

---

## 关键技术点

| 要点 | 说明 |
|---|---|
| **双重画布** | tkinter Canvas 管显示（给人看），PIL Image 管数据（给模型），两者同步绘制 |
| **笔触算法** | 椭圆+连线，即使鼠标快速移动也不会断线 |
| **颜色反转** | `ImageOps.invert()` 是最关键的预处理，不反转模型完全不准 |
| **StringVar 绑定** | tkinter 的变量绑定机制，修改变量自动更新 UI |
| **PhotoImage 引用保持** | 必须保存在 `self.xxx` 中，否则被垃圾回收导致图片消失 |
| **event.x / event.y** | tkinter 事件对象自动提供鼠标在控件内的坐标 |
| **tags 机制** | 用标签分组管理画布元素，方便批量删除 |
| **模型只加载一次** | `Pred()` 在初始化时创建，之后的 `predict()` 直接复用 |
| **空画布检测** | 用 `getextrema()` 检查是否所有像素都是白色 |
| **os.chdir** | 确保相对路径正确，模型能从 `checkpoints/` 加载 |
