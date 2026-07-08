# `mnist_infer.py` 逐行笔记

> 文件路径: `classification/zyf_mnist/mnist_infer.py` | 行数: 55

---

## 文件作用概述

这个文件定义了**推理（Inference）类 `Pred`**——加载训练好的模型，对单张手写数字图片进行预测并输出结果。如果说 `train.py` 是"培养学生"，`CNN.py` 是"学生的大脑结构"，那么这个文件就是"让学生去参加考试"。

---

## 引入的库

### `import torch`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch |
| **这里用到** | `torch.load()` 加载模型、`torch.softmax()` 转概率、`torch.argmax()` 取最大值索引、`torch.device()` 设备管理 |
| **不需要** | `torch.nn`，因为模型已经包含在加载的文件中了 |

### `import torch.nn as nn`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch |
| **这里用到** | 其实代码中没有显式使用 `nn`，但 PyTorch 在加载模型时如果模型中用到了 `nn` 模块的东西，需要 `nn` 已经导入。保险起见保留。 |

### `from torchvision import transforms`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch torchvision |
| **这里用到** | `transforms.ToTensor()` — PIL Image → PyTorch Tensor |
| **作用** | 对输入图片做和训练时完全相同的预处理 |

### `from PIL import Image`

| 项目 | 说明 |
|---|---|
| **来源** | Pillow |
| **这里用到** | `Image.open()` 打开图片文件、`.convert('RGB')` 转 3 通道 |

### `import os`

| 项目 | 说明 |
|---|---|
| **来源** | Python 标准库 |
| **这里用到** | 代码中其实没有直接使用 `os`，但导入是冗余的（无害但多余的 import） |

### `import json`

| 项目 | 说明 |
|---|---|
| **来源** | Python 标准库 |
| **这里用到** | 同样没有在代码中使用，可能是当初计划用来读取配置文件的，属于冗余导入 |

---

## 类详解

### `Pred` — 预测器类

**作用**: 封装模型加载和单张图片预测的完整流程。

**为什么封装成类**: 模型只需要加载一次（`__init__` 中），然后可以反复调用 `predict()` 预测多张图片，避免每次预测都重新加载模型（耗时的磁盘 I/O）。

---

#### `__init__(self)` — 初始化

**作用**: 加载训练好的模型到内存中，设定设备（GPU/CPU）。

**加载的模型**: `checkpoints/best_model.pth` — 训练过程中验证准确率最高的模型。

---

#### `predict(self, img_path)` — 预测

**作用**: 对一张图片进行手写数字识别。

**参数**: `img_path` (str) — 图片文件的路径。

**返回值**: `pred` (int) — 预测的数字（0-9）。

**预处理流程**: `打开文件 → 转RGB → ToTensor → 加batch维度 → 送入GPU → 模型前向`

---

## 逐行代码解释

### 文件头 + 导入

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2022/4/26 下午8:20
# @Author  : zhangyunfei
# @File    : mnist_infer.py
# @Software: PyCharm
```
> 详见 [`__init__.md`](__init__.md)。

```python
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import json
```

---

### 文档注释

```python
'''
    手写数字预测+特征提取
'''
```
- 多行字符串作为模块文档注释
- "特征提取"暗示作者最初可能计划从中间层提取特征向量（但当前代码没有实现）

---

### `Pred` 类

```python
# 预测类
class Pred:
```
- 注意：`Pred` 没有继承任何类（不继承 `nn.Module`），它只是模型的使用者/包装器，不是模型本身

---

#### `Pred.__init__()`

```python
    def __init__(self):
```

```python
        self.labels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
```
- 类别标签列表
- 这里直接用 `list(range(10))` 会更简洁，但显式写出来对新手更友好

```python
        model_path = 'checkpoints/best_model.pth'
```
- 模型文件路径（相对路径）
- 要求运行时的工作目录是 `zyf_mnist/`
- `best_model.pth` — 训练时验证准确率最高的检查点

```python
        # 加载模型
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```
- 创建设备对象
- `torch.cuda.is_available()` — 检测是否有 NVIDIA GPU
- 有 GPU → `cuda`；无 → `cpu`

```python
        self.model = torch.load(
            model_path,
            weights_only=False,
            map_location=self.device
        )
```
- `torch.load(路径, ...)` — 从磁盘加载序列化对象
- `weights_only=False` — 允许加载完整模型对象（不只是权重）
  - **Python 3.12+ / PyTorch 2.6+**：默认 `weights_only=True`（安全限制），加载完整模型对象必须显式写 `weights_only=False`
  - 这是为了防止恶意 pickle 文件执行任意代码
- `map_location=self.device` — 指定模型加载到哪个设备
  - 如果模型是在 GPU 上训练保存的，现在要在 CPU 上加载，用 `map_location='cpu'`
  - 同时完成了模型的设备迁移，不需要再 `.to(device)`

```python
        # 不需要再 .to(self.device) 因为 map_location 已经指定
```
- 注释说明：`map_location` 已经处理好了设备问题

---

#### `Pred.predict()`

```python
    # 预测
    def predict(self, img_path):
```
- `img_path` — 待预测图片的路径，如 `'mnist/test/1/31.jpg'`

```python
        transform = transforms.Compose([
            transforms.ToTensor()
        ])
```
- 定义图片预处理：PIL Image → PyTorch Tensor
- `Compose` 包裹单个 transform，方便以后添加更多步骤

```python
        img = Image.open(img_path)
```
- `Image.open(路径)` — 用 Pillow 打开图片文件
- 返回一个 `PIL.Image.Image` 对象
- 图片是灰度 JPEG（1 通道），尺寸 28×28

```python
        img = img.convert('RGB')
```
- 灰度（1通道）→ RGB（3通道）
- 这是必须的，因为模型第一层 `Conv2d(in_channels=3)` 期望 3 通道输入
- 转换方法：灰度值 x → RGB 三个通道都设为 x

```python
        img = transform(img)
```
- 应用 ToTensor 变换
- PIL Image (0-255, H×W×C) → PyTorch Tensor (0.0-1.0, C×H×W)
- 形状：`(3, 28, 28)`，值域 [0.0, 1.0]

```python
        img = img.view(1, 3, 28, 28).to(self.device)
```
- `.view(1, 3, 28, 28)` — 添加 batch 维度：`(3, 28, 28)` → `(1, 3, 28, 28)`
- 模型期望输入是 4 维：(batch_size, channels, height, width)
- 单张图推理时 batch_size=1
- `.to(self.device)` — 把张量移到 GPU/CPU，与模型在同一个设备

```python
        output = self.model(img)
```
- `self.model(img)` — 前向传播，调用模型的 `forward(x)`
- `output` — 形状 `(1, 10)`，10 个 logits（原始分数）
- 例如：`tensor([[ 2.3, -1.5, 0.8, 4.2, -0.3, 0.1, -2.1, 1.2, 0.5, -0.8]])`

```python
        output = torch.softmax(output, dim=1)
```
- `torch.softmax(tensor, dim=1)` — 把 logits 转为概率分布
- `dim=1` — 在类别维度（第 1 维）上做 softmax
- softmax 公式：`p_i = exp(logit_i) / Σ exp(logit_j)`
- 转换后：所有概率 ≥ 0，且加起来 = 1.0
- 例如：`tensor([[0.12, 0.01, 0.03, 0.75, 0.01, 0.02, 0.01, 0.03, 0.01, 0.01]])`

**为什么 softmax**：
- Logits 可能是负数，不能直接解释为"概率"
- Softmax 把 logits 映射到 [0,1] 区间，总和 = 1，可以读出"模型有多确定"

```python
        # 每个预测值的概率
        probability = output.cpu().detach().numpy()[0]
```
- 分步解析：
  1. `.cpu()` — 把张量从 GPU 移到 CPU（numpy 只能处理 CPU 数据）
  2. `.detach()` — 从计算图中分离（告诉 PyTorch"我不需要梯度"）
  3. `.numpy()` — PyTorch 张量 → NumPy 数组
  4. `[0]` — 去掉 batch 维度：`(1, 10)` → `(10,)`，变成 10 个概率值
- 结果：`probability = array([0.12, 0.01, 0.03, 0.75, 0.01, 0.02, 0.01, 0.03, 0.01, 0.01])`

```python
        # 找出最大概率值的索引
        output = torch.argmax(output, dim=1)
```
- `torch.argmax(tensor, dim=1)` — 在类别维度上找最大值的**索引**
- `dim=1` — 每一行（每张图）找一个最大值
- 形状：`(1, 10)` → `(1,)`
- 例如概率最高的是索引 3 → `tensor([3])`

```python
        index = output.cpu().numpy()[0]
```
- `.cpu().numpy()` — 张量转 numpy
- `[0]` — 去掉 batch 维度，`tensor([3])` → `3`
- `index = 3`

```python
        # 预测结果
        pred = self.labels[index]
```
- `self.labels[3]` → `3`
- 用索引从标签列表取值
- 看似多余（因为标签 = 索引），但设计上更灵活（如果标签不是 0-9 的连续数字，这个设计就有用了）

```python
        print(pred, probability[index])
```
- 打印预测结果和置信度
- 例如：`3 0.751`
- 意思是"预测为 3，置信度 75.1%"

```python
        return pred
```
- 返回预测的数字（int）

---

### `__main__` 测试块

```python
if __name__ == '__main__':
```

```python
    img_path = 'mnist/test/1/31.jpg'
```
- 硬编码的测试图片路径
- `mnist/test/1/31.jpg` — 测试集中数字 1 的第 31 张图

```python
    pred = Pred()
```
- 创建预测器实例
- 会自动加载模型（`__init__` 中执行）

```python
    res = pred.predict(img_path)
```
- 预测这张图片
- `res` — 预测结果（整数 0-9）

```python
    print(res)
```
- 打印结果，如 `1`

---

## 数据流总结

```
磁盘图片 (28×28 灰度 JPEG, 白字黑底)
    │
    ▼  Image.open()
PIL Image (灰度, 28×28, 1通道)
    │
    ▼  .convert('RGB')
PIL Image (RGB, 28×28, 3通道)
    │
    ▼  transforms.ToTensor()
PyTorch Tensor (3, 28, 28), 值域 [0.0, 1.0]
    │
    ▼  .view(1, 3, 28, 28) + .to(device)
Tensor on GPU/CPU (1, 3, 28, 28)
    │
    ▼  model(img)
Logits (1, 10)
    │
    ▼  softmax(dim=1)
概率分布 (1, 10)
    │
    ├─ .cpu().detach().numpy()[0] → 10 个概率值 (numpy array)
    └─ argmax(dim=1) → 预测索引 → self.labels[index] → 预测数字
```

---

## 关键技术点

| 要点 | 说明 |
|---|---|
| **设备管理** | `map_location` 一次搞定设备迁移，不需额外 `.to(device)` |
| **weights_only=False** | PyTorch 新版本的安全限制，加载完整模型时必须显式声明 |
| **detach() 的作用** | 切断梯度链，告诉 PyTorch "这个张量不需要反向传播"，省内存 |
| **.cpu() 在 .numpy() 之前** | numpy 只能处理 CPU 张量，GPU 张量转换前必须先 `.cpu()` |
| **softmax + argmax** | 标准分类推理流程：logits → 概率 → 取最大概率的索引 |
| **模型只加载一次** | 封装在 `__init__` 中，多次调用 `predict()` 不会重复加载 |
| **冗余导入** | `os` 和 `json` 在代码中没有使用，可以删除但不影响功能 |
