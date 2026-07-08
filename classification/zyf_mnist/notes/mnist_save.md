# `mnist_save.py` 逐行笔记

> 文件路径: `classification/zyf_mnist/mnist_save.py` | 行数: 79

---

## 文件作用概述

这个脚本做一件事：**把 torchvision 提供的 MNIST 原始数据（二进制 IDX 格式）下载下来，转换成我们能看得见的 JPEG 图片文件**。

这是整个项目的**第一步**——没有这些 JPEG 图片，后续的训练脚本 `train.py` 就没数据可用。

---

## 引入的库

### `import torch`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch |
| **是什么** | PyTorch 的**主模块**，包含张量（Tensor）操作等核心功能 |
| **这里用到** | 没有直接使用，但 `torchvision` 依赖它。导入它是一种习惯 |

### `import torchvision`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch 生态 |
| **是什么** | PyTorch 的**计算机视觉工具包**，包含常用数据集（MNIST, CIFAR10, ImageNet 等）、预训练模型、图像变换 |
| **这里用到** | 实际代码中没直接调用，但 `torchvision.datasets` 需要它 |

### `import os`

| 项目 | 说明 |
|---|---|
| **来源** | Python 标准库 |
| **是什么** | 操作系统接口模块 |
| **这里用到** | `os.makedirs()` 创建文件夹，`os.listdir()` 读取目录 |

### `from torchvision import transforms`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch torchvision |
| **是什么** | `transforms` 模块提供图像预处理的"流水线"工具 |
| **这里用到** | `transforms.ToTensor()` — 把 PIL Image 转为 PyTorch 张量（值域自动归一化到 [0,1]） |

### `from torchvision.datasets import mnist`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch torchvision |
| **是什么** | `mnist` 是 MNIST 数据集的封装类 |
| **这里用到** | `mnist.MNIST(...)` 下载并加载 MNIST 数据集 |

### `import torch.utils.data as data`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch |
| **是什么** | `torch.utils.data` 是数据加载工具包 |
| **这里用到** | `data.DataLoader(...)` 创建数据加载器，batch_size=1 逐张读取 |

### `import numpy as np`

| 项目 | 说明 |
|---|---|
| **来源** | NumPy（`pip install numpy`） |
| **是什么** | Python 科学计算的基础库，提供高效的多维数组操作 |
| **这里用到** | `.numpy()` 把 PyTorch 张量转成 numpy 数组；`.reshape()` 变形；`.astype()` 类型转换 |

### `from PIL import Image`

| 项目 | 说明 |
|---|---|
| **来源** | Pillow |
| **是什么** | Python 图像处理库 |
| **这里用到** | `Image.fromarray()` — 把 numpy 数组转换为 PIL Image；`.save()` — 保存为 JPEG 文件 |

### `import matplotlib.pyplot as plt`

| 项目 | 说明 |
|---|---|
| **来源** | Matplotlib（`pip install matplotlib`） |
| **是什么** | Python 最常用的**数据可视化库**，用于画图表、显示图片 |
| **这里用到** | `show()` 函数中用它预览 MNIST 图片 |

### `import itertools`

| 项目 | 说明 |
|---|---|
| **来源** | Python 标准库 |
| **是什么** | 提供高效的**迭代器工具** |
| **这里用到** | `itertools.islice()` — 对迭代器做"切片"，取某一段数据（如取第 2 到第 12 张图用来展示） |

---

## 函数详解

### `save()` — 保存数据

**作用**: 遍历训练集和测试集的每一张图，保存为 JPEG 文件。

**参数**: 无（使用全局变量 `train_loader` 和 `test_loader`）。

**输出**: 在 `mnist/train/{label}/` 和 `mnist/test/{label}/` 下生成 70,000 张 JPEG 文件。

---

### `show()` — 预览数据

**作用**: 用 Matplotlib 显示 10 张训练图片，方便肉眼检查数据是否正确。

**参数**: 无。

**输出**: 弹出一个 Matplotlib 窗口，显示 10 张手写数字图片。

---

## 逐行代码解释

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2022/4/26 下午7:51
# @Author  : zhangyunfei
# @File    : mnist_save.py
# @Software: PyCharm
```
> 文件头注释，详见 [`__init__.md`](__init__.md)。

---

```python
import torch
```
- PyTorch 主库。本项目后续大量使用 Tensor 和 nn 模块
- 这里虽然没有显式调用 `torch.xxx`，但它是 torchvision 的底层依赖

```python
import torchvision
```
- PyTorch 的计算机视觉扩展包
- 虽然代码中没有直接 `torchvision.xxx`，但引入了它的子模块

```python
import os
```
- Python 标准库的**文件系统操作**模块
- 提供了创建目录、列文件、路径拼接等函数
- 这里用于创建 `mnist/train/0/` 等目录结构

```python
from torchvision import transforms
```
- `transforms` 是图像预处理工具集合
- `transforms.ToTensor()` 是最基础也最常用的变换：PIL Image (0-255) → Tensor (0.0-1.0)
- 也可以用它做随机裁剪、翻转、颜色抖动等数据增强

```python
from torchvision.datasets import mnist
```
- `torchvision.datasets` 包含几十个经典数据集的下载器
- `mnist` 是其中之一，封装了 MNIST 的下载和解析逻辑
- 第一次用会自动从 `http://yann.lecun.com/exdb/mnist/` 下载 4 个 `.gz` 压缩文件

```python
import torch.utils.data as data
```
- `import ... as data` — 给模块起别名，后面用 `data.DataLoader` 代替 `torch.utils.data.DataLoader`
- `DataLoader` 是 PyTorch 的数据加载器，负责：
  - 批量读取（batch）
  - 随机打乱（shuffle）
  - 多进程并行加载（num_workers）

```python
import numpy as np
```
- NumPy 是科学计算的基础库
- PyTorch 张量和 NumPy 数组可以互相转换（`.numpy()` 和 `.from_numpy()`）
- 这里需要 `numpy` 来做数组变形（`.reshape()`）和类型转换（`.astype()`）

```python
from PIL import Image
```
- Pillow 的图像模块
- `Image.fromarray()` — 把 numpy 数组变成 PIL Image 对象
- `.save()` — 把 Image 保存为文件

```python
import matplotlib.pyplot as plt
```
- Matplotlib 的**绘图接口**，模仿了 MATLAB 的绘图风格
- `plt.figure()` — 创建画布
- `plt.subplot()` — 创建子图
- `plt.imshow()` — 显示图片
- `plt.show()` — 弹出窗口

```python
import itertools
```
- Python 标准库的迭代器工具箱
- `itertools.islice(iterable, start, stop)` — 像列表切片 `[start:stop]` 一样截取迭代器的一段
- **为什么用 islice 而不是 `[:10]`**: DataLoader 是迭代器（Iterator），不支持下标索引，只能用 `islice`

---

### `save()` 函数

```python
def save():
```
- 定义保存函数，无参数

```python
    os.makedirs('mnist/train', exist_ok=True)
    os.makedirs('mnist/test', exist_ok=True)
```
- `os.makedirs(路径, exist_ok=True)` — 递归创建目录
- `exist_ok=True` 是指"如果目录已存在也不要报错"
- 不加 `exist_ok=True` 的话，目录已存在会抛出 `FileExistsError` 异常

```python
    for i in range(10):
        os.makedirs('mnist/train/' + str(i), exist_ok=True)
        os.makedirs('mnist/test/' + str(i), exist_ok=True)
```
- 循环 `i = 0, 1, 2, ..., 9`
- 为每个数字创建单独的文件夹：`mnist/train/0/`, `mnist/train/1/`, ..., `mnist/train/9/`
- 测试集同理：`mnist/test/0/` 到 `mnist/test/9/`
- 按标签分子目录方便后续 `train.py` 读取时知道每张图的标签

```python
    # 保存训练集
    for i, item in enumerate(train_loader):
```
- `enumerate()` — 同时获取**索引** `i` 和**数据** `item`
- `train_loader` — 在文件底部定义的全局变量，batch_size=1 的 DataLoader
- 每次循环取一张图：`item` 是一个 batch（因为 batch_size=1，所以只有一张图）

```python
        img, label = item
```
- 解包 DataLoader 返回的 `(images, labels)` 元组
- `img` — 形状为 `(1, 1, 28, 28)` 的张量（batch_size=1, 通道=1, 高=28, 宽=28）
- `label` — 形状为 `(1,)` 的张量，值为 0-9

```python
        img = img[0].cpu().numpy()
```
- 这是一行关键代码，分三步：
  1. `img[0]` — 去掉 batch 维度：`(1, 1, 28, 28)` → `(1, 28, 28)`
  2. `.cpu()` — 把张量从 GPU 移到 CPU（如果本来就在 CPU 上，这步什么都不做）
  3. `.numpy()` — PyTorch 张量 → NumPy 数组
- 结果：形状 `(1, 28, 28)` 的 numpy 数组，值域 [0.0, 1.0]

```python
        array = (img.reshape((28, 28)) * 255).astype(np.uint8)
```
- 这也是一行关键代码，分四步：
  1. `.reshape((28, 28))` — 去掉通道维度：`(1, 28, 28)` → `(28, 28)`
  2. `* 255` — 值域从 [0.0, 1.0] 扩大到 [0.0, 255.0]
  3. `.astype(np.uint8)` — 数据类型从 float32 转为 uint8（无符号 8 位整数，值域 0-255）
  4. 赋值给 `array`
- **为什么 ×255 再转 uint8**: PIL 的 `Image.fromarray` 在处理 mode='L'（灰度）时，期望 uint8 类型的数组，0=黑色，255=白色

```python
        img = Image.fromarray(array, 'L')
```
- `Image.fromarray(数组, 模式)` — 把 numpy 数组转成 PIL Image
- `'L'` — 灰度模式（Luminance），每个像素一个值，0=黑，255=白
- 此时的 `img` 是一个 28×28 的 PIL 灰度图

```python
        label = label.cpu().numpy()[0]
```
- `.cpu().numpy()` — 同上，张量转 numpy
- `[0]` — 取第一个（也是唯一一个）元素
- 结果：`label` = 整数 0-9（numpy 类型，如 `np.int64(3)`）

```python
        img_path = 'mnist/train/' + str(label) + '/' + str(i) + '.jpg'
```
- 拼接文件路径，例如：`'mnist/train/3/0.jpg'`
- `str(label)` — 数字标签转字符串（如 `3` → `'3'`），用作子目录名
- `str(i)` — 索引转字符串，用作文件名
- `.jpg` — JPEG 格式的扩展名

```python
        print(img_path)
```
- 打印当前正在保存的图片路径，方便观测进度

```python
        img.save(img_path)
```
- `PIL.Image.save(路径)` — 把图片保存为 JPEG 文件
- Pillow 根据扩展名自动选择格式（`.jpg` → JPEG 压缩）

```python
    # 保存测试集
    for i, item in enumerate(test_loader):
        img, label = item
        img = img[0].cpu().numpy()
        array = (img.reshape((28, 28)) * 255).astype(np.uint8)
        img = Image.fromarray(array, 'L')
        label = label.cpu().numpy()[0]
        img_path = 'mnist/test/' + str(label) + '/' + str(i) + '.jpg'
        print(img_path)
        img.save(img_path)
```
- 与训练集保存逻辑**完全一致**，只是路径从 `mnist/train/` 换成 `mnist/test/`
- 遍历 `test_loader`，保存 10,000 张测试集图片

---

### `show()` 函数

```python
def show():
```
- 定义预览函数

```python
    plt.figure(figsize=(16, 9))
```
- `plt.figure()` — 创建一个 Matplotlib 画布（Figure）
- `figsize=(16, 9)` — 画布宽 16 英寸、高 9 英寸（16:9 宽屏比例）

```python
    for i, item in enumerate(itertools.islice(train_loader, 2, 12)):
```
- `itertools.islice(train_loader, 2, 12)` — 从 train_loader 的第 2 个元素开始，取到第 12 个（不含），共 10 张图
- `enumerate(...)` — 给每张图标序号 `i = 0, 1, ..., 9`
- **为什么从 2 开始**: 跳过前两张，没有特别原因，只是随机选一批

```python
        plt.subplot(2, 5, i+1)
```
- `plt.subplot(行数, 列数, 序号)` — 创建子图
- `(2, 5, i+1)` — 2 行 5 列的网格，放在第 `i+1` 个位置
- 10 张图片排成 2 行 5 列

```python
        img, label = item
```
- 解包图片和标签，同上

```python
        img = img[0].cpu().numpy()
        array = (img.reshape((28, 28)) * 255).astype(np.uint8)
        img = Image.fromarray(array, 'L')
        label = label.cpu().numpy()[0]
```
- 与 `save()` 中完全相同的转换流程：张量 → numpy → 变形 → PIL Image

```python
        plt.imshow(img, cmap=plt.get_cmap('gray'))
```
- `plt.imshow()` — 在当前子图上显示图片
- `cmap=plt.get_cmap('gray')` — 使用**灰度色彩映射**，确保灰白显示正确
- 不加 cmap 的话 Matplotlib 可能用默认的彩色热力图（蓝色-绿色-黄色），看起来不对

```python
    plt.show()
```
- 显示所有子图，弹出一个可交互的图片浏览窗口
- 窗口关闭后函数才返回

---

### `__main__` 块

```python
if __name__ == '__main__':
```
- **Python 惯用写法**：当文件被直接运行时（`python mnist_save.py`），`__name__` 的值是 `'__main__'`，条件成立，执行下面的代码
- 当文件被 `import` 时，`__name__` 是 `'mnist_save'`，条件不成立，跳过下面的代码
- **为什么这样写**: 允许这个文件既能单独运行，又能被其他脚本 import 而不触发数据下载

```python
    train_data = mnist.MNIST(
        'mnist',
        train=True,
        transform=transforms.ToTensor(),
        download=True
    )
```
- `mnist.MNIST(...)` — 创建 MNIST 训练集对象
- 参数详解：
  - `'mnist'` — 数据存放的根目录
  - `train=True` — 加载训练集（60000 张）
  - `transform=transforms.ToTensor()` — 读图时自动转为张量 [0,1]
  - `download=True` — 如果本地没有数据，自动从互联网下载
- 返回一个 `torch.utils.data.Dataset` 对象

```python
    test_data = mnist.MNIST(
        'mnist',
        train=False,
        transform=transforms.ToTensor(),
        download=True
    )
```
- 同理，加载测试集
- `train=False` — 加载测试集（10000 张）

```python
    train_loader = data.DataLoader(
        dataset=train_data,
        batch_size=1,
        shuffle=True
    )
```
- `data.DataLoader(...)` — 创建数据加载器
- `batch_size=1` — **每次只取 1 张图**（因为要逐张保存为单独的文件）
- `shuffle=True` — 随机打乱顺序（保存时的编号就是随机的，无特殊含义）
- 返回一个可迭代的 DataLoader 对象

```python
    test_loader = data.DataLoader(
        dataset=test_data,
        batch_size=1,
        shuffle=True
    )
```
- 测试集的 DataLoader，参数同上

```python
    train_total = train_loader.__len__()
    test_total = test_loader.__len__()
```
- `.__len__()` — 返回 data_loader 有多少个 batch
- batch_size=1 时，batch 数 = 图片总数
- `train_total` = 60000，`test_total` = 10000

```python
    labels = train_data.targets
    print(train_data.targets)
```
- `train_data.targets` — MNIST 数据集的标签张量，形状 `(60000,)`
- 打印出来是一长串数字：`[5, 0, 4, 1, 9, ...]`

```python
    print(train_total, test_total)
```
- 打印：`60000 10000`

```python
    dataiter = iter(train_data)
    print(train_data)
```
- `iter(train_data)` — 从数据集获取迭代器
- `print(train_data)` — 打印数据集对象的信息

```python
    images, labs = dataiter.__next__()
```
- `.__next__()` — 取迭代器的下一个元素（即第一张图和标签）
- `images` — 形状 `(1, 28, 28)` 的张量（注意：这是直接从 Dataset 取的，不是从 DataLoader，所以没有 batch 维度）
- `labs` — 整数标签

```python
    print(type(images), type(labs))
    print(images.shape, labs)
```
- 打印图片和标签的类型和形状，调试用
- 输出示例：`<class 'torch.Tensor'> <class 'int'>`
- 输出示例：`torch.Size([1, 28, 28]) 5`

```python
    save()
    show()
```
- 执行保存函数：下载数据 → 转换为 JPEG → 写入 `mnist/` 目录
- 执行预览函数：弹出窗口显示 10 张样本图片

---

## 数据流总结

```
torchvision 下载 MNIST (IDX 二进制格式)
         │
         ▼
mnist.MNIST(transform=ToTensor())
→ 每张图返回 PyTorch Tensor: (1, 28, 28), 值域 [0.0, 1.0]
         │
         ▼
DataLoader(batch_size=1): 每张图单独处理
         │
         ▼
img.numpy() → reshape(28,28) → *255 → astype(uint8)
→ NumPy 数组: (28, 28), 值域 [0, 255]
         │
         ▼
Image.fromarray(array, 'L')
→ PIL 灰度图
         │
         ▼
.save('mnist/train/{label}/{index}.jpg')
→ JPEG 文件，白字黑底
```

---

## 关键技术点

| 要点 | 说明 |
|---|---|
| **MNIST 原始格式** | 白字黑底。值 1.0（255）= 白色笔画，值 0.0（0）= 黑色背景 |
| **batch_size=1** | 逐张保存，每张图一个文件 |
| **×255 + uint8** | ToTensor 把值压缩到了 [0,1]，要保存为图片必须恢复到 [0,255] 的 uint8 |
| **mode='L'** | 灰度模式保存，虽然模型训练时会被 `convert('RGB')` 转成 3 通道 |
| **download=True** | 首次运行自动下载，之后用缓存 |
