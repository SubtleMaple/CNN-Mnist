# `mnist_dataset.py` 逐行笔记

> 文件路径: `classification/zyf_mnist/mnist_dataset.py` | 行数: 21

---

## 文件作用概述

这个文件定义了一个**自定义 PyTorch 数据集类** `MnistData`。PyTorch 的训练流程需要从 `Dataset` 对象中取数据，`MnistData` 就是"告诉 PyTorch 怎么读取我们的 JPEG 图片"的说明书。

简单来说：PyTorch 的 `DataLoader` 问 "给我第 5 张图片"，`MnistData` 就去硬盘上找到第 5 张图片，打开它，转成张量，返回给 DataLoader。

---

## 引入的库

### `from torch.utils.data import Dataset`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch 深度学习框架 |
| **是什么** | `Dataset` 是 PyTorch 提供的**抽象基类**，定义了数据集的读取接口 |
| **作用** | 我们继承它并重写 `__len__` 和 `__getitem__` 两个方法，就能让 PyTorch 的 `DataLoader` 自动批量加载我们的数据 |
| **为什么需要它** | PyTorch 的训练循环依赖 Dataset/DataLoader 机制。如果不继承 Dataset，就不能用 `DataLoader` 的自动批处理、shuffle、多进程加载等功能 |

### `from PIL import Image`

| 项目 | 说明 |
|---|---|
| **来源** | Pillow 库（`pip install pillow`），是 Python 最常用的图像处理库 |
| **是什么** | `Image` 是 Pillow 的核心模块，提供了打开、保存、处理图片的所有功能 |
| **作用** | 这里用 `Image.open()` 打开 JPEG 文件，用 `.convert('RGB')` 把灰度图转为 RGB 三通道 |

---

## 函数与类详解

### 类: `MnistData(Dataset)`

**作用**: 自定义数据集类，继承 PyTorch 的 `Dataset`。

**为什么叫 `MnistData`**: Mnist（数据集名）+ Data（数据），直译为"MNIST 数据加载器"。

---

#### 方法: `__init__(self, data, transform=None, target_transform=None)`

**作用**: 构造函数，初始化数据集对象。在 `mnist_data = MnistData(trains, transform=...)` 时自动调用。

**参数详解**:

| 参数 | 类型 | 说明 |
|---|---|---|
| `data` | `list[tuple(str, int)]` | 数据列表，每个元素是 `(图片路径, 标签)` 的元组。例如 `('mnist/train/3/42.jpg', 3)` |
| `transform` | `callable` 或 `None` | 对**图片**的预处理操作，如 `transforms.ToTensor()`。默认为 None 表示不做处理 |
| `target_transform` | `callable` 或 `None` | 对**标签**的预处理操作，本项目未使用。默认为 None |

---

#### 方法: `__len__(self)`

**作用**: 返回数据集的总样本数。Python 的 `len(dataset)` 会调用这个方法。

**返回值**: `int` — 数据集中有多少张图片。

**为什么需要它**: `DataLoader` 需要知道总共有多少条数据，才能计算每个 epoch 有多少个 batch。

---

#### 方法: `__getitem__(self, index)`

**作用**: 根据索引取出一条数据。Python 的 `dataset[5]` 会调用这个方法。

**参数**: `index` (int) — 数据的索引/序号，从 0 到 `len(dataset)-1`。

**返回值**: `(img, target)` — 一个元组，包含处理后的图片张量和标签。

**为什么需要它**: `DataLoader` 每次取一个 batch 时，会调用多次 `__getitem__` 来获取 batch 中的每一张图片。

---

## 逐行代码解释

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2022/4/26 下午8:15
# @Author  : zhangyunfei
# @File    : mnist_dataset.py
# @Software: PyCharm
```
> 文件头注释，详见 [`__init__.md`](__init__.md) 笔记中的解释。

---

```python
from torch.utils.data import Dataset
```
- `torch.utils.data` 是 PyTorch 的**数据处理工具包**
- `Dataset` 是其中的**抽象基类**（Abstract Base Class）
- 我们要自定义数据集就必须继承它，并实现 `__len__` 和 `__getitem__` 两个方法
- 这是 PyTorch 数据加载体系的核心接口

```python
from PIL import Image
```
- `PIL` 是 **Python Imaging Library** 的缩写（实际上现在是 Pillow 库提供的）
- `Image` 模块提供了图片的读取、保存、格式转换等功能
- 这里主要用 `Image.open()` 打开 JPEG 文件

---

```python
# 自定义数据读取
class MnistData(Dataset):
```
- `class MnistData(Dataset):` — 定义一个类 `MnistData`，**继承** `Dataset`
- `(Dataset)` 表示父类是 `Dataset`，子类会继承父类的所有方法
- `# 自定义数据读取` — 中文注释，说明这个类的用途

---

```python
    def __init__(self, data, transform=None, target_transform=None):
```
- `def __init__` — **构造函数**（Constructor），创建对象时自动执行
- `self` — 指向实例本身的引用（Python 规定，所有实例方法的第一个参数必须是 self）
- `data` — 接收 `(图片路径, 标签)` 元组组成的列表
- `transform=None` — 默认值 `None`，表示不传时不做图片变换
- `target_transform=None` — 默认值 `None`，表示不传时不做标签变换

```python
        super(Dataset, self).__init__()
```
- `super(Dataset, self)` — 获取父类 `Dataset` 的引用
- `.__init__()` — 调用父类的构造函数
- **为什么这样做**: Python 的类继承要求子类在初始化自己的属性前，先初始化父类。虽然 `Dataset.__init__` 里几乎什么都没做，但这是个好习惯，确保父类中的初始化逻辑不会丢失

```python
        self.transform = transform
```
- 把传入的 `transform` 函数保存在实例属性 `self.transform` 里
- 之后在 `__getitem__` 中就能用 `self.transform(img)` 来调用它
- `self.xxx` 表示这个变量属于当前实例（instance），每个 `MnistData` 对象都有自己的 `transform`

```python
        self.target_transform = target_transform
```
- 同理，把标签的预处理函数保存起来
- 本项目中没有传 `target_transform`，所以这个属性始终是 `None`

```python
        self.samples = data
```
- 把 `(图片路径, 标签)` 的列表存到 `self.samples`
- `self.samples` 是整个数据集的核心数据，所有图片路径和标签都在这里
- 例如：`self.samples[0]` = `('mnist/train/0/1.jpg', 0)`

---

```python
    def __len__(self):
```
- `def __len__` — 特殊方法（dunder method），定义 `len(obj)` 的行为
- Python 内置函数 `len(dataset)` 实际上调用的就是 `dataset.__len__()`

```python
        return len(self.samples)
```
- 返回 `self.samples` 列表的长度
- 例如如果有 54000 条训练数据，返回值就是 54000
- `DataLoader` 用这个值除以 batch_size 来计算每个 epoch 有多少个 batch

---

```python
    def __getitem__(self, index):
```
- `def __getitem__` — 特殊方法，定义 `obj[index]` 的行为
- `index` — 整数索引，由 `DataLoader` 传入
- DataLoader 会在内部循环调用 `dataset[0]`, `dataset[1]`, ...

```python
        img_path, target = self.samples[index]
```
- **元组解包**（Tuple Unpacking）
- `self.samples[index]` 返回一个元组 `('mnist/train/3/42.jpg', 3)`
- `img_path` 拿到第一个元素（图片路径字符串）
- `target` 拿到第二个元素（标签整数）

```python
        img = Image.open(img_path)
```
- `Image.open(路径)` — 用 Pillow 打开图片文件
- **注意**：`Image.open()` 只是打开文件，并没有真正解码图片数据（惰性加载）
- 返回一个 `PIL.Image.Image` 对象
- 打开后的图片是**单通道灰度图**（因为 MNIST 保存时用的是 `mode='L'`）

```python
        img = img.convert('RGB')
```
- `.convert('RGB')` — 把图片从灰度模式（1 通道）转为 RGB 模式（3 通道）
- **为什么需要**: 模型 `CnnNet` 的第一层卷积期望输入是 3 通道（`in_channels=3`）
- 转换方法：灰度值 `x` 变为 RGB 三个通道都是 `x`（即 `(x, x, x)`），图片看起来仍然是灰度的，但数据结构从 `(28,28)` 变成了 `(28,28,3)`
- 如果不做这一步，后面会报错：`Expected 3 channels, got 1`

```python
        if self.transform is not None:
```
- 检查是否传入了 transform 函数
- `is not None` 是 Python 判断"非空"的惯用写法
- 如果 `transform` 是 `None`（没传），就跳过不执行

```python
            img = self.transform(img)
```
- 对图片应用预处理变换
- 在本项目中，`self.transform` 是 `transforms.ToTensor()`
- `ToTensor()` 做了两件事：
  1. 把 PIL Image（值域 0-255，形状 H×W×C）转为 PyTorch Tensor（值域 0.0-1.0，形状 C×H×W）
  2. 自动把 uint8 除以 255，归一化到 [0, 1] 区间
- 转换后：`(3, 28, 28)` 的浮点张量

```python
        if self.target_transform is not None:
```
- 同理，检查标签的预处理函数是否存在

```python
            target = self.target_transform(target)
```
- 对标签应用预处理（本项目未使用，这行不会被触发）

```python
        return img, target
```
- 返回一个元组：`(处理后的图片张量, 标签)`
- `DataLoader` 会把多个这样的返回值拼成 batch
- 拼 batch 后的形状：`(batch_size, 3, 28, 28)` 和 `(batch_size,)`

---

## 数据流总结

```
self.samples = [(路径, 标签), (路径, 标签), ...]
                      │
                      ▼  (index=5)
img_path='mnist/train/3/42.jpg', target=3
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
                      ▼  return
(img_tensor, label)
```

---

## 关键技术点

| 要点 | 说明 |
|---|---|
| **继承 Dataset** | 必须重写 `__len__` 和 `__getitem__`，这是 PyTorch 的规定 |
| **惰性加载** | 图片不是一次性全部加载到内存，而是 `__getitem__` 被调用时才读一张。这对大数据集很重要——60,000 张图全加载会占大量内存 |
| **convert('RGB')** | 关键步骤：灰度 1 通道 → RGB 3 通道，匹配模型输入 |
| **transform 时机** | 在读图时（`__getitem__`）现场做 transform，而不是提前处理。这叫"在线增强"（Online Augmentation） |
