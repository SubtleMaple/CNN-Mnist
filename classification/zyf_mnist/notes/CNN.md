# `CNN.py` 逐行笔记

> 文件路径: `classification/zyf_mnist/CNN.py` | 行数: 82

---

## 文件作用概述

这个文件定义了**卷积神经网络模型 `CnnNet`**——这是整个项目最核心的部分，相当于项目的"大脑"。它决定了模型的层数、每层的参数、数据在模型中的流动路径。

---

## 引入的库

### `import torch`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch |
| **是什么** | PyTorch 主模块 |
| **这里用到** | `torch.rand()` 生成随机测试数据；`torch.device()` 指定 GPU/CPU |

### `import torch.nn as nn`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch |
| **是什么** | `torch.nn` 是 PyTorch 的**神经网络模块**（Neural Network），包含了构建神经网络所需的所有组件 |
| **这里用到** | `nn.Module`（模型基类）、`nn.Sequential`（层容器）、`nn.Conv2d`（卷积层）、`nn.BatchNorm2d`（批归一化）、`nn.ReLU`（激活函数）、`nn.MaxPool2d`（最大池化）、`nn.AdaptiveAvgPool2d`（自适应平均池化）、`nn.Linear`（全连接层） |

### `from torchsummary import summary`

| 项目 | 说明 |
|---|---|
| **来源** | `torchsummary` 第三方包（`pip install torchsummary`） |
| **是什么** | 一个轻量级工具，能打印神经网络每一层的输入输出形状和参数量 |
| **这里用到** | `summary(model, (3, 28, 28))` — 在 `__main__` 中显示模型概要 |
| **类似 Keras** | 相当于 Keras 的 `model.summary()` |

---

## 类详解

### `CnnNet(nn.Module)` — CNN 分类网络

**作用**: 定义一个 3 层卷积神经网络，用于 28×28 图片的 10 分类（数字 0-9）。

**继承**: `nn.Module` — PyTorch 所有模型的基类。继承它意味着：
- 必须实现 `__init__`（定义层）和 `forward`（定义前向传播路径）
- 自动获得 `.to(device)`、`.train()`、`.eval()`、`.parameters()` 等方法
- PyTorch 会自动追踪这个模型中的所有参数

---

#### `__init__(self, classes=10)` — 模型构造

**作用**: 定义网络的所有层，并注册为模型的子模块。

**参数**: `classes` (int, 默认 10) — 最终分类的类别数。MNIST 有 0-9 共 10 类。

**注意**: 在 `__init__` 中只定义层结构，不定义数据流向。数据怎么走由 `forward()` 决定。

---

#### `forward(self, x)` — 前向传播

**作用**: 定义数据从输入到输出的完整路径。PyTorch 的 `model(x)` 语法实际上就是在调用 `model.forward(x)`。

**参数**: `x` (Tensor) — 输入张量，形状 `(batch_size, 3, 28, 28)`。

**返回值**: `out` (Tensor) — 输出张量，形状 `(batch_size, 10)`，10 个类别的"原始分数"（logits）。

---

## 逐行代码解释

### 文件头

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2022/4/26 下午8:16
# @Author  : zhangyunfei
# @File    : CNN.py
# @Software: PyCharm
```
> 详见 [`__init__.md`](__init__.md)。

---

### 导入

```python
import torch
```
- PyTorch 主库

```python
import torch.nn as nn
```
- `torch.nn` — PyTorch 的**神经网络模块**
- `as nn` — 起别名，后面用 `nn.Conv2d` 代替 `torch.nn.Conv2d`，更简洁
- `nn` 包含了构建 CNN 需要的所有"积木块"

```python
from torchsummary import summary
```
- 第三方工具 `torchsummary`
- 功能：打印模型的网络结构和参数量

---

### 类定义

```python
'''
    自定义建立一个3层的卷积神经网络
'''
```
- 多行字符串，用作**文档注释**（docstring）
- 虽然写在类外面，但它描述了这个类的用途

```python
# CNN分类网络
class CnnNet(nn.Module):
```
- `class CnnNet` — 定义类，名字 = "CNN + Network" 的组合
- `(nn.Module)` — **继承** PyTorch 的模块基类
- 所有 PyTorch 模型都必须继承 `nn.Module`

---

### `__init__` — 构建网络层

```python
    def __init__(self, classes=10):
```
- 构造函数，`classes=10` 是默认值（数字 0-9 = 10 个类别）
- 如果你要做 26 个字母分类，传入 `classes=26` 即可

```python
        super(CnnNet, self).__init__()
```
- `super(CnnNet, self)` — 获取父类 `nn.Module` 的引用
- `.__init__()` — 调用父类的构造函数
- **这行非常重要**：如果不调用 `super().__init__()`，PyTorch 无法正确注册模型的层和参数，导致 `.parameters()` 返回空列表，训练时优化器拿不到参数！

```python
        # 分类数
        self.classes = classes
```
- 把分类数保存到实例属性中（虽然在当前代码中没有再使用它，但保留是好习惯）

---

#### 卷积层 1: `self.conv1`

```python
        # 第一层卷积，输入：bs*3*28*28 输出：bs*16*14*14
        self.conv1 = nn.Sequential(
```
- `self.conv1` — 这是模型的**第一个卷积模块**，名字中的 `1` 表示第 1 层
- `nn.Sequential(...)` — **顺序容器**，把多个操作按顺序串联成一条"流水线"
- `Sequential` 的好处：数据自动按顺序流经每一层，不需要在 `forward` 中手动写每一步
- 注释 `bs*3*28*28`：bs = batch size（批次大小）

```python
            # 卷积 输入：bs*3*28*28  输出：bs*16*28*28
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
```
- `nn.Conv2d(...)` — **二维卷积层**，这是 CNN 最核心的组件

**参数详解**：

| 参数 | 值 | 含义 |
|---|---|---|
| `in_channels` | 3 | 输入的通道数。RGB 图片有 3 个通道 |
| `out_channels` | 16 | 输出的通道数。即使用 16 个卷积核，每个卷积核产生一张特征图（feature map） |
| `kernel_size` | 3 | 卷积核（滤波器）的大小为 3×3 |
| `stride` | 1 | 步长。卷积核每次移动 1 个像素 |
| `padding` | 1 | 边缘填充。在图片四周各加 1 圈 0 值像素 |

**形状计算**（记住这个公式！）：
```
输入形状：(N, C_in, H, W)
输出形状：(N, C_out, H_out, W_out)

H_out = floor((H + 2×padding - kernel_size) / stride + 1)
      = floor((28 + 2×1 - 3) / 1 + 1)
      = floor(28)
      = 28
```
因为 `padding=1` 和 `kernel_size=3` 配合 `stride=1`，空间尺寸不变：28×28 → 28×28

**卷积核做了什么**：每个 3×3 的卷积核在图片上滑动，每次与图片上 3×3 的像素做**逐元素乘法再求和**，得到一个特征值。16 个卷积核产生 16 张特征图。

```python
            # 归一化
            nn.BatchNorm2d(16),
```
- `nn.BatchNorm2d(num_features)` — **批归一化层**（Batch Normalization）
- `16` — 与前一层的输出通道数一致，对每个通道独立归一化

**批归一化做了什么**：
1. 把 16 张特征图的数值分布调整为均值 = 0，标准差 = 1
2. 然后用两个可学习参数 γ (scale) 和 β (shift) 对标准化后的值做缩放和平移

**为什么需要批归一化**：
- 防止数值过大或过小（梯度消失/爆炸）
- 让训练更稳定，可以用更大的学习率
- 有一些正则化效果，略微减少过拟合
- 减小对初始化的敏感性

```python
            # 激活函数
            nn.ReLU(),
```
- `nn.ReLU()` — **ReLU 激活函数**：`f(x) = max(0, x)`
- 把负值全部变成 0，正值保持不变
- **为什么需要激活函数**：如果不加激活函数，多层卷积等价于一层（线性变换的叠加还是线性的）。ReLU 引入**非线性**，让网络能学习复杂模式
- **ReLU 的优点**：计算简单（只是一个 max 操作），梯度不会像 sigmoid/tanh 那样饱和

```python
            # 最大池化：输入:bs*16*28*28  输出：bs*16*14*14
            nn.MaxPool2d(2)
```
- `nn.MaxPool2d(kernel_size)` — **最大池化层**
- `2` — 池化窗口为 2×2，步长默认等于 kernel_size（即 2）

**最大池化做了什么**：
- 在 2×2 的窗口中取最大值，窗口之间不重叠（步长=2）
- 空间尺寸减半：28×28 → 14×14
- 通道数不变：16 → 16

**为什么需要池化**：
- **降维**：减少计算量（面积从 28²=784 降到 14²=196）
- **平移不变性**：数字稍微移动，池化后的特征变化不大
- **保留重要特征**：取最大值相当于"只要检测到某个特征就保留"

```python
        )
```
- `nn.Sequential` 的结束括号

**conv1 总结**：
```
输入: (bs, 3, 28, 28)
  → Conv2d(3→16, 3×3)  → (bs, 16, 28, 28)   # 提取特征，尺寸不变
  → BatchNorm2d(16)     → (bs, 16, 28, 28)   # 数值标准化
  → ReLU()              → (bs, 16, 28, 28)   # 非线性激活
  → MaxPool2d(2)        → (bs, 16, 14, 14)   # 降采样，尺寸减半
```

---

#### 卷积层 2: `self.conv2`

```python
        # 第二层卷积，输入：bs*16*14*14 输出：bs*64*7*7
        self.conv2 = nn.Sequential(
```
- 注释有笔误：实际输出是 `bs*32*7*7`，不是 `bs*64*7*7`

```python
            # 卷积 输入：bs*16*14*14  输出：bs*32*14*14
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
```
- `in_channels=16` — 接收上一步 conv1 的输出（16 个特征图）
- `out_channels=32` — 用 32 个卷积核，提取更高级的特征
- `padding=1` 保持空间尺寸：14×14 → 14×14
- **通道数从 16→32**：随着网络深入，通道数增多 → 特征种类更丰富

```python
            # 归一化
            nn.BatchNorm2d(32),
            # 激活函数
            nn.ReLU(),
            # 最大池化：输入:bs*16*14*14  输出：bs*32*7*7
            nn.MaxPool2d(2)
```
- 与 conv1 相同的 BN+ReLU+Pool 结构
- 池化后尺寸再减半：14×14 → 7×7

```python
        )
```

**conv2 总结**：
```
输入: (bs, 16, 14, 14)
  → Conv2d(16→32, 3×3)  → (bs, 32, 14, 14)
  → BN + ReLU + MaxPool  → (bs, 32, 7, 7)
```

---

#### 卷积层 3: `self.conv3`

```python
        # 第三层卷积，输入：bs*32*7*7 输出：bs*64*3*3
        self.conv3 = nn.Sequential(
            # 卷积 输入：bs*32*7*7  输出：bs*64*3*3
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
```
- `in_channels=32`，`out_channels=64` — 通道数继续翻倍
- `padding=1` 保持 7×7 → 7×7

```python
            # 归一化
            nn.BatchNorm2d(64),
            # 激活函数
            nn.ReLU(),
            # 最大池化：输入：bs*32*7*7 输出：bs*64*3*3
            nn.MaxPool2d(2)
```
- 池化后：7×7 → **3×3**（7/2=3.5，向下取整=3）

```python
        )
```

**conv3 总结**：
```
输入: (bs, 32, 7, 7)
  → Conv2d(32→64, 3×3)  → (bs, 64, 7, 7)
  → BN + ReLU + MaxPool  → (bs, 64, 3, 3)
```

---

#### 自适应池化: `self.advpool`

```python
        # 自适应池化，将bs*64*3*3映射为bs*64*1*1
        self.advpool = nn.AdaptiveAvgPool2d((1, 1))
```
- `nn.AdaptiveAvgPool2d(output_size)` — **自适应平均池化**
- `(1, 1)` — 无论输入多大，都压缩成 1×1 的输出
- **平均池化 vs 最大池化**：平均池化取窗口内所有值的平均值，最大池化取最大值

**自适应池化做了什么**：
- 输入：64 张 3×3 的特征图
- 对每张 3×3 的特征图，计算所有 9 个值的平均 → 1 个数字
- 输出：64 个数字（等价于 64 张 1×1 的特征图）

**为什么用自适应池化而不是直接用全连接层**：
- 如果直接 flatten → 64×3×3 = 576 个特征 → 全连接层参数量大
- 自适应池化先把 3×3 压缩成 1×1 → 64 个特征 → 全连接层参数少
- 而且自适应池化让网络对输入尺寸更灵活
- 其实这里（输入固定 3×3）用普通 `nn.AvgPool2d(3)` 效果一样，但自适应池化可以适应不同尺寸

---

#### 全连接层: `self.fc`

```python
        # 全连接层
        self.fc = nn.Linear(64, self.classes)
```
- `nn.Linear(in_features, out_features)` — **全连接层**（也叫稠密层/Dense）
- `64` — 输入特征数（= 自适应池化输出的 64 个值）
- `self.classes` — 输出特征数 = 10（10 个类别的分数）
- **全连接层做了什么**：`output = input @ weight + bias`（矩阵乘法 + 偏置）
- 这是最终的"决策层"，综合 64 个特征，输出 10 个数字（每个数字对应一个类别的"证据"）

---

### `forward()` — 前向传播

```python
    def forward(self, x):
```
- `x` — 输入数据，形状 `(batch_size, 3, 28, 28)`

```python
        x = self.conv1(x)
```
- 数据流经第一个卷积模块
- 形状变化：`(bs, 3, 28, 28)` → `(bs, 16, 14, 14)`

```python
        x = self.conv2(x)
```
- 数据流经第二个卷积模块
- 形状变化：`(bs, 16, 14, 14)` → `(bs, 32, 7, 7)`

```python
        x = self.conv3(x)
```
- 数据流经第三个卷积模块
- 形状变化：`(bs, 32, 7, 7)` → `(bs, 64, 3, 3)`

```python
        x = self.advpool(x)
```
- 自适应平均池化
- 形状变化：`(bs, 64, 3, 3)` → `(bs, 64, 1, 1)`
- 此时的 x：64 个数字，每个数字概括了一张特征图的全局信息

```python
        # 需要将多维度的值展平为一维，送入linear中，但是需要保持batchsize的维度
        # 例如2*64*1*1 变成2*64
        out = x.view(x.size(0), -1)
```
- `x.view(shape)` — 改变张量形状（不改变数据，只改变"视角"）
- `x.size(0)` — 获取第 0 维的大小（即 batch_size）
- `-1` — PyTorch 自动计算这个维度的大小（这里会自动算出 64）
- 形状变化：`(bs, 64, 1, 1)` → `(bs, 64)`
- 对于 batch_size=2 的例子：`(2, 64, 1, 1)` → `(2, 64)`

```python
        out = self.fc(out)
```
- 全连接层做最终分类
- 形状变化：`(bs, 64)` → `(bs, 10)`
- 输出 10 个数字（logits），数字最大的那个就是预测的类别

```python
        return out
```
- 返回输出 logits
- **注意**：这里返回的是"原始分数"（logits），不是概率（softmax 之后的结果）
- 原因：PyTorch 的 `CrossEntropyLoss` 内部已经包含了 softmax，所以模型不需要输出 softmax 后的概率

---

### `__main__` 测试块

```python
if __name__ == '__main__':
```
- 直接运行此文件时执行（被 import 时不执行）

```python
    # 测试数据
    x = torch.rand((2, 3, 28, 28))
```
- `torch.rand(shape)` — 生成形状为 `shape` 的随机张量，值域 [0, 1)
- `(2, 3, 28, 28)` — 模拟 2 张 RGB 图片，28×28
- 用来测试模型的输入输出尺寸是否正确

```python
    cnn = CnnNet(classes=10)
```
- 创建一个 `CnnNet` 实例，10 分类

```python
    print(cnn)
```
- 打印模型结构（PyTorch 会自动显示所有子模块）

```python
    out = cnn(x)
```
- 前向传播，等价于 `cnn.forward(x)`
- `out` 形状为 `(2, 10)`，2 张图，每张图 10 个类别的分数

```python
    print(out)
```
- 打印输出 tensor，可以看到类似这样的数值：
  ```
  tensor([[ 0.0234, -0.0156,  0.0089, ...,  0.0123],
          [-0.0034,  0.0278, -0.0091, ..., -0.0045]])
  ```
  每行是每张图片在 10 个类别上的 logits（可能正可能负，未经过 softmax）

```python
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```
- `torch.device(...)` — 创建一个设备对象
- `torch.cuda.is_available()` — 检查是否有 NVIDIA GPU
- 有 GPU → `device='cuda'`；无 GPU → `device='cpu'`

```python
    cnn = cnn.to(device)
```
- `.to(device)` — 把模型的所有参数和缓冲区迁移到指定设备
- GPU 计算比 CPU 快几十倍（对卷积运算尤其明显）

```python
    # 网络模型的数据流程及参数信息
    summary(cnn, (3, 28, 28))
```
- `summary(model, input_shape)` — 打印模型的参数信息
- `(3, 28, 28)` — 单张图的大小（不含 batch 维度）
- 输出示例：

```
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1           [-1, 16, 28, 28]             448
       BatchNorm2d-2           [-1, 16, 28, 28]              32
              ReLU-3           [-1, 16, 28, 28]               0
         MaxPool2d-4           [-1, 16, 14, 14]               0
            Conv2d-5           [-1, 32, 14, 14]           4,640
       BatchNorm2d-6           [-1, 32, 14, 14]              64
              ReLU-7           [-1, 32, 14, 14]               0
         MaxPool2d-8             [-1, 32, 7, 7]               0
            Conv2d-9             [-1, 64, 7, 7]          18,496
      BatchNorm2d-10             [-1, 64, 7, 7]             128
             ReLU-11             [-1, 64, 7, 7]               0
        MaxPool2d-12             [-1, 64, 3, 3]               0
 AdaptiveAvgPool2d-13             [-1, 64, 1, 1]               0
           Linear-14                   [-1, 10]             650
================================================================
Total params: 24,458
Trainable params: 24,458
Non-trainable params: 0
----------------------------------------------------------------
```

---

## 网络结构全景图

```
输入: (bs, 3, 28, 28)     ← 28×28 RGB 图片
    │
    ▼
┌─ conv1 ───────────────────────────────────────┐
│ Conv2d(3→16, 3×3, pad=1) → (bs, 16, 28, 28)  │
│ BatchNorm2d(16)                                │
│ ReLU()                                         │
│ MaxPool2d(2)             → (bs, 16, 14, 14)    │
└────────────────────────────────────────────────┘
    │
    ▼
┌─ conv2 ───────────────────────────────────────┐
│ Conv2d(16→32, 3×3, pad=1) → (bs, 32, 14, 14) │
│ BatchNorm2d(32)                                │
│ ReLU()                                         │
│ MaxPool2d(2)             → (bs, 32, 7, 7)      │
└────────────────────────────────────────────────┘
    │
    ▼
┌─ conv3 ───────────────────────────────────────┐
│ Conv2d(32→64, 3×3, pad=1) → (bs, 64, 7, 7)   │
│ BatchNorm2d(64)                                │
│ ReLU()                                         │
│ MaxPool2d(2)             → (bs, 64, 3, 3)      │
└────────────────────────────────────────────────┘
    │
    ▼
AdaptiveAvgPool2d(1,1)     → (bs, 64, 1, 1)
    │
    ▼
Flatten (view)             → (bs, 64)
    │
    ▼
Linear(64→10)              → (bs, 10)   ← 原始分数 (logits)
    │
    ▼
    交给 CrossEntropyLoss（内部含 softmax）计算损失
    或 softmax 后取 argmax 得到预测结果
```

---

## 关键技术点

| 要点 | 说明 |
|---|---|
| **为什么是 3 层卷积** | MNIST 图片小（28×28），3 层卷积足够提取有效特征。更深的网络反而容易过拟合 |
| **通道数逐层翻倍** | 3→16→32→64，这是 CNN 的经典设计模式：空间尺寸递减，通道数递增。浅层学边缘/纹理，深层学形状/语义 |
| **padding=1** | `kernel_size=3` 时，`padding=1` 让输入输出空间尺寸不变，方便设计 |
| **Sequential 容器** | 把 Conv+BN+ReLU+Pool 打包成一个逻辑模块，代码更清晰 |
| **forward 中不写 softmax** | 因为 `CrossEntropyLoss` 内部自动包含，避免重复计算 |
| **总参数量 ~24,000** | 很小的模型，CPU 也能轻松训练和推理 |
