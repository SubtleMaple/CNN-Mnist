# `train.py` 逐行笔记

> 文件路径: `classification/zyf_mnist/train.py` | 行数: 110

---

## 文件作用概述

这是整个项目的**训练脚本**——负责加载图片数据、构建模型、进行训练循环，并保存训练好的最佳模型。训练完成后，`checkpoints/best_model.pth` 就是可以用于推理的"成品"。

---

## 引入的库

### `import torch`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch |
| **作用** | 张量操作、设备管理。这里用于 `torch.device()`、`torch.save()`、`torch.sum()` 等 |

### `import torch.nn as nn`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch |
| **作用** | 神经网络工具。这里用 `nn.functional.softmax()` 和 `nn.CrossEntropyLoss()` |

### `from torch.utils.data import DataLoader`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch |
| **作用** | 数据加载器——把 Dataset 包装成可迭代的批次加载器，支持 shuffle、多进程 |

### `from torchvision import transforms`

| 项目 | 说明 |
|---|---|
| **来源** | PyTorch torchvision |
| **作用** | 图片预处理。这里用 `transforms.Compose` 和 `transforms.ToTensor` |

### `import random`

| 项目 | 说明 |
|---|---|
| **来源** | Python 标准库 |
| **作用** | 随机数工具。这里用 `random.shuffle()` 打乱数据列表，实现训练/验证集的随机划分 |

### `import os`

| 项目 | 说明 |
|---|---|
| **来源** | Python 标准库 |
| **作用** | 文件系统操作。`os.makedirs()` 创建模型保存目录，`os.listdir()` 列出文件，`os.path.join()` 拼接路径 |

### `from mnist_dataset import MnistData`

| 项目 | 说明 |
|---|---|
| **来源** | 本项目同目录下的 `mnist_dataset.py` |
| **作用** | 自定义数据集类，用于加载 JPEG 图片 |

### `from CNN import CnnNet`

| 项目 | 说明 |
|---|---|
| **来源** | 本项目同目录下的 `CNN.py` |
| **作用** | CNN 模型类 |

### `import time`

| 项目 | 说明 |
|---|---|
| **来源** | Python 标准库 |
| **作用** | 计时。`time.time()` 记录每个 epoch 的开始/结束时间 |

---

## 函数详解

### `split_data(files)` — 划分训练集/验证集

**作用**: 把全部数据随机分成训练集（90%）和验证集（10%）。

**参数**: `files` — `[(路径, 标签), ...]` 格式的列表。

**返回值**: `(train_data, val_data)` — 两个子列表。

**为什么需要验证集**: 训练时用验证集评估模型在"没见过"的数据上的表现，检测是否过拟合。

---

### `train(model, loss_func, optimizer, checkpoints, epoch)` — 训练主循环

**作用**: 执行完整的训练流程。每个 epoch 中先训练一遍所有数据，然后在验证集上评估。

**参数**:

| 参数 | 说明 |
|---|---|
| `model` | CnnNet 实例 |
| `loss_func` | 损失函数（CrossEntropyLoss） |
| `optimizer` | 优化器（SGD） |
| `checkpoints` | 模型保存路径字符串 |
| `epoch` | 总训练轮数（如 100） |

---

## 逐行代码解释

### 文件头 + 导入

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2022/4/26 下午8:16
# @Author  : zhangyunfei
# @File    : train.py
# @Software: PyCharm
```
> 详见 [`__init__.md`](__init__.md)。

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import random
import os
from mnist_dataset import MnistData
from CNN import CnnNet
import time
```

```python
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
```
- 这是 macOS 上解决 OpenMP 库冲突的环境变量
- 在 Windows/Linux 上一般不需要，但不会有副作用
- 如果不设置，macOS 上可能报 `OMP: Error #15: Initializing libomp.dylib`

---

### `split_data()` 函数

```python
def split_data(files):
    """
    :param files:
    :return:
    """
```
- docstring（文档字符串），用 `:param` 和 `:return` 格式标注参数和返回值
- 这里没有填写具体说明，但格式是正确的

```python
    random.shuffle(files)
```
- `random.shuffle(list)` — **原地**随机打乱列表元素的顺序
- **为什么打乱**: 原始数据是按标签排序的（0 的所有图、1 的所有图...），不打乱的话训练集会全是某几个数字，验证集全是另外的数字
- **原地操作**: `files` 本身被修改，不需要赋值

```python
    # 计算比例系数，分割数据训练集和验证集
    ratio = 0.9
```
- `ratio = 0.9` — 90% 用于训练，10% 用于验证

```python
    offset = int(len(files) * ratio)
```
- `len(files)` — 总数据量（如 54000）
- `len(files) * ratio` — 如 `54000 * 0.9 = 48600.0`
- `int(...)` — 转整数（小数部分截断）→ `48600`
- `offset` — 分割位置："前 48600 条 = 训练集，后 5400 条 = 验证集"
- 注意：这是直接在 `train.py` 中计算的，不是 `mnist_save.py`。数据来自 `mnist/train/` 目录（训练集那 60000 张），然后再按 9:1 划分。测试集那 10000 张在这个项目中没用于训练

```python
    train_data = files[:offset]
```
- Python 切片：取前 `offset` 条 → 训练集
- `[:offset]` = 从索引 0 到 offset-1

```python
    val_data = files[offset:]
```
- Python 切片：取第 `offset` 条到最后 → 验证集
- `[offset:]` = 从索引 offset 到末尾

```python
    return train_data, val_data
```
- 返回两个列表

---

### `train()` 函数

```python
def train(model, loss_func, optimizer, checkpoints, epoch):
```
- `model` — CnnNet 实例（已在 `__main__` 中移到 GPU/CPU）
- `loss_func` — `nn.CrossEntropyLoss()` 实例
- `optimizer` — `torch.optim.SGD(...)` 实例
- `checkpoints` — 字符串 `'checkpoints'`
- `epoch` — 总轮数（传入 100，range 从 1 到 99）

```python
    print('Train......................')
```

```python
    # 记录每个epoch的loss和acc
    best_acc = 0
    best_epoch = 0
```
- `best_acc = 0` — 历史最佳验证准确率，初始为 0（任何有意义的结果都会超过 0）
- `best_epoch = 0` — 最佳准确率出现在哪个 epoch

---

#### 训练循环

```python
    for epoch in range(1, epoch):
```
- `range(1, 100)` — 生成 1, 2, 3, ..., 99（注意不包括 100）
- 循环变量命名为 `epoch`，**覆盖**了函数参数中的 `epoch`（参数 `epoch=100` 被 `for` 循环内的 `epoch=1,2,...,99` 覆盖了）
- 这意味着实际训练 99 轮

```python
        # 设置计时器，计算每个epoch的用时
        start_time = time.time()
```
- `time.time()` — 返回当前 Unix 时间戳（从 1970-01-01 以来的秒数，浮点数）
- 记录 epoch 开始时间

```python
        model.train()
```
- **切换到训练模式**
- 影响：BatchNorm 层使用**当前 batch 的统计量**（而非训练好的滑动平均值）
- Dropout 层激活（本模型没 Dropout，但这句仍是好习惯）
- 每个 epoch 开始时必须调用，因为验证阶段会把模型切到 `.eval()`

```python
        # 记录每个epoch的loss和acc
        train_loss, train_acc, val_loss, val_acc = 0, 0, 0, 0
```
- Python 的多变量赋值：四个变量同时初始化为 0
- 这些变量用于**累加**整个 epoch 中每个 batch 的损失和正确数，最后除以总数得到平均值

---

##### 训练阶段

```python
        for i, (inputs, labels) in enumerate(train_data):
```
- `train_data` — DataLoader 对象，可迭代
- 每次迭代返回一个 batch：`inputs`（形状 `(32, 3, 28, 28)`），`labels`（形状 `(32,)`）
- `enumerate` — 同时获取批次序号 `i`（从 0 开始）
- 总迭代次数 = 训练集样本数 / batch_size = 48600 / 32 ≈ 1519 次

```python
            inputs = inputs.to(device)
            labels = labels.to(device)
```
- `.to(device)` — 把数据迁移到 GPU（如果有的话）
- 模型和数据必须在同一个设备上；模型已在 `__main__` 中 `.to(device)`

```python
            # 预测输出
            outputs = model(inputs)
```
- `model(inputs)` — 前向传播，调用 `model.forward(inputs)`
- `outputs` — 形状 `(32, 10)`，每张图的 10 个 logits
- 这里叫 `outputs` 而非 `logits`，是一个通用叫法

```python
            # 计算损失
            loss = loss_func(outputs, labels)
```
- `loss_func` 是 `CrossEntropyLoss`
- `loss_func(outputs, labels)` 做了两件事：
  1. 对 outputs 做 softmax：logits → 概率分布
  2. 对概率分布和真实标签计算交叉熵
- **交叉熵**衡量两个概率分布的差异：预测概率越准确，交叉熵越小
- `loss` — 一个标量张量，如 `tensor(0.3421)`

**交叉熵公式**：
```
Loss = -Σ y_true × log(y_pred)
       = -log(y_pred[正确类别])
```
例如真实标签是 3，模型预测 3 的概率只有 0.2，则 loss = -log(0.2) = 1.61
如果模型预测 3 的概率是 0.99，则 loss = -log(0.99) ≈ 0.01

```python
            # 因为梯度是累加的，需要清零
            optimizer.zero_grad()
```
- `.zero_grad()` — 把优化器中所有参数的梯度清零
- **这一步至关重要！** PyTorch 的梯度默认是**累加**的（方便 RNN 等需要梯度累加的场景），不手动清零的话梯度会越来越大
- 如果忘了写这行，训练会完全失败（梯度爆炸）

```python
            # 反向传播
            loss.backward()
```
- `.backward()` — **反向传播**（Backpropagation）
- PyTorch 的 autograd 引擎自动计算 `loss` 对每个参数的**梯度**（导数）
- 梯度表示"每个参数增加/减少一点，loss 会增加/减少多少"
- 计算完的梯度存储在 `param.grad` 中

```python
            # 优化器
            optimizer.step()
```
- `.step()` — **参数更新**
- SGD 的更新公式：`param_new = param_old - lr × grad`
- 优化器根据梯度，沿"让 loss 变小"的方向调整每个参数
- lr（学习率）= 0.01

```python
            # 计算准确率
            output = nn.functional.softmax(outputs, dim=1)
```
- `nn.functional.softmax(tensor, dim)` — 对 logits 做 softmax，转为概率
- `dim=1` — 在第 1 维（类别维度）上做 softmax
- 形状 `(32, 10)` → `(32, 10)`，每行的 10 个概率加起来 = 1.0

```python
            pred = torch.argmax(output, dim=1)
```
- `torch.argmax(tensor, dim)` — 找每行（dim=1）中最大值的**索引**
- 形状 `(32, 10)` → `(32,)`，每个元素是 0-9 的预测数字
- 例如 `pred = [3, 7, 1, 5, ...]`

```python
            acc = torch.sum(pred == labels)
```
- `pred == labels` — 逐元素比较，返回布尔张量 `[True, False, True, ...]`
- `torch.sum(...)` — 统计 True 的数量（True=1, False=0）
- `acc` — 这个 batch 中预测正确的图片数

```python
            train_loss += loss.item()
```
- `loss.item()` — 把标量张量转为 Python float（如 `tensor(0.3421)` → `0.3421`）
- `+=` — 累加到 epoch 总损失中

```python
            train_acc += acc.item()
```
- `acc.item()` — 正确数转为 Python 数值
- 累加正确数

---

##### 验证阶段

```python
        # 验证集进行验证
        model.eval()
```
- **切换到评估模式**
- BatchNorm 层使用训练阶段累积的**全局统计量**（滑动平均），而非 batch 统计量
- 这是必需的，因为推理时没有 batch 概念

```python
        with torch.no_grad():
```
- `torch.no_grad()` — **上下文管理器**，进入后禁用梯度计算
- **为什么需要**: 验证时不需要反向传播，禁用梯度可以节省大量显存和计算

```python
            for i, (inputs, labels) in enumerate(val_data):
```
- 遍历验证集的 DataLoader
- 验证集约 5400 张图，每个 batch 32 张，约 169 次迭代

```python
                inputs = inputs.to(device)
                labels = labels.to(device)
```
- 移到 GPU/CPU

```python
                # 预测输出
                outputs = model(inputs)
```
- 前向传播

```python
                # 计算损失
                loss = loss_func(outputs, labels)
```
- 计算验证损失

```python
                # 计算准确率
                output = nn.functional.softmax(outputs, dim=1)
                pred = torch.argmax(output, dim=1)
```
- softmax → argmax，与训练阶段完全一致

```python
                acc = torch.sum(pred == labels)
```
- 统计正确数

```python
                val_loss += loss.item()
                val_acc += acc.item()
```
- 累加验证集的损失和正确数

---

##### 统计与输出

```python
        # 计算每个epoch的训练损失和精度
        train_loss_epoch = train_loss / train_data_size
```
- 总损失 ÷ 样本数 = 平均损失
- `train_data_size` — 训练集样本总数（在 `__main__` 中定义）

```python
        train_acc_epoch = train_acc / train_data_size
```
- 总正确数 ÷ 总样本数 = 准确率（0~1 之间的小数，如 0.9876）

```python
        # 计算每个epoch的验证集损失和精度
        val_loss_epoch = val_loss / val_data_size
        val_acc_epoch = val_acc / val_data_size
```
- 同上，验证集的平均损失和准确率

```python
        end_time = time.time()
```
- epoch 结束时间

```python
        print(
            'epoch:{} | time:{:.4f} | train_loss:{:.4f} | train_acc:{:.4f} | eval_loss:{:.4f} | val_acc:{:.4f}'.format(
                epoch,
                end_time - start_time,
                train_loss_epoch,
                train_acc_epoch,
                val_loss_epoch,
                val_acc_epoch))
```
- 打印格式化字符串
- `{:.4f}` — 保留 4 位小数的浮点数
- 输出示例：`epoch:25 | time:49.0617 | train_loss:0.0009 | train_acc:0.9938 | eval_loss:0.0015 | val_acc:0.9870`

---

##### 保存最佳模型

```python
        # 记录验证集上准确率最高的模型
        best_model_path = checkpoints + "/" + 'best_model' + '.pth'
```
- 拼接路径：`'checkpoints/best_model.pth'`
- `.pth` 是 PyTorch 的模型文件惯例扩展名

```python
        if val_acc_epoch >= best_acc:
```
- 如果当前 epoch 的验证准确率 ≥ 历史最佳（`>=` 而非 `>`，允许并列）

```python
            best_acc = val_acc_epoch
```
- 更新历史最佳准确率

```python
            best_epoch = epoch
```
- 记录最佳 epoch

```python
            torch.save(model, best_model_path)
```
- `torch.save(model, path)` — **保存整个模型对象**（含结构和参数）
- 不是保存 `state_dict`，而是把整个 `model` 序列化
- 优点：加载时不需要重新定义模型类
- 缺点：文件稍大，且依赖模型类代码
- 注意：如果之前有 `best_model.pth` 会直接覆盖

```python
        print('Best Accuracy for Validation :{:.4f} at epoch {:d}'.format(
            best_acc, best_epoch))
```
- 打印当前最佳记录
- `{:d}` — 整数格式

```python
        # 每迭代50次保存一次模型
        # if epoch % 50 == 0:
        #     model_name = '/epoch_' + str(epoch) + '.pt'
        #     torch.save(model, checkpoints + model_name)
```
- 被注释掉的代码：原本想每 50 epoch 保存一次检查点
- 作者选择了另一种策略：只保存最好的

```python
    # 保存最后的模型
    torch.save(model, checkpoints + '/last.pt')
```
- 训练结束后，保存最后一轮的模型（不一定是最好）
- 这行在 `for` 循环外面，和 `for` 对齐
- 注意：保存的是第 99 epoch 的模型状态

---

### `__main__` 块

```python
if __name__ == '__main__':
```

```python
    # batchsize
    bs = 32
```
- 批次大小。每次取 32 张图片一起训练
- 为什么是 32：经验值。太小 → 训练不稳定，太大 → 显存不够

```python
    # learning rate
    lr = 0.01
```
- 学习率。参数更新的步长
- 0.01 对 SGD + MNIST 来说比较合适

```python
    # epoch
    epoch = 100
```
- 训练 100 轮（实际 for 循环是 `range(1, 100)` 即 99 轮）

```python
    # checkpoints,模型保存路径
    checkpoints = 'checkpoints'
    os.makedirs(checkpoints, exist_ok=True)
```
- 创建模型保存目录

```python
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
```
- `transforms.Compose([...])` — 把多个 transform 组合成一条流水线
- 这里只有一个 `ToTensor()`，但用 `Compose` 包裹方便以后添加更多变换（如 `Normalize`）

```python
    # 训练0-9的数据
    labels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
```
- 要训练的数字类别

```python
    base_dir = 'mnist/train'
```
- 训练图片的根目录

```python
    imgs = []
```
- 初始化空列表，用于存储 `(路径, 标签)` 元组

```python
    # 获取数据
    for label in labels:
```
- 遍历 0-9 每个数字

```python
        label_dir = os.path.join(base_dir, str(label))
```
- `os.path.join(路径1, 路径2)` — 跨平台路径拼接
- Windows: `'mnist/train\\3'`，Linux: `'mnist/train/3'`
- 比用 `+` 拼接更安全（自动处理分隔符差异）

```python
        images = os.listdir(label_dir)
```
- `os.listdir(目录)` — 列出目录下所有文件名
- 返回文件名列表：`['0.jpg', '1.jpg', '2.jpg', ...]`

```python
        for img in images:
            img_path = os.path.join(label_dir, img)
            imgs.append((img_path, label))
```
- 对每张图片：拼接完整路径，和标签一起加入 `imgs` 列表
- 例如：`['mnist/train/0/0.jpg', 0]`

```python
    print(len(imgs))
```
- 打印总图片数：60000

```python
    # 将训练数据拆分成训练集和验证集
    trains, vals = split_data(imgs)
```
- 调用 `split_data`：打乱 + 按 9:1 划分
- `trains` — ~54000 条训练数据
- `vals` — ~6000 条验证数据

```python
    # 加载训练集数据
    train_dataset = MnistData(trains, transform=transform)
    train_data = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=0
    )
```
- `MnistData(...)` — 自定义数据集包装
- `DataLoader(...)` — 数据加载器
  - `batch_size=32` — 每批 32 张
  - `shuffle=True` — 每个 epoch 随机打乱顺序
  - `num_workers=0` — 主线程加载（Windows 上多进程加载容易出问题）

```python
    # 加载验证集数据
    val_dataset = MnistData(vals, transform=transform)
    val_data = DataLoader(
        val_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=0
    )
```
- 验证集的 DataLoader（shuffle 对验证集来说无所谓，不影响准确率计算）

```python
    train_data_size = train_dataset.__len__()
    val_data_size = val_dataset.__len__()
```
- 获取样本数，用于后面计算平均值
- 也可以用 `len(train_dataset)`

```python
    print(train_dataset.__len__())
    print(val_dataset.__len__())
```

```python
    # 加载模型
    model = CnnNet(classes=10)
```
- 创建模型实例

```python
    # GPU是否可用，如果可用，则使用GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
```
- 检测 GPU 并把模型迁移过去

```python
    # 损失函数
    loss_func = nn.CrossEntropyLoss()
```
- 交叉熵损失函数，PyTorch 内部集成了 softmax

**为什么用交叉熵**：
- 专门为分类任务设计
- 内部自动做 softmax，数值稳定
- 公式：`Loss = -log(p_correct)`，惩罚"对正确类别不够自信"的情况

```python
    # 优化器，使用SGD,可换Adam
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        weight_decay=1e-3
    )
```
- `torch.optim.SGD(...)` — **随机梯度下降优化器**
- `model.parameters()` — 模型所有可学习参数
- `lr=0.01` — 学习率
- `weight_decay=1e-3` — L2 正则化系数（0.001）

**weight_decay（权重衰减）**：
- 在损失函数上额外加一项：`λ × Σ(w²)`（所有参数平方和的惩罚）
- 防止参数过大 → 防止过拟合
- 1e-3 = 0.001 是一个适中的值

**注释说"可换 Adam"**：
- Adam 是另一种优化器，自适应调节学习率，通常收敛更快
- 对于这个简单任务，SGD 已经足够好

```python
    # 训练
    train(model, loss_func, optimizer, checkpoints, epoch)
```
- 调用训练函数，开始 99 轮训练

---

## 训练流程全景图

```
数据准备阶段:
  mnist/train/ 下 60000 张 JPEG
      → 遍历，生成 [(路径, 标签), ...]
      → random.shuffle 打乱
      → 9:1 划分 → trains (54000) + vals (6000)
      → MnistData 包装 → DataLoader(bs=32)

每个 epoch:
  ┌─ model.train()
  ├─ 遍历 train_data:
  │    inputs, labels = batch
  │    outputs = model(inputs)        # 前向传播
  │    loss = CrossEntropyLoss(...)   # 计算损失
  │    optimizer.zero_grad()          # 清零梯度
  │    loss.backward()                # 反向传播
  │    optimizer.step()               # 更新参数
  │    累加 train_loss, train_acc
  │
  ├─ model.eval() + no_grad():
  │    遍历 val_data，只做前向传播
  │    累加 val_loss, val_acc
  │
  ├─ 计算并打印平均 loss/acc
  └─ 如果 val_acc > best_acc → 保存模型

训练结束后:
  保存最后一轮的模型 → checkpoints/last.pt
```

---

## 关键技术点

| 要点 | 说明 |
|---|---|
| **train/eval 模式切换** | 影响 BatchNorm 的行为：train 用 batch 统计，eval 用全局统计 |
| **zero_grad 必须调用** | 否则梯度累加导致训练崩溃 |
| **no_grad 节省资源** | 验证时不需要计算梯度，用 `no_grad` 包围可以省显存、加速 |
| **weight_decay** | L2 正则化，防止过拟合 |
| **torch.save(model)** | 保存整个模型，加载方便但文件大。生产环境一般用 `torch.save(model.state_dict())` |
| **train_data_size 作为分母** | 用于计算每个 epoch 的平均值，使得不同规模的数据集训练指标可比较 |
