#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2022/4/26 下午8:16
# @Author  : zhangyunfei
# @File    : CNN.py
# @Software: PyCharm
import torch
import torch.nn as nn
from torchsummary import summary

'''
    自定义建立一个3层的卷积神经网络
'''


# CNN分类网络
# 继承nn.Module，必须重定义init和forward
class CnnNet(nn.Module):
    def __init__(self, classes=10):
        # 调用父类的初始化
        super(CnnNet, self).__init__()
        # 分类数
        self.classes = classes
        # 第一层卷积，输入：bs*3*28*28 输出：bs*16*14*14
        # 顺序容器，把多个操作按顺序串联成一条"流水线"
        # 数据自动按顺序流经每一层，不用手动写
        self.conv1 = nn.Sequential(
            # bs = batch size
            # 卷积 输入：bs*3*28*28  输出：bs*16*28*28
            # stride：卷积核每次移动的像素个数
            # padding：在图片四周各加的0值像素圈数
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
            # 归一化
            nn.BatchNorm2d(16),
            # 激活函数，f(x) = max(0, x)
            # ReLU 引入非线性，可以学习复杂模式，计算简单，梯度不会容易饱和
            nn.ReLU(),
            # 最大池化：输入:bs*16*28*28  输出：bs*16*14*14
            # 在 2×2 的窗口中取最大值，窗口之间不重叠
            #减少计算量，特征变化小，保留重要特征
            nn.MaxPool2d(2)
        )
        # 第二层卷积，输入：bs*16*14*14 输出：bs*32*7*7
        self.conv2 = nn.Sequential(
            # 卷积 输入：bs*16*14*14  输出：bs*32*14*14
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            # 归一化
            nn.BatchNorm2d(32),
            # 激活函数
            nn.ReLU(),
            # 最大池化：输入:bs*16*14*14  输出：bs*32*7*7
            nn.MaxPool2d(2)
        )
        # 第三层卷积，输入：bs*32*7*7 输出：bs*64*3*3
        self.conv3 = nn.Sequential(
            # 卷积 输入：bs*32*7*7  输出：bs*64*3*3
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            # 归一化
            nn.BatchNorm2d(64),
            # 激活函数
            nn.ReLU(),
            # 最大池化：输入：bs*32*7*7 输出：bs*64*3*3
            nn.MaxPool2d(2)
        )
        # 自适应池化，将bs*64*3*3映射为bs*64*1*1
        # 自适应平均池化，取所有值的平均值压缩成1*1
        # 可以适应不同尺寸
        self.advpool = nn.AdaptiveAvgPool2d((1, 1))
        # 全连接层
        # 矩阵乘法+偏置将 64 -> classes(值为10)
        self.fc = nn.Linear(64, self.classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.advpool(x)
        # 需要将多维度的值展平为一维，送入linear中，但是需要保持batchsize的维度
        # 例如2*64*1*1 变成2*64
        # view(shape)改变张量维度视角、不改变数据
        # 参数-1表示自动计算出这个维度的大小
        # x.size(0) 是获取x的第0维大小
        # 即：(2,64,1,1)->(2,64)
        out = x.view(x.size(0), -1)
        # (bs,64)->(bs,10)
        out = self.fc(out)
        return out


if __name__ == '__main__':
    # 测试数据
    x = torch.rand((2, 3, 28, 28))
    cnn = CnnNet(classes=10)
    print(cnn)
    out = cnn(x)
    print(out)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cnn = cnn.to(device)
    # 网络模型的数据流程及参数信息
    summary(cnn, (3, 28, 28))
