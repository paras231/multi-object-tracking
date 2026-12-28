"""OSNet x0.25, trimmed to what inference needs.

Adapted from https://github.com/KaiyangZhou/deep-person-reid (MIT, see
LICENSE-osnet). Attribute names must stay as they are to match the weights.
Paper: Zhou et al., Omni-Scale Feature Learning for Person Re-Identification.
"""

import torch
from torch import nn


class ConvLayer(nn.Module):
    """conv + batch norm + optional relu"""

    def __init__(self, c_in, c_out, kernel, stride=1, padding=0, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU() if relu else nn.Identity()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class LightConv3x3(nn.Module):
    """Pointwise followed by depthwise convolution."""

    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 1, bias=False)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False, groups=c)
        self.bn = nn.BatchNorm2d(c)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv2(self.conv1(x))))


class ChannelGate(nn.Module):
    """Learned per-channel weights used to fuse the different scales."""

    def __init__(self, c, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c // reduction, 1)
        self.fc2 = nn.Conv2d(c // reduction, c, 1)

    def forward(self, x):
        w = x.mean(dim=(2, 3), keepdim=True)
        return x * torch.sigmoid(self.fc2(torch.relu(self.fc1(w))))


class OSBlock(nn.Module):
    """Four parallel streams with growing receptive fields, fused by a gate."""

    def __init__(self, c_in, c_out):
        super().__init__()
        c = c_out // 4
        self.conv1 = ConvLayer(c_in, c, 1)
        self.conv2a = LightConv3x3(c)
        self.conv2b = nn.Sequential(*[LightConv3x3(c) for _ in range(2)])
        self.conv2c = nn.Sequential(*[LightConv3x3(c) for _ in range(3)])
        self.conv2d = nn.Sequential(*[LightConv3x3(c) for _ in range(4)])
        self.gate = ChannelGate(c)
        self.conv3 = ConvLayer(c, c_out, 1, relu=False)
        self.downsample = ConvLayer(c_in, c_out, 1, relu=False) if c_in != c_out else None

    def forward(self, x):
        y = self.conv1(x)
        y = sum(self.gate(s(y)) for s in (self.conv2a, self.conv2b, self.conv2c, self.conv2d))
        identity = x if self.downsample is None else self.downsample(x)
        return torch.relu(self.conv3(y) + identity)


def _stage(c_in, c_out, shrink):
    layers = [OSBlock(c_in, c_out), OSBlock(c_out, c_out)]
    if shrink:
        layers.append(nn.Sequential(ConvLayer(c_out, c_out, 1), nn.AvgPool2d(2)))
    return nn.Sequential(*layers)


class OSNetX025(nn.Module):
    """(N, 3, 256, 128) normalized RGB -> (N, 512) embeddings."""

    def __init__(self):
        super().__init__()
        self.conv1 = ConvLayer(3, 16, 7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = _stage(16, 64, shrink=True)
        self.conv3 = _stage(64, 96, shrink=True)
        self.conv4 = _stage(96, 128, shrink=False)
        self.conv5 = ConvLayer(128, 128, 1)
        self.fc = nn.Sequential(nn.Linear(128, 512), nn.BatchNorm1d(512), nn.ReLU())

    def forward(self, x):
        x = self.conv2(self.maxpool(self.conv1(x)))
        x = self.conv5(self.conv4(self.conv3(x)))
        return self.fc(x.mean(dim=(2, 3)))
