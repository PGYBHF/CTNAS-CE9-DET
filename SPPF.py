# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmrazor.registry import MODELS
from .base import BaseOP

class SpaceToDepth(nn.Module):
    def forward(self, x):
        return torch.cat([
            x[..., ::2, ::2],
            x[..., 1::2, ::2],
            x[..., ::2, 1::2],
            x[..., 1::2, 1::2]
        ], dim=1

@MODELS.register_module()
class SPPF_Block(BaseOP):
    """
    SPPF (Spatial Pyramid Pooling - Fast) module refactored in the style of Bottleneck_Block_v1.

    Structure:
        x → cv1 (1x1) → [→ pool1 → pool2 → pool3] → concat → cv2 (1x1) → out
    """

    def __init__(self,
                 kernel_size,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='SiLU'),
                 with_cp=False,
                 **kwargs):
        super(SPPF_Block, self).__init__(**kwargs)

        self.kernel_size = kernel_size
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.with_cp = with_cp

        # Hidden channels: c1 // 2 (YOLO standard)
        self.c_ = self.in_channels // 2

        # Set the intermediate feature size (the bottleneck part of the block)
        self.branch_features = self.out_channels // 4

        if self.stride > 1:
            self.branch1 = nn.Sequential(
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),  #
                ConvModule(
                    in_channels=self.in_channels,
                    out_channels=self.out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg  # 例如 SiLU
                )
            )

        else:
            # cv1: reduce channels to c_
            self.cv1 = ConvModule(
                self.in_channels,
                self.c_,
                kernel_size=1,
                stride=1,
                padding=0,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg  #
            )

            # cv2: fuse 4×c_ → out_channels
            self.cv2 = ConvModule(
                self.c_ * 4,
                self.out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg  #
            )

            # MaxPool (same as original: stride=1, padding=k//2)
            self.m = nn.MaxPool2d(
                kernel_size=self.kernel_size,
                stride=1,
                padding=self.kernel_size // 2
            )

    def forward(self, x):
        def _inner_forward(x):
            if self.stride > 1:
                # If stride > 1, use branch1 and branch3, perform downsampling on the shortcut
                out = self.branch1(x)
            else:
                y = self.cv1(x)
                # Apply pooling 3 times sequentially (each on previous output)
                y1 = self.m(y)
                y2 = self.m(y1)
                y3 = self.m(y2)
                # Concat original + 3 pools
                out = self.cv2(torch.cat([y, y1, y2, y3], dim=1))
            return out

        if self.with_cp and x.requires_grad:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(_inner_forward, x)
        else:
            return _inner_forward(x)