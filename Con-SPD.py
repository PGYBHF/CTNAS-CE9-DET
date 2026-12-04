# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
import torch.nn.functional as F
from mmrazor.registry import MODELS
from .base import BaseOP

class SpaceToDepth(nn.Module):
    def forward(self, x):
        return torch.cat([
            x[..., ::2, ::2],
            x[..., 1::2, ::2],
            x[..., ::2, 1::2],
            x[..., 1::2, 1::2]
        ], dim=1)

@MODELS.register_module()
class ConvSPD(BaseOP):
    def __init__(self,
                 kernel_size,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='SiLU'),
                 with_cp=False,
                 **kwargs):
        super(ConvSPD, self).__init__(**kwargs)

        self.kernel_size = kernel_size
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.with_cp = with_cp

        # Set the intermediate feature size (the bottleneck part of the block)
        self.branch_features = self.out_channels // 4
        self.branch_features1 = self.out_channels // 2

        if self.stride > 1:
            # Main branch - contains the actual convolutions
            # Conv-SPD
            self.branch1 = nn.Sequential(
                ConvModule(self.in_channels, self.branch_features, self.kernel_size, 1,
                           self.kernel_size // 2, conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg),
                SpaceToDepth(),
            )

        else:
            # When stride = 1, no downsampling needed for shortcut
            self.branch2 = nn.Sequential(
                ConvModule(self.in_channels, self.branch_features, 1, 1, 0,
                           conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg),
                ConvModule(self.branch_features, self.branch_features, self.kernel_size, self.stride,
                           self.kernel_size // 2, conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg),
                ConvModule(self.branch_features, self.out_channels, 1, 1, 0,
                           conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=None),
            )


            # No need for branch1/3
            self.branch1 = None

            # No downsampling needed for stride = 1, identity stays the same
            self.shortcut = nn.Identity()  # Keeps the input as is

    def forward(self, x):
        def _inner_forward(x):
            if self.stride > 1:
                # If stride > 1, use branch1 and branch3, perform downsampling on the shortcut
                out = self.branch1(x)
            else:
                # If stride = 1, no downsampling needed for shortcut
                out = self.branch2(x) + self.shortcut(x)
                F.silu(out)
            return out

        if self.with_cp and x.requires_grad:
            return cp.checkpoint(_inner_forward, x)
        return _inner_forward(x)
