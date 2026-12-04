# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn #
import torch.utils.checkpoint as cp
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
import torch.nn.functional as F
from mmrazor.registry import MODELS
from .base import BaseOP


try:
    from mmcls.models.utils import channel_shuffle
except ImportError:
    from mmrazor.utils import get_placeholder
    channel_shuffle = get_placeholder('mmcls')

@MODELS.register_module()
class Bottleneck_Block(BaseOP):
    def __init__(self, kernel_size, conv_cfg=None,
                 norm_cfg=dict(type='BN'), act_cfg=dict(type='SiLU'),
                 with_cp=False, **kwargs):
        super(Bottleneck_Block, self).__init__(**kwargs)
        self.kernel_size = kernel_size
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.with_cp = with_cp

        branch_features = self.out_channels // 4

        if self.stride > 1:
            # stride>1
            self.branch1 = nn.Sequential(
                ConvModule(self.in_channels, branch_features, 1, 1, 0,
                           conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg),
                ConvModule(branch_features, branch_features, self.kernel_size, self.stride,
                           self.kernel_size // 2, conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg),
                ConvModule(branch_features, self.out_channels, 1, 1, 0,
                           conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=None),
            )
            self.branch3 = nn.Sequential(
                ConvModule(self.in_channels, self.out_channels, 1, 2, 0,
                           conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=None),
            )
            # branch2/4
            self.branch2 = None
            self.branch4 = None
        else:
            self.branch2 = nn.Sequential(
                ConvModule(self.in_channels, branch_features, 1, 1, 0,
                           conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg),
                ConvModule(branch_features, branch_features, self.kernel_size, self.stride,
                           self.kernel_size // 2, conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg),
                ConvModule(branch_features, self.out_channels, 1, 1, 0,
                           conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=None),
            )
            # branch1/3
            self.branch1 = None
            self.branch3 = None

    def forward(self, x):
        def _inner_forward(x):
            if self.stride > 1:
                out = self.branch1(x) + self.branch3(x)
            else:
                out = self.branch2(x) + x
            return F.silu(out)

        if self.with_cp and x.requires_grad:
            return cp.checkpoint(_inner_forward, x)
        return _inner_forward(x)
