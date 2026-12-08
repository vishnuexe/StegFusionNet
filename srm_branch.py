"""
srm_branch.py

Learnable SRM (Spatial Rich Model) front-end as a parallel branch for the
patch-based steganalysis models. Takes raw image patches, applies a 30-kernel
SRM convolution (SRM-initialized, trainable), a Truncated Linear Unit (TLU),
BatchNorm, and spatial pooling, producing a compact per-patch feature vector
that is concatenated with the existing handcrafted + mixer features.

Input  : raw patches [N, 1, P, P] in pixel range [0, 255]
Output : [N, 30 * out_pool^2]  (default 30 * 4*4 = 480)
"""

import numpy as np
import torch
import torch.nn as nn

SRM_KERNELS_NPY = str(__import__('pathlib').Path(__file__).resolve().parent / 'SRM_Kernels.npy')  # (30,1,5,5)


class LearnableSRM(nn.Module):
    def __init__(self, tlu_threshold: float = 3.0, out_pool: int = 4,
                 trainable: bool = True, kernels_path: str = SRM_KERNELS_NPY,
                 init: str = 'srm'):
        super().__init__()
        w = np.load(kernels_path).astype(np.float32)   # (30, 1, 5, 5)
        self.n_kernels = w.shape[0]
        self.init = init
        self.conv = nn.Conv2d(1, self.n_kernels, kernel_size=5, padding=2, bias=False)
        if init == 'srm':
            with torch.no_grad():
                self.conv.weight.copy_(torch.from_numpy(w))
        elif init == 'random':
            nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        else:
            raise ValueError(f'unknown init {init}')
        self.conv.weight.requires_grad_(trainable)

        self.tlu_threshold = tlu_threshold
        self.bn = nn.BatchNorm2d(self.n_kernels)
        self.pool = nn.AdaptiveAvgPool2d(out_pool)
        self.out_dim = self.n_kernels * out_pool * out_pool

    def set_trainable(self, flag: bool):
        self.conv.weight.requires_grad_(flag)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 1, P, P], pixel range [0,255]
        x = self.conv(x)
        x = torch.clamp(x, -self.tlu_threshold, self.tlu_threshold)   # TLU
        x = self.bn(x)
        x = self.pool(x)                                              # [N, 30, op, op]
        return x.flatten(1)                                          # [N, out_dim]
