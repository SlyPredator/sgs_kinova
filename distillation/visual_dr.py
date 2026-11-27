"""GPU-batched OmniReset-style visual domain randomization for RGB DAgger."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VisualDomainRandomizer(nn.Module):
    """Applies randomized brightness, contrast, color tint, spatial shift/crop
    (camera pose jitter), and Gaussian sensor noise to ``(B, 3, H, W)`` RGB tensors.
    """

    def __init__(
        self,
        brightness: float = 0.25,
        contrast: float = 0.25,
        color_jitter: float = 0.15,
        max_shift_frac: float = 0.06,
        noise_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.brightness = brightness
        self.contrast = contrast
        self.color_jitter = color_jitter
        self.max_shift_frac = max_shift_frac
        self.noise_std = noise_std

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """Augment ``(B, 3, H, W)`` float tensor in ``[0, 1]``."""
        b, c, h, w = img.shape
        device = img.device

        # 1. Spatial affine jitter (camera pose / crop jitter)
        scale = torch.empty((b, 1), device=device).uniform_(
            1.0 - self.max_shift_frac, 1.0 + self.max_shift_frac
        )
        tx = torch.empty((b, 1), device=device).uniform_(-self.max_shift_frac, self.max_shift_frac)
        ty = torch.empty((b, 1), device=device).uniform_(-self.max_shift_frac, self.max_shift_frac)
        theta = torch.zeros((b, 2, 3), device=device, dtype=img.dtype)
        theta[:, 0, 0] = scale.squeeze(-1)
        theta[:, 1, 1] = scale.squeeze(-1)
        theta[:, 0, 2] = tx.squeeze(-1)
        theta[:, 1, 2] = ty.squeeze(-1)
        grid = F.affine_grid(theta, size=(b, c, h, w), align_corners=False)
        out = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)

        # 2. Contrast + brightness + per-channel tint
        c_gain = torch.empty((b, 1, 1, 1), device=device).uniform_(
            1.0 - self.contrast, 1.0 + self.contrast
        )
        b_shift = torch.empty((b, 1, 1, 1), device=device).uniform_(
            -self.brightness, self.brightness
        )
        ch_gain = torch.empty((b, 3, 1, 1), device=device).uniform_(
            1.0 - self.color_jitter, 1.0 + self.color_jitter
        )
        mean = out.mean(dim=(2, 3), keepdim=True)
        out = (out - mean) * c_gain + mean + b_shift
        out = out * ch_gain

        # 3. Sensor noise
        if self.noise_std > 0.0:
            out = out + torch.randn_like(out) * self.noise_std

        return out.clamp(0.0, 1.0)
