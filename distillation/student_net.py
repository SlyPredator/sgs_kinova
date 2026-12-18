"""Dual ResNet-18 (third-person + wrist RGB) + proprioception MLP student policy."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def _make_resnet18_encoder(pretrained: bool = False) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    net = resnet18(weights=weights)
    net.fc = nn.Identity()  # 512-dim feature vector
    return net


class DualRGBStudent(nn.Module):
    """Dual ResNet-18 student predicting 7D relative Cartesian OSC + gripper actions."""

    def __init__(
        self,
        proprio_dim: int = 27,
        action_dim: int = 7,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.side_encoder = _make_resnet18_encoder(pretrained=pretrained)
        self.wrist_encoder = _make_resnet18_encoder(pretrained=pretrained)

        self.proprio_mlp = nn.Sequential(
            nn.Linear(proprio_dim, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
        )

        self.head = nn.Sequential(
            nn.Linear(512 + 512 + 128, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, action_dim),
            nn.Tanh(),
        )

        # ImageNet normalization buffers
        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    def _norm(self, img: torch.Tensor) -> torch.Tensor:
        return (img - self.img_mean) / self.img_std

    def forward(
        self,
        side_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            side_rgb: ``(B, 3, H, W)`` float tensor in ``[0, 1]``.
            wrist_rgb: ``(B, 3, H, W)`` float tensor in ``[0, 1]``.
            proprio: ``(B, 26)`` tensor ``[arm_sin_cos (12), ee_pose (7), prev_action (7)]``.
        """
        f_side = self.side_encoder(self._norm(side_rgb))
        f_wrist = self.wrist_encoder(self._norm(wrist_rgb))
        f_prop = self.proprio_mlp(proprio)
        return self.head(torch.cat([f_side, f_wrist, f_prop], dim=-1))
