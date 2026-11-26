"""Binary open/close target mapper for Robotiq 2F-85 tendon actuator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


class BinaryGripperMapper:
    """Maps scalar policy command in [-1, 1] to Robotiq 2F-85 ctrl [0=open, 255=closed]."""

    def __init__(
        self,
        open_ctrl: float = 0.0,
        close_ctrl: float = 255.0,
        threshold: float = 0.0,
    ) -> None:
        self.open_ctrl = float(open_ctrl)
        self.close_ctrl = float(close_ctrl)
        self.threshold = float(threshold)

    def map_command(self, cmd: float) -> float:
        return self.close_ctrl if cmd > self.threshold else self.open_ctrl


@dataclass(kw_only=True)
class BinaryGripperActionCfg(ActionTermCfg):
    """Configuration for binary 2F-85 tendon target ``ActionTerm`` in ``mjlab``."""

    entity_name: str = "robot"
    actuator_names: tuple[str, ...] = (".*split",)
    open_ctrl: float = 0.0
    close_ctrl: float = 255.0
    threshold: float = 0.0

    def build(self, env: ManagerBasedRlEnv) -> BinaryGripperAction:
        return BinaryGripperAction(self, env)


class BinaryGripperAction(ActionTerm):
    """Maps 1D policy command (> threshold -> 255, <= threshold -> 0) to 2F-85 tendon."""

    cfg: BinaryGripperActionCfg
    _entity: Entity

    def __init__(self, cfg: BinaryGripperActionCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg=cfg, env=env)
        tendon_ids, _ = self._entity.find_tendons(cfg.actuator_names[0])
        self._tendon_ids = torch.tensor(tendon_ids, device=self.device, dtype=torch.long)
        self._raw_actions = torch.zeros(self.num_envs, 1, device=self.device)
        self._target = torch.zeros(self.num_envs, 1, device=self.device)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions.clamp(-1.0, 1.0)
        closed = self._raw_actions > self.cfg.threshold
        self._target[:] = torch.where(
            closed,
            torch.full_like(self._raw_actions, self.cfg.close_ctrl),
            torch.full_like(self._raw_actions, self.cfg.open_ctrl),
        )

    def apply_actions(self) -> None:
        self._entity.set_tendon_len_target(self._target, tendon_ids=self._tendon_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self._target[env_ids] = self.cfg.open_ctrl
