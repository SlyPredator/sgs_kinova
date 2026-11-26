"""GPU-tensorized Beta-kernel Success Guided Sampling (SGS) sampler."""

from __future__ import annotations

from pathlib import Path

import torch


class SGSSampler:
    """Maintains a circular buffer of H=100 outcomes per reset state and updates
    sampling probabilities using the SGS Beta-kernel formulation.
    """

    def __init__(
        self,
        buffer_path: str | Path,
        device: str | torch.device = "cuda",
        history_len: int = 100,
        target_rate: float = 0.5,
        kappa: float = 1.0,
        eps: float = 1e-4,
        temperature: float = 2.0,
    ) -> None:
        self.device = torch.device(device)
        self.H = int(history_len)
        self.t = float(target_rate)
        self.kappa = float(kappa)
        self.eps = float(eps)
        self.T = max(float(temperature), 1.0)

        data = torch.load(buffer_path, map_location=self.device, weights_only=False)
        self.qpos: torch.Tensor = data["qpos"].to(self.device, dtype=torch.float32)
        self.qvel: torch.Tensor = data["qvel"].to(self.device, dtype=torch.float32)
        self.obj_pose: torch.Tensor = data["obj_pose"].to(self.device, dtype=torch.float32)
        self.strategy_id: torch.Tensor = data["strategy_id"].to(self.device, dtype=torch.long)

        self.num_configs = self.qpos.shape[0]
        self.history = torch.zeros((self.num_configs, self.H), dtype=torch.bool, device=self.device)
        self.counts = torch.zeros((self.num_configs,), dtype=torch.int32, device=self.device)
        self.head = torch.zeros((self.num_configs,), dtype=torch.long, device=self.device)

        # Prior success rate starts at 0.5 before any observations, giving uniform probs.
        self.success_rates = torch.full((self.num_configs,), 0.5, dtype=torch.float32, device=self.device)
        self.probs = torch.full(
            (self.num_configs,), 1.0 / self.num_configs, dtype=torch.float32, device=self.device
        )

    @torch.no_grad()
    def sample(self, num_samples: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample ``num_samples`` initial states according to current SGS probabilities."""
        idx = torch.multinomial(self.probs, num_samples, replacement=True)
        return idx, self.qpos[idx], self.qvel[idx]

    @torch.no_grad()
    def update(self, config_ids: torch.Tensor, successes: torch.Tensor) -> None:
        """Record episode outcomes for ``config_ids`` and recompute SGS probabilities."""
        if config_ids.numel() == 0:
            return
        ids = config_ids.to(self.device, dtype=torch.long)
        succ = successes.to(self.device, dtype=torch.bool)

        uniq_ids = torch.unique(ids)
        if uniq_ids.numel() == ids.numel():
            ptr = self.head[ids]
            self.history[ids, ptr] = succ
            self.head[ids] = (ptr + 1) % self.H
            self.counts[ids] = torch.clamp(self.counts[ids] + 1, max=self.H)
        else:
            for cid, s_val in zip(ids.tolist(), succ.tolist()):
                ptr = int(self.head[cid].item())
                self.history[cid, ptr] = bool(s_val)
                self.head[cid] = (ptr + 1) % self.H
                if self.counts[cid] < self.H:
                    self.counts[cid] += 1

        # Compute empirical success rate p_i over observed window (default 0.5 if count == 0)
        c = self.counts[uniq_ids].float()
        s = self.history[uniq_ids].float().sum(dim=-1)
        p_i = torch.where(c > 0, s / torch.clamp(c, min=1.0), torch.full_like(c, 0.5))
        self.success_rates[uniq_ids] = p_i

        # Recompute Beta-kernel sampling probabilities across all configurations
        p = self.success_rates
        w = torch.pow(p + self.eps, self.kappa * self.t) * torch.pow(
            1.0 - p + self.eps, self.kappa * (1.0 - self.t)
        )
        w_tilde = torch.clamp(w, min=self.eps)
        logits = torch.log(w_tilde + self.eps) / self.T
        self.probs = torch.softmax(logits, dim=0)
