from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class LossConfig:
    method: str
    dpo_beta: float = 0.01
    simpo_beta: float = 2.5
    simpo_gamma_beta_ratio: float = 0.1
    rdpo_lambda: float = 3.0
    rdpo_reward_temperature: float = 0.2
    rdpo_policy_temperature: float = 0.3
    reward_probe_learning_rate: float = 1e-4


def dpo_loss(
    pi_chosen_logps: torch.Tensor,
    pi_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    pi_logratios = pi_chosen_logps - pi_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = pi_logratios - ref_logratios
    losses = -F.logsigmoid(beta * logits)
    return losses, {
        "preference_accuracy": (logits > 0).float().mean(),
        "margin": logits.mean(),
        "chosen_reward": (beta * (pi_chosen_logps - ref_chosen_logps)).mean(),
        "rejected_reward": (beta * (pi_rejected_logps - ref_rejected_logps)).mean(),
    }


def simpo_loss(
    chosen_avg_logps: torch.Tensor,
    rejected_avg_logps: torch.Tensor,
    beta: float,
    gamma_beta_ratio: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    margin = chosen_avg_logps - rejected_avg_logps
    losses = -F.logsigmoid(beta * margin - gamma_beta_ratio)
    return losses, {
        "preference_accuracy": (margin > 0).float().mean(),
        "margin": margin.mean(),
        "chosen_reward": chosen_avg_logps.mean(),
        "rejected_reward": rejected_avg_logps.mean(),
    }


def reward_probe_loss(
    reward_chosen: torch.Tensor,
    reward_rejected: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    margin = reward_chosen - reward_rejected
    losses = -F.logsigmoid(margin)
    return losses, {
        "reward_pair_accuracy": (margin > 0).float().mean(),
        "reward_margin": margin.mean(),
        "chosen_reward": reward_chosen.mean(),
        "rejected_reward": reward_rejected.mean(),
    }


def rdpo_loss(
    chosen_avg_logps: torch.Tensor,
    rejected_avg_logps: torch.Tensor,
    reward_margins: torch.Tensor,
    cfg: LossConfig,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    policy_margin = chosen_avg_logps - rejected_avg_logps
    preference_losses = -F.logsigmoid(
        float(cfg.simpo_beta) * policy_margin - float(cfg.simpo_gamma_beta_ratio)
    )

    reward_temperature = max(float(cfg.rdpo_reward_temperature), 1e-8)
    policy_temperature = max(float(cfg.rdpo_policy_temperature), 1e-8)
    reward_margins = reward_margins.to(device=policy_margin.device, dtype=policy_margin.dtype)
    reward_targets = torch.sigmoid(reward_margins / reward_temperature)
    policy_logits = policy_margin / policy_temperature
    distill_losses = F.binary_cross_entropy_with_logits(
        policy_logits,
        reward_targets,
        reduction="none",
    )
    losses = preference_losses + float(cfg.rdpo_lambda) * distill_losses

    centered_policy = policy_margin - policy_margin.mean()
    centered_reward = reward_margins - reward_margins.mean()
    corr_denom = centered_policy.pow(2).mean().sqrt() * centered_reward.pow(2).mean().sqrt()
    margin_corr = (centered_policy * centered_reward).mean() / corr_denom.clamp_min(1e-8)

    return losses, {
        "preference_accuracy": (policy_margin > 0).float().mean(),
        "margin": policy_margin.mean(),
        "chosen_reward": chosen_avg_logps.mean(),
        "rejected_reward": rejected_avg_logps.mean(),
        "preference_loss": preference_losses.mean(),
        "distill_loss": distill_losses.mean(),
        "rdpo_loss": losses.mean(),
        "probe_margin_mean": reward_margins.mean(),
        "probe_target_mean": reward_targets.mean(),
        "policy_probe_margin_corr": margin_corr,
        "probe_pair_accuracy": (reward_margins > 0).float().mean(),
    }


def compute_preference_loss(
    cfg: LossConfig,
    pi_chosen_sum: torch.Tensor,
    pi_rejected_sum: torch.Tensor,
    pi_chosen_avg: torch.Tensor,
    pi_rejected_avg: torch.Tensor,
    ref_chosen_sum: Optional[torch.Tensor] = None,
    ref_rejected_sum: Optional[torch.Tensor] = None,
    reward_chosen: Optional[torch.Tensor] = None,
    reward_rejected: Optional[torch.Tensor] = None,
    reward_margins: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    method = cfg.method.lower()
    if method == "dpo":
        if ref_chosen_sum is None or ref_rejected_sum is None:
            raise ValueError("DPO requires reference log probabilities.")
        return dpo_loss(
            pi_chosen_logps=pi_chosen_sum,
            pi_rejected_logps=pi_rejected_sum,
            ref_chosen_logps=ref_chosen_sum,
            ref_rejected_logps=ref_rejected_sum,
            beta=cfg.dpo_beta,
        )
    if method == "simpo":
        return simpo_loss(
            chosen_avg_logps=pi_chosen_avg,
            rejected_avg_logps=pi_rejected_avg,
            beta=cfg.simpo_beta,
            gamma_beta_ratio=cfg.simpo_gamma_beta_ratio,
        )
    if method == "rdpo":
        if reward_margins is None:
            raise ValueError("RDPO requires reward-probe margins in score_gap.")
        return rdpo_loss(
            chosen_avg_logps=pi_chosen_avg,
            rejected_avg_logps=pi_rejected_avg,
            reward_margins=reward_margins,
            cfg=cfg,
        )
    if method == "reward_probe":
        if reward_chosen is None or reward_rejected is None:
            raise ValueError("reward_probe requires reward-head outputs.")
        return reward_probe_loss(reward_chosen, reward_rejected)
    raise ValueError(f"Unsupported method: {cfg.method}")
