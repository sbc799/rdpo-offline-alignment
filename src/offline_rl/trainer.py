from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Tuple

import torch
from transformers import Trainer

from offline_rl.data import IGNORE_INDEX
from offline_rl.losses import LossConfig, compute_preference_loss


def sequence_logps(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    loss_mask = shifted_labels.ne(IGNORE_INDEX)
    safe_labels = shifted_labels.masked_fill(~loss_mask, 0)
    token_logps = torch.log_softmax(logits, dim=-1).gather(
        dim=-1,
        index=safe_labels.unsqueeze(-1),
    ).squeeze(-1)
    token_logps = token_logps * loss_mask
    lengths = loss_mask.sum(dim=-1).clamp_min(1)
    sum_logps = token_logps.sum(dim=-1)
    avg_logps = sum_logps / lengths
    return sum_logps, avg_logps, lengths


def masked_mean_pool(hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


def module_param_dtype(module: torch.nn.Module) -> torch.dtype:
    return next(module.parameters()).dtype


@contextmanager
def disable_adapters(model: Any):
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
        return
    if hasattr(model, "disable_adapter_layers") and hasattr(model, "enable_adapter_layers"):
        model.disable_adapter_layers()
        try:
            yield
        finally:
            model.enable_adapter_layers()
        return
    if hasattr(model, "base_model") and hasattr(model.base_model, "disable_adapter_layers"):
        model.base_model.disable_adapter_layers()
        try:
            yield
        finally:
            model.base_model.enable_adapter_layers()
        return
    yield


class PreferenceTrainer(Trainer):
    def __init__(self, *args: Any, loss_config: LossConfig, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.loss_config = loss_config

    def create_optimizer(self):  # type: ignore[no-untyped-def]
        if self.optimizer is not None or self.loss_config.method.lower() != "reward_probe":
            return super().create_optimizer()

        head_params = [param for param in self.model.reward_head.parameters() if param.requires_grad]
        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args, self.model)
        optimizer_kwargs = dict(optimizer_kwargs)
        optimizer_kwargs.pop("lr", None)
        self.optimizer = optimizer_cls(
            [{"params": head_params, "lr": float(self.loss_config.reward_probe_learning_rate), "weight_decay": 0.0}],
            **optimizer_kwargs,
        )
        return self.optimizer

    def _concatenated_forward(
        self,
        model: Any,
        inputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids = torch.cat([inputs["chosen_input_ids"], inputs["rejected_input_ids"]], dim=0)
        attention_mask = torch.cat(
            [inputs["chosen_attention_mask"], inputs["rejected_attention_mask"]],
            dim=0,
        )
        labels = torch.cat([inputs["chosen_labels"], inputs["rejected_labels"]], dim=0)
        sum_logps, avg_logps, lengths = sequence_logps(model, input_ids, attention_mask, labels)
        batch_size = inputs["chosen_input_ids"].shape[0]
        return (
            sum_logps[:batch_size],
            sum_logps[batch_size:],
            avg_logps[:batch_size],
            avg_logps[batch_size:],
            lengths[:batch_size],
            lengths[batch_size:],
        )

    def _concatenated_forward_with_reward_head(
        self,
        model: Any,
        inputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids = torch.cat([inputs["chosen_input_ids"], inputs["rejected_input_ids"]], dim=0)
        attention_mask = torch.cat(
            [inputs["chosen_attention_mask"], inputs["rejected_attention_mask"]],
            dim=0,
        )
        labels = torch.cat([inputs["chosen_labels"], inputs["rejected_labels"]], dim=0)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        if outputs.hidden_states is None:
            raise ValueError("reward_probe requires hidden states.")

        hidden_states = outputs.hidden_states[-1]
        token_mask = attention_mask.bool()
        response_mask = token_mask & labels.ne(IGNORE_INDEX)
        batch_size = inputs["chosen_input_ids"].shape[0]

        reward_head = getattr(model, "reward_head", None)
        if reward_head is None:
            raise ValueError("reward_probe requires model.reward_head.")
        reward_dtype = module_param_dtype(reward_head)
        chosen_response_repr = masked_mean_pool(hidden_states[:batch_size], response_mask[:batch_size])
        rejected_response_repr = masked_mean_pool(hidden_states[batch_size:], response_mask[batch_size:])
        reward_chosen = reward_head(chosen_response_repr.to(dtype=reward_dtype)).squeeze(-1)
        reward_rejected = reward_head(rejected_response_repr.to(dtype=reward_dtype)).squeeze(-1)
        chosen_lengths = response_mask[:batch_size].sum(dim=-1).clamp_min(1)
        rejected_lengths = response_mask[batch_size:].sum(dim=-1).clamp_min(1)
        return chosen_lengths, rejected_lengths, reward_chosen, reward_rejected

    def batch_loss_and_metrics(
        self,
        model: Any,
        inputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        method = self.loss_config.method.lower()
        ref_chosen_sum = None
        ref_rejected_sum = None
        reward_chosen = None
        reward_rejected = None

        if method == "reward_probe":
            chosen_lengths, rejected_lengths, reward_chosen, reward_rejected = self._concatenated_forward_with_reward_head(
                model,
                inputs,
            )
            zeros = reward_chosen.new_zeros(reward_chosen.shape)
            pi_chosen_sum = zeros
            pi_rejected_sum = zeros
            pi_chosen_avg = zeros
            pi_rejected_avg = zeros
        else:
            (
                pi_chosen_sum,
                pi_rejected_sum,
                pi_chosen_avg,
                pi_rejected_avg,
                chosen_lengths,
                rejected_lengths,
            ) = self._concatenated_forward(model, inputs)

        if method == "dpo":
            with torch.no_grad(), disable_adapters(model):
                (
                    ref_chosen_sum,
                    ref_rejected_sum,
                    _,
                    _,
                    _,
                    _,
                ) = self._concatenated_forward(model, inputs)

        score_gaps = inputs.get("score_gaps")
        losses, metrics = compute_preference_loss(
            cfg=self.loss_config,
            pi_chosen_sum=pi_chosen_sum,
            pi_rejected_sum=pi_rejected_sum,
            pi_chosen_avg=pi_chosen_avg,
            pi_rejected_avg=pi_rejected_avg,
            ref_chosen_sum=ref_chosen_sum,
            ref_rejected_sum=ref_rejected_sum,
            reward_chosen=reward_chosen,
            reward_rejected=reward_rejected,
            reward_margins=score_gaps,
        )
        metrics["chosen_length"] = chosen_lengths.float().mean()
        metrics["rejected_length"] = rejected_lengths.float().mean()
        return losses.mean(), metrics

    def compute_loss(
        self,
        model: Any,
        inputs: Dict[str, torch.Tensor],
        return_outputs: bool = False,
        **_: Any,
    ) -> Any:
        loss, metrics = self.batch_loss_and_metrics(model, inputs)
        if self.state.global_step % max(self.args.logging_steps, 1) == 0:
            detached = {f"pref/{k}": v.detach().float().mean().item() for k, v in metrics.items()}
            self.log(detached)
        if return_outputs:
            return loss, metrics
        return loss
