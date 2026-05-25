from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import torch


IGNORE_INDEX = -100


def _is_message_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) > 0
        and isinstance(value[0], Mapping)
        and "role" in value[0]
        and "content" in value[0]
    )


def _as_user_message(prompt: Any) -> List[Dict[str, str]]:
    if _is_message_list(prompt):
        return [{"role": str(m["role"]), "content": str(m["content"])} for m in prompt]
    return [{"role": "user", "content": str(prompt)}]


def _response_text(value: Any) -> str:
    if _is_message_list(value):
        last = value[-1]
        return str(last.get("content", ""))
    return str(value)


def _apply_chat_template(tokenizer: Any, messages: List[Dict[str, str]], add_generation_prompt: bool) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    text = ""
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        text += f"{role}: {content}\n"
    if add_generation_prompt:
        text += "assistant: "
    return text


def build_prompt_and_full_text(
    example: Mapping[str, Any],
    tokenizer: Any,
    response_key: str,
) -> Tuple[str, str]:
    """Return prompt text and full prompt+response text for one preference side."""

    response_value = example[response_key]

    if _is_message_list(response_value):
        messages = [{"role": str(m["role"]), "content": str(m["content"])} for m in response_value]
        if messages[-1]["role"] == "assistant":
            prompt_messages = messages[:-1]
        else:
            prompt_messages = messages
        prompt_text = _apply_chat_template(tokenizer, prompt_messages, add_generation_prompt=True)
        full_text = _apply_chat_template(tokenizer, messages, add_generation_prompt=False)
        return prompt_text, full_text

    prompt_value = example.get("prompt", example.get("instruction", ""))
    prompt_messages = _as_user_message(prompt_value)
    response_text = _response_text(response_value)
    full_messages = prompt_messages + [{"role": "assistant", "content": response_text}]
    prompt_text = _apply_chat_template(tokenizer, prompt_messages, add_generation_prompt=True)
    full_text = _apply_chat_template(tokenizer, full_messages, add_generation_prompt=False)
    return prompt_text, full_text


def encode_prompt_full(
    tokenizer: Any,
    prompt_text: str,
    full_text: str,
    max_length: int,
    max_prompt_length: int,
) -> Dict[str, List[int]]:
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    full_ids = tokenizer(full_text, add_special_tokens=False).input_ids

    prompt_len = min(len(prompt_ids), len(full_ids))
    prompt_ids = full_ids[:prompt_len]
    response_ids = full_ids[prompt_len:]

    if len(prompt_ids) > max_prompt_length:
        prompt_ids = prompt_ids[-max_prompt_length:]

    response_budget = max(max_length - len(prompt_ids), 1)
    response_ids = response_ids[:response_budget]

    input_ids = prompt_ids + response_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + response_ids

    if len(input_ids) == 0:
        eos_id = tokenizer.eos_token_id
        input_ids = [eos_id]
        labels = [eos_id]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def tokenize_preference_example(
    example: Mapping[str, Any],
    tokenizer: Any,
    max_length: int,
    max_prompt_length: int,
) -> Dict[str, Any]:
    chosen_prompt, chosen_full = build_prompt_and_full_text(example, tokenizer, "chosen")
    rejected_prompt, rejected_full = build_prompt_and_full_text(example, tokenizer, "rejected")
    chosen = encode_prompt_full(tokenizer, chosen_prompt, chosen_full, max_length, max_prompt_length)
    rejected = encode_prompt_full(tokenizer, rejected_prompt, rejected_full, max_length, max_prompt_length)
    tokenized: Dict[str, Any] = {
        "chosen_input_ids": chosen["input_ids"],
        "chosen_attention_mask": chosen["attention_mask"],
        "chosen_labels": chosen["labels"],
        "rejected_input_ids": rejected["input_ids"],
        "rejected_attention_mask": rejected["attention_mask"],
        "rejected_labels": rejected["labels"],
    }
    for key in ("pair_weight", "score_gap"):
        if key in example:
            tokenized[key] = float(example[key])
    return tokenized


def tokenize_weighted_response_example(
    example: Mapping[str, Any],
    tokenizer: Any,
    max_length: int,
    max_prompt_length: int,
) -> Dict[str, Any]:
    prompt_text, full_text = build_prompt_and_full_text(example, tokenizer, "response")
    encoded = encode_prompt_full(tokenizer, prompt_text, full_text, max_length, max_prompt_length)
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": encoded["labels"],
        "weight": float(example["weight"]),
        "score": float(example["score"]),
        "value": float(example["value"]),
        "advantage": float(example["advantage"]),
    }


@dataclass
class PreferenceDataCollator:
    pad_token_id: int
    label_pad_token_id: int = IGNORE_INDEX

    def __call__(self, features: List[Mapping[str, Any]]) -> Dict[str, torch.Tensor]:
        if "chosen_input_ids" not in features[0]:
            ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
            masks = [torch.tensor(f["attention_mask"], dtype=torch.long) for f in features]
            labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
            max_len = max(tensor.size(0) for tensor in ids)
            return {
                "input_ids": self._pad(ids, self.pad_token_id, max_len),
                "attention_mask": self._pad(masks, 0, max_len),
                "labels": self._pad(labels, self.label_pad_token_id, max_len),
                "weights": torch.tensor([float(f["weight"]) for f in features], dtype=torch.float32),
                "scores": torch.tensor([float(f["score"]) for f in features], dtype=torch.float32),
                "values": torch.tensor([float(f["value"]) for f in features], dtype=torch.float32),
                "advantages": torch.tensor([float(f["advantage"]) for f in features], dtype=torch.float32),
            }

        batch: Dict[str, torch.Tensor] = {}
        shared_max_len = max(
            len(f[f"{side}_input_ids"])
            for f in features
            for side in ("chosen", "rejected")
        )
        for side in ("chosen", "rejected"):
            ids = [torch.tensor(f[f"{side}_input_ids"], dtype=torch.long) for f in features]
            masks = [torch.tensor(f[f"{side}_attention_mask"], dtype=torch.long) for f in features]
            labels = [torch.tensor(f[f"{side}_labels"], dtype=torch.long) for f in features]
            batch[f"{side}_input_ids"] = self._pad(ids, self.pad_token_id, shared_max_len)
            batch[f"{side}_attention_mask"] = self._pad(masks, 0, shared_max_len)
            batch[f"{side}_labels"] = self._pad(labels, self.label_pad_token_id, shared_max_len)
        if "pair_weight" in features[0]:
            batch["pair_weights"] = torch.tensor(
                [float(f["pair_weight"]) for f in features],
                dtype=torch.float32,
            )
        if "score_gap" in features[0]:
            batch["score_gaps"] = torch.tensor(
                [float(f["score_gap"]) for f in features],
                dtype=torch.float32,
            )
        return batch

    @staticmethod
    def _pad(tensors: Iterable[torch.Tensor], value: int, max_len: int | None = None) -> torch.Tensor:
        tensors = list(tensors)
        if max_len is None:
            max_len = max(t.size(0) for t in tensors)
        out = tensors[0].new_full((len(tensors), max_len), value)
        for idx, tensor in enumerate(tensors):
            out[idx, : tensor.size(0)] = tensor
        return out
