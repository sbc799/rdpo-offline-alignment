from __future__ import annotations

import os
from typing import Any, Dict, Optional

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch
from torch import nn
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_name: str, revision: Optional[str] = None) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
        use_fast=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model(
    model_name: str,
    revision: Optional[str] = None,
    load_in_4bit: bool = True,
    bf16: bool = True,
    gradient_checkpointing: bool = False,
) -> Any:
    quantization_config = None
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=False,
    )
    model.config.use_cache = False
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    return model


def attach_lora(model: Any, lora_cfg: Dict[str, Any], is_quantized: bool = False) -> Any:
    if is_quantized:
        model = prepare_model_for_kbit_training(model)
    config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def attach_reward_head(model: Any, head_cfg: Optional[Dict[str, Any]] = None) -> Any:
    """Attach a standalone reward head for reward-only probing."""

    hidden_size = int(model.config.hidden_size)
    head_cfg = head_cfg or {}
    head_type = str(head_cfg.get("type", "linear")).lower()
    if head_type == "mlp":
        mlp_hidden_size = int(head_cfg.get("hidden_size", hidden_size))
        dropout = float(head_cfg.get("dropout", 0.0))
        activation_name = str(head_cfg.get("activation", "tanh")).lower()
        if activation_name == "relu":
            activation = nn.ReLU()
        elif activation_name == "gelu":
            activation = nn.GELU()
        else:
            activation = nn.Tanh()
        reward_head = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_size, bias=True),
            activation,
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_size, 1, bias=True),
        )
        for module in reward_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=1e-3)
                nn.init.zeros_(module.bias)
    else:
        reward_head = nn.Linear(hidden_size, 1, bias=True)
        nn.init.normal_(reward_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(reward_head.bias)
    model.reward_head = reward_head.to(device=next(model.parameters()).device, dtype=torch.float32)
    return model


def load_model_for_scoring(
    model_name: str,
    revision: Optional[str],
    adapter_path: Optional[str],
    load_in_4bit: bool,
    bf16: bool,
) -> Any:
    model = load_base_model(
        model_name=model_name,
        revision=revision,
        load_in_4bit=load_in_4bit,
        bf16=bf16,
        gradient_checkpointing=False,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model
