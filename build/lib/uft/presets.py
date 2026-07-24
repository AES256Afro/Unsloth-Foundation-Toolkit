"""Curated training presets, especially context-length / memory configs.

These encode community-recommended settings so users don't rediscover them:
 - context length vs VRAM tradeoffs
 - gradient checkpointing ("unsloth" mode saves the most VRAM)
 - RoPE scaling for extending context beyond a model's native window
 - sane LoRA defaults

Values are conservative starting points; the doctor/GUI can tune per GPU.
"""
from __future__ import annotations

# name -> config dict passed (mostly) straight into FastLanguageModel + SFT.
CONTEXT_PRESETS = {
    "balanced-2k": {
        "description": "Safe default. Fits ~7B QLoRA on 6–8 GB VRAM.",
        "max_seq_length": 2048,
        "load_in_4bit": True,
        "use_gradient_checkpointing": "unsloth",
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
    },
    "long-8k": {
        "description": "Longer context for docs/RAG-style SFT. ~12–16 GB.",
        "max_seq_length": 8192,
        "load_in_4bit": True,
        "use_gradient_checkpointing": "unsloth",
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
    },
    "extended-32k-rope": {
        "description": "Extend a 4k/8k model to 32k via RoPE scaling. "
                       "Needs a capable GPU (24 GB+).",
        "max_seq_length": 32768,
        "load_in_4bit": True,
        "use_gradient_checkpointing": "unsloth",
        "rope_scaling": {"type": "linear", "factor": 4.0},
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16,
    },
    "oom-rescue": {
        "description": "Minimal-VRAM emergency profile when you keep OOMing.",
        "max_seq_length": 1024,
        "load_in_4bit": True,
        "use_gradient_checkpointing": "unsloth",
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
    },
}

LORA_DEFAULTS = {
    "r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "bias": "none",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
    "use_rslora": False,
}

# Backend-specific notes surfaced when generating a config.
BACKEND_NOTES = {
    "rocm": "AMD/ROCm: keep use_gradient_checkpointing='unsloth'; do NOT "
            "install xformers. If 4-bit fails, verify a ROCm bitsandbytes.",
    "mlx": "Apple Silicon: this preset is for reference — training is not yet "
           "supported on Mac. Use for inference sizing only.",
    "cuda": "NVIDIA: you can often raise batch size before hitting OOM.",
    "xpu": "Intel Arc/Max: use Unsloth's [intel-gpu-...] extra; verify "
           "torch.xpu.is_available() before training. vLLM is Linux-only.",
    "cpu": "CPU: training is impractical; use these only to smoke-test code.",
}


def build_training_config(preset: str, backend: str, model: str) -> dict:
    base = CONTEXT_PRESETS.get(preset, CONTEXT_PRESETS["balanced-2k"]).copy()
    desc = base.pop("description", "")
    return {
        "_preset": preset,
        "_description": desc,
        "_backend_note": BACKEND_NOTES.get(backend, ""),
        "model_name": model,
        **base,
        "lora": LORA_DEFAULTS,
    }
