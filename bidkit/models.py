"""Shared loading and pooling. Downloads are deferred until the GPU check passes."""

from pathlib import Path
from .config import AMEND, QUERY_PREFIX


def gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU runtime. Stopping before any model download.")
    return torch.device("cuda:0")


def load_base(recipe):
    device = gpu()
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

    common = dict(revision=recipe.revision, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(recipe.model, **common)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    constructor = AutoModelForCausalLM if recipe == AMEND else AutoModel
    model = constructor.from_pretrained(
        recipe.model,
        dtype=torch.float16 if recipe == AMEND else torch.float32,
        use_safetensors=True,
        attn_implementation="sdpa",
        **common,
    ).to(device)
    return tokenizer, model


def adapter(recipe, base):
    from peft import LoraConfig, TaskType, get_peft_model

    kind = TaskType.CAUSAL_LM if recipe == AMEND else TaskType.FEATURE_EXTRACTION
    config = LoraConfig(
        task_type=kind,
        inference_mode=False,
        r=recipe.rank,
        lora_alpha=recipe.rank * 2,
        lora_dropout=0.05,
        target_modules=list(recipe.modules),
        bias="none",
        revision=recipe.revision,
    )
    model = get_peft_model(base, config)
    for label, p in model.named_parameters():
        if p.requires_grad:
            if "lora_" not in label:
                raise RuntimeError(f"Unexpected parameter: {label}")
            p.data = p.data.float()
    if recipe == AMEND:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def reload_adapter(recipe, folder):
    from peft import PeftConfig, PeftModel
    import hashlib
    import json

    folder = Path(folder)
    gpu()
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if meta["base"] != recipe.model or meta["revision"] != recipe.revision:
        raise ValueError("wrong model or revision")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != meta["files"][name]:
            raise ValueError(f"adapter file changed: {name}")
    info = PeftConfig.from_pretrained(str(folder), local_files_only=True)
    if info.base_model_name_or_path != recipe.model or info.r != recipe.rank:
        raise ValueError("mismatched adapter")
    tokenizer, base = load_base(recipe)
    model = PeftModel.from_pretrained(base, str(folder), is_trainable=False, local_files_only=True)
    model.eval()
    if recipe == AMEND:
        model.config.use_cache = True
    return tokenizer, model


def embed(tokenizer, model, texts, query=False):
    import torch.nn.functional as F

    prefix = QUERY_PREFIX if query else ""
    chunks = tokenizer([prefix + t for t in texts], padding=True, truncation=False, return_tensors="pt")
    if chunks["input_ids"].size(1) > model.config.max_position_embeddings:
        raise ValueError("split the archive into shorter excerpts")
    output = model(**chunks.to(gpu())).last_hidden_state[:, 0].float()
    return F.normalize(output, dim=1)


def training_packages():
    import importlib.metadata as im

    return {
        p: im.version(p)
        for p in (
            "torch",
            "peft",
            "transformers",
            "accelerate",
            "safetensors",
            "huggingface_hub",
            "tokenizers",
        )
    }
