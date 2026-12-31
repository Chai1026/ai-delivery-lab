"""Shared Qwen loader, masked cross-entropy, and PEFT state checks for fiction."""

import json
from hashlib import sha256
from pathlib import Path

from bidkit.models import gpu

from .protocol import ALPHA, MODULES, RANK, batch_rows
from .task import BASE, REVISION


def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def backbone():
    device = gpu()
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        BASE,
        revision=REVISION,
        trust_remote_code=False,
        use_safetensors=True,
        device_map={"": device},
        attn_implementation="sdpa",
        dtype=torch.float16,
    )


def create():
    from peft import LoraConfig, TaskType, get_peft_model

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=RANK,
        lora_alpha=ALPHA,
        target_modules=list(MODULES),
        lora_dropout=0.05,
        bias="none",
        revision=REVISION,
    )
    model = get_peft_model(backbone(), config)
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "lora_" not in name:
                raise RuntimeError("unexpected unfrozen parameter")
            param.data = param.data.float()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.train()


def load(folder):
    gpu()
    from peft import PeftModel

    root = Path(folder)
    meta = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if (meta["base"], meta["revision"], meta["task"]) != (BASE, REVISION, "fiction"):
        raise ValueError("adapter metadata mismatch")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if sha256((root / name).read_bytes()).hexdigest() != meta["files"][name]:
            raise ValueError("corrupt adapter")
    cfg = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    if (
        cfg["base_model_name_or_path"] != BASE
        or cfg["revision"] != REVISION
        or cfg["r"] != RANK
        or set(cfg["target_modules"]) != set(MODULES)
        or cfg["peft_type"] != "LORA"
        or cfg.get("modules_to_save")
    ):
        raise ValueError("invalid adapter configuration")
    if not (root / "adapter_model.safetensors").is_file():
        raise ValueError("only Safetensors are supported")
    model = PeftModel.from_pretrained(
        backbone(), str(root), is_trainable=False, local_files_only=True
    )
    model.config.use_cache = True
    return model.eval()


def token_losses(model, tok, pairs):
    """Project just the hidden states that predict a continuation, in row order."""
    import torch
    import torch.nn.functional as F

    ids, masks, labels = batch_rows(pairs, tok.pad_token_id)
    device = model.device
    labels = torch.tensor(labels, device=device)
    valid = labels.ne(-100)
    # LoRA modules are installed directly on attention projections in the Qwen backbone.
    # The LM head is frozen. Computing every prefix logit would waste T4 memory.
    causal = model.get_base_model()
    hidden = causal.model(
        input_ids=torch.tensor(ids, device=device),
        attention_mask=torch.tensor(masks, device=device),
        use_cache=False,
        return_dict=True,
    ).last_hidden_state
    logits = causal.get_output_embeddings()(hidden[valid])
    return F.cross_entropy(logits.float(), labels[valid], reduction="none")
