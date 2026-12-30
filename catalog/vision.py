"""Visual instruction tuning and strictly image-conditioned decoding."""

from pathlib import Path
import json

from .product import INSTRUCTION, draft
from .prepare import sha
from bidkit.models import gpu
from bidkit.protocol import compact

BASE = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
RANK = 8
MODULES = (
    r"model\.(?:language_model\.layers\.\d+\.self_attn\.(?:q_proj|v_proj)|visual\.merger\.linear_fc2)"
)


def load():
    device = gpu()
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    opts = dict(revision=REVISION, trust_remote_code=False)
    proc = AutoProcessor.from_pretrained(BASE, **opts)
    proc.tokenizer.padding_side = "right"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE,
        use_safetensors=True,
        attn_implementation="sdpa",
        dtype=torch.float16,
        **opts,
    ).to(device)
    return proc, model


def configure(model):
    from peft import LoraConfig, TaskType, get_peft_model

    conf = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=RANK,
        lora_alpha=2 * RANK,
        target_modules=MODULES,
        lora_dropout=0.05,
        bias="none",
        inference_mode=False,
        revision=REVISION,
    )
    tuned = get_peft_model(model, conf)
    layers = []
    for key, p in tuned.named_parameters():
        if p.requires_grad:
            if "lora_" not in key:
                raise ValueError("unexpected unlocked weights")
            p.data = p.data.float()
            if "lora_B" in key:
                layers.append(key)
    if len(layers) != 57 or sum("visual.merger" in k for k in layers) != 1:
        raise RuntimeError("upstream module layout changed")
    tuned.config.use_cache = False
    tuned.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tuned.train()
    return tuned


def prompt(proc):
    turns = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": INSTRUCTION}]}]
    return proc.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)


def supervised_loss(model, proc, images, rows):
    import torch
    import torch.nn.functional as F

    stem = prompt(proc)
    suffix = [
        compact({"类目": r["category"], "色系": r["color"]}) + proc.tokenizer.eos_token for r in rows
    ]
    batch = proc(text=[stem + s for s in suffix], images=images, padding=True, return_tensors="pt")
    labels = torch.full_like(batch["input_ids"], -100)
    for i, ans in enumerate(suffix):
        y = proc.tokenizer.encode(ans, add_special_tokens=False)
        end = int(batch["attention_mask"][i].sum())
        if batch["input_ids"][i, end - len(y) : end].tolist() != y:
            raise ValueError("assistant answer boundary differs from standalone tokenization")
        labels[i, end - len(y) : end] = torch.tensor(y)
    start = int((labels != -100).nonzero()[:, 1].min()) - 1
    if start < 0 or batch["input_ids"].shape[1] > 512:
        raise ValueError("invalid prompt length")
    batch = batch.to(gpu())
    batch["pixel_values"] = batch["pixel_values"].half()
    y = labels[:, start + 1 :].to(gpu())
    mask = y.ne(-100)
    logits = model(**batch, use_cache=False, logits_to_keep=labels.shape[1] - start).logits
    return F.cross_entropy(logits[:, :-1][mask].float(), y[mask])


class Catalogue:
    def __init__(self, folder):
        gpu()
        from peft import PeftModel

        directory = Path(folder)
        run = json.loads((directory / "run.json").read_text())
        if run["base"] != BASE or run["revision"] != REVISION:
            raise ValueError("unexpected vision base revision")
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            if sha(directory / name) != run["files"][name]:
                raise ValueError(f"invalid artifact: {name}")
        self.proc, base = load()
        self.model = PeftModel.from_pretrained(
            base, str(directory), local_files_only=True, is_trainable=False
        )
        self.model.config.use_cache = True
        self.model.eval()

    def describe(self, image, facts=None):
        import torch
        from PIL import ImageOps

        if image.width * image.height > 24_000_000:
            raise ValueError("use a photo smaller than 24 MP")
        img = ImageOps.exif_transpose(image).convert("RGB")
        img.thumbnail((256, 256))
        if min(img.size) < 64:
            raise ValueError("image too small or elongated")
        batch = self.proc(text=[prompt(self.proc)], images=[img], return_tensors="pt").to(gpu())
        batch["pixel_values"] = batch["pixel_values"].half()
        stop = self.proc.tokenizer.eos_token_id
        with torch.inference_mode():
            out = self.model.generate(
                **batch,
                max_new_tokens=60,
                do_sample=False,
                num_beams=1,
                pad_token_id=self.proc.tokenizer.pad_token_id,
                eos_token_id=stop,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
            )
        answer = out[0, batch["input_ids"].shape[-1] :].tolist()
        raw = (
            self.proc.tokenizer.decode(answer[:-1], skip_special_tokens=False).strip()
            if answer and answer[-1] == stop
            else ""
        )
        return {"模型原始回答": raw, **draft(raw, facts)}
