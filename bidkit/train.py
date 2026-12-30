"""Train one portable PEFT adapter at a time. Examples only exist in memory."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from datetime import datetime, timezone

from .config import AMEND, RECIPES, SEED
from .models import adapter, embed, gpu, load_base, training_packages
from .protocol import compact, supervised_pair
from .simulate import amendment, retrieval_group


def sft_loss(model, tok, samples, device):
    import torch
    import torch.nn.functional as F

    batch = [supervised_pair(tok, case, ans) for case, ans in samples]
    length = max(len(x) for x, _ in batch)
    # The first answer token is predicted at the final prompt position.
    start = min(next(i for i, y in enumerate(labels) if y != -100) for _, labels in batch) - 1
    ids, labels, masks = [], [], []
    for x, y in batch:
        gap = length - len(x)
        ids.append(x + [tok.pad_token_id] * gap)
        labels.append(y + [-100] * gap)
        masks.append([1] * len(x) + [0] * gap)
    x = torch.tensor(ids, device=device)
    mask = torch.tensor(masks, device=device)
    expected = torch.tensor(labels, device=device)[:, start + 1 :]
    valid = expected.ne(-100)
    # Avoid creating vocabulary logits for the shared masked prefix.
    logits = model(
        input_ids=x, attention_mask=mask, use_cache=False, logits_to_keep=length - start
    ).logits
    actual = logits[:, :-1][valid]
    return F.cross_entropy(actual.float(), expected[valid])


def search_loss(model, tok, data, device):
    """Multi-positive InfoNCE. Wrong-group forms remain negatives for every query."""
    import torch

    q, docs, pos = data
    u = embed(tok, model, q, query=True)
    v = embed(tok, model, docs)
    logits = (u.float() @ v.float().T) / 0.035
    positives = torch.tensor(pos, device=device, dtype=torch.bool)
    right = torch.logsumexp(logits.masked_fill(~positives, -torch.inf), 1)
    return (torch.logsumexp(logits, 1) - right).mean()


def scale(step, total):
    warm = max(1, round(0.06 * total))
    if step < warm:
        return (step + 1) / warm
    progress = (step - warm) / max(1, total - warm - 1)
    return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2


def source_hash():
    h = hashlib.sha256()
    for name in ["config", "domain", "models", "protocol", "simulate", "train"]:
        h.update(Path(__file__).with_name(name + ".py").read_bytes())
    return h.hexdigest()


def dump(model, folder, meta):
    from safetensors import safe_open

    if folder.exists():
        raise FileExistsError(f"use a new output directory: {folder}")
    folder.mkdir(parents=True)
    model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    with safe_open(folder / "adapter_model.safetensors", framework="pt", device="cpu") as weights:
        tensors = list(weights.keys())
        if not tensors or not all("lora_" in k for k in tensors):
            raise RuntimeError("expected LoRA-only tensors")
        norms = [float(weights.get_tensor(k).float().norm()) for k in tensors if "lora_B" in k]
        if not norms or any(not math.isfinite(n) or n == 0 for n in norms):
            raise RuntimeError("adapters did not train cleanly")
    meta.update(
        tensors=len(tensors),
        changed_projections=len(norms),
        lora_B_l2=round(math.sqrt(sum(n * n for n in norms)), 6),
    )
    meta["files"] = {
        n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
        for n in ("adapter_model.safetensors", "adapter_config.json")
    }
    (folder / "run.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "saved",
        folder.name,
        meta["changed_projections"],
        "trained projections",
        meta["files"]["adapter_model.safetensors"],
    )


def train(recipe, out, steps=None, seed=SEED, batch=None, accumulate=None):
    device = gpu()
    import torch
    import numpy as np

    total = recipe.steps if steps is None else steps
    bs = recipe.batch if batch is None else batch
    accum = recipe.accumulate if accumulate is None else accumulate
    if min(total, bs, accum) < 1:
        raise ValueError("positive steps, batch and accumulation required")
    target = Path(out) / recipe.name
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    rng = random.Random(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok, base = load_base(recipe)
    model = adapter(recipe, base)
    trainable = [p for p in model.parameters() if p.requires_grad]
    counts = sum(p.numel() for p in trainable)
    if counts == 0 or counts >= sum(p.numel() for p in model.parameters()):
        raise RuntimeError("expected a frozen backbone and trainable adapters")
    optimizer = torch.optim.AdamW(trainable, lr=recipe.lr, weight_decay=0.01)
    causal = recipe == AMEND
    scaler = torch.amp.GradScaler("cuda", enabled=causal, init_scale=256.0, growth_interval=512)
    torch.cuda.reset_peak_memory_stats(device)
    meta = dict(
        task=recipe.name,
        base=recipe.model,
        revision=recipe.revision,
        seed=seed,
        device=torch.cuda.get_device_name(device),
        packages=training_packages(),
        python=sys.version.split()[0],
        trainable=counts,
        rank=recipe.rank,
        alpha=recipe.rank * 2,
        modules=list(recipe.modules),
        learning_rate=recipe.lr,
        batch=bs,
        gradient_accumulation=accum,
        steps=total,
        source_sha256=source_hash(),
        start_utc=datetime.now(timezone.utc).isoformat(),
        log=[],
    )
    print(
        "training",
        recipe.model,
        meta["device"],
        "trainable",
        counts,
        "batch",
        bs,
        "accumulate",
        accum,
        "steps",
        total,
        flush=True,
    )
    start_time = time.monotonic()
    streak, step, losses, retries = 0, 0, [], 0
    digest = hashlib.sha256()
    while step < total:
        lr = recipe.lr * scale(step, total)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0
        state = rng.getstate()
        step_hash = digest.copy()
        for _ in range(accum):
            data = [amendment(rng) for _ in range(bs)] if causal else retrieval_group(rng, bs)
            step_hash.update((compact(data) + "\n").encode())
            with torch.autocast("cuda", enabled=causal, dtype=torch.float16):
                loss = (sft_loss if causal else search_loss)(model, tok, data, device) / accum
            scaler.scale(loss).backward()
            batch_loss += float(loss.detach())
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=not causal)
        prior = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < prior:
            rng.setstate(state)
            streak += 1
            retries += 1
            if streak > 8:
                raise RuntimeError("too many consecutive non-finite steps")
            continue
        if not math.isfinite(batch_loss) or not math.isfinite(float(grad)):
            raise RuntimeError("training instability")
        streak = 0
        digest = step_hash
        losses.append(batch_loss)
        step += 1
        if step == 1 or step % 10 == 0 or step == total:
            item = dict(
                step=step,
                span=len(losses),
                loss=round(sum(losses) / len(losses), 6),
                lr=round(lr, 10),
                grad_norm=round(float(grad), 5),
                seconds=round(time.monotonic() - start_time, 2),
            )
            print(compact(item), flush=True)
            meta["log"].append(item)
            losses.clear()
    meta.update(
        examples=bs * total * accum,
        training_stream_sha256=digest.hexdigest(),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / (2**20), 1),
        skipped_overflows=retries,
        finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    dump(model, target, meta)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=RECIPES)
    p.add_argument("--out", default="artifacts")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--accumulate", type=int)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    train(RECIPES[args.task], args.out, args.steps, args.seed, args.batch, args.accumulate)


if __name__ == "__main__":
    main()
