"""Fine-tune a single fiction adapter on a fresh cloud CUDA runtime."""

import argparse
import math
import random
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from bidkit.models import gpu, training_packages
from bidkit.train import dump, scale

from .corpus import prepare
from .model import create, token_losses, tokenizer
from .protocol import (
    ALPHA,
    EFFECTIVE_BATCH,
    LR,
    MICROBATCH,
    MODULES,
    N_TEST,
    N_TRAIN,
    RANK,
    schedule,
    source_hash,
)
from .task import BASE, REVISION, SEED, compact, digest, encode


def stamp():
    return datetime.now(UTC).isoformat()


def train(out, batch=MICROBATCH):
    device = gpu()
    import numpy as np
    import torch

    folder = Path(out) / "fiction"
    if folder.exists():
        raise FileExistsError(f"Please use a new output folder. Found {folder}.")
    if batch not in (1, 2, 4):
        raise ValueError("microbatch must be 1, 2 or 4")
    source = source_hash()
    print("Preparing the six pinned books in memory.", flush=True)
    scenes, held, split = prepare(N_TRAIN, N_TEST)
    tok = tokenizer()
    pairs = [encode(tok, scene) for scene in scenes]
    del scenes, held
    stream = schedule(pairs)
    total = len(stream)
    print("Training tokens", sum(len(p) + len(a) for p, a in pairs), "updates", total, flush=True)
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = create()
    params = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    if not 0 < count < sum(p.numel() for p in model.parameters()):
        raise ValueError("missing adapter or unfrozen backbone")
    optim = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0, growth_interval=512)
    torch.cuda.reset_peak_memory_stats(device)
    meta = {
        "task": "fiction",
        "base": BASE,
        "revision": REVISION,
        "source_sha256": source,
        "seed": SEED,
        "device": torch.cuda.get_device_name(device),
        "python": sys.version.split()[0],
        "packages": {
            **training_packages(),
            "opencc-python-reimplemented": version("opencc-python-reimplemented"),
        },
        "rank": RANK,
        "alpha": ALPHA,
        "modules": list(MODULES),
        "trainable": count,
        "lora_dropout": 0.05,
        "learning_rate": LR,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "clip_grad_norm": 1.0,
        "batch": batch,
        "gradient_accumulation": EFFECTIVE_BATCH // batch,
        "examples": len(pairs),
        "epochs": 1,
        "steps": total,
        "data": split,
        "order_sha256": digest(stream),
        "input_tokens": sum(len(p) for p, _ in pairs),
        "supervised_tokens": sum(len(a) for _, a in pairs),
        "start_utc": stamp(),
        "log": [],
    }
    print("Training", BASE, meta["device"], "trainable", count, "microbatch", batch, flush=True)
    t0 = time.monotonic()
    streak = skipped = 0
    losses = []
    for index, indices in enumerate(stream):
        lr = LR * scale(index, total)
        for group in optim.param_groups:
            group["lr"] = lr
        # Every supervised token has the same weight, also across unequal microbatches.
        denominator = sum(len(pairs[i][1]) for i in indices)
        while True:
            optim.zero_grad(set_to_none=True)
            loss = 0.0
            for offset in range(0, len(indices), batch):
                rows = [pairs[i] for i in indices[offset : offset + batch]]
                with torch.autocast("cuda", dtype=torch.float16):
                    part = token_losses(model, tok, rows).sum() / denominator
                scaler.scale(part).backward()
                loss += float(part.detach())
            scaler.unscale_(optim)
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
            before = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() >= before:
                break
            skipped += 1
            streak += 1
            if streak > 8:
                raise RuntimeError("repeated overflow")
        if not math.isfinite(loss) or not math.isfinite(float(grad)):
            raise RuntimeError("non-finite training state")
        streak = 0
        losses.append(loss)
        step = index + 1
        if step == 1 or step % 8 == 0 or step == total:
            item = {
                "step": step,
                "span": len(losses),
                "loss": round(sum(losses) / len(losses), 6),
                "lr": round(lr, 10),
                "grad_norm": round(float(grad), 5),
                "seconds": round(time.monotonic() - t0, 2),
            }
            meta["log"].append(item)
            print(compact(item), flush=True)
            losses.clear()
    if source != source_hash():
        raise RuntimeError("training source changed during the run")
    meta.update(
        finished_utc=stamp(),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
        skipped_overflows=skipped,
    )
    dump(model, folder, meta)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="artifacts")
    p.add_argument("--batch", type=int, choices=[1, 2, 4], default=MICROBATCH)
    args = p.parse_args()
    train(args.out, args.batch)
