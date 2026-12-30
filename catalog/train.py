"""LoRA on the Qwen3-VL visual merger and language attention. No fine-tuning API."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata as im
import json
import math
from pathlib import Path
import random
import sys
import time

from bidkit.models import gpu, training_packages
from bidkit.protocol import compact
from bidkit.train import dump, scale
from .prepare import ARCHIVES, SEED, load_photo, sha
from .vision import BASE, MODULES, RANK, REVISION, configure, load, supervised_loss

LR = 8e-5
BATCH = 4
ACCUMULATE = 4
EPOCHS = 2


def source_hash():
    h = hashlib.sha256()
    for module in ["prepare", "product", "vision", "train"]:
        h.update(Path(__file__).with_name(module + ".py").read_bytes())
    for module in ["models", "protocol", "train"]:
        h.update((Path(__file__).resolve().parents[1] / "bidkit" / (module + ".py")).read_bytes())
    return h.hexdigest()


def iter_batches(rows, seed, epochs, effective):
    """Keep every selected image, including the final partial batch."""
    rng = random.Random(seed)
    order = list(rows)
    for epoch in range(1, epochs + 1):
        rng.shuffle(order)
        for idx in range(0, len(order), effective):
            yield epoch, order[idx : idx + effective]


def train(cache, out, epochs=EPOCHS, batch=BATCH, accumulate=ACCUMULATE, max_steps=None):
    device = gpu()
    import torch
    import numpy as np

    if min(epochs, batch, accumulate) < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("use positive training arguments")
    target = Path(out) / "catalog"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    folder = Path(cache)
    index = folder / "selected.json"
    data = json.loads(index.read_text(encoding="utf-8"))
    rows, review = data["train"], data["review"]
    for field in ("listing", "photo", "sha256", "dhash"):
        if set(r[field] for r in rows).intersection(r[field] for r in review):
            raise ValueError("review images have entered the training split")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    proc, base = load()
    model = configure(base)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    amp = torch.amp.GradScaler("cuda", init_scale=64.0, growth_interval=512)
    torch.cuda.reset_peak_memory_stats(device)
    eff = batch * accumulate
    steps = epochs * math.ceil(len(rows) / eff)
    goal = min(steps, max_steps or steps)
    meta = dict(
        task="catalog",
        base=BASE,
        revision=REVISION,
        seed=SEED,
        device=torch.cuda.get_device_name(device),
        packages={**training_packages(), "pillow": im.version("pillow")},
        python=sys.version.split()[0],
        trainable=sum(p.numel() for p in params),
        rank=RANK,
        alpha=2 * RANK,
        modules=MODULES,
        learning_rate=LR,
        batch=batch,
        gradient_accumulation=accumulate,
        epochs_planned=epochs,
        steps=goal,
        source_sha256=source_hash(),
        archives={k: v[1] for k, v in ARCHIVES.items()},
        index_sha256=sha(index),
        selected=len(rows),
        reserved=len(review),
        classes=dict(Counter(r["category"] for r in rows)),
        colors=dict(Counter(r["color"] for r in rows)),
        start_utc=datetime.now(timezone.utc).isoformat(),
        log=[],
    )
    print("vision", meta["trainable"], "parameters", len(rows), "images", goal, "steps", flush=True)
    start = time.monotonic()
    seen = set()
    losses = []
    attempts = used = 0
    with (folder / "abo-images-small.tar").open("rb") as images:
        for step, (epoch, part) in enumerate(iter_batches(rows, SEED, epochs, eff), 1):
            lr = LR * scale(step - 1, goal)
            for group in opt.param_groups:
                group["lr"] = lr
            for trial in range(9):
                opt.zero_grad(set_to_none=True)
                total = 0.0
                for start_at in range(0, len(part), batch):
                    micro = part[start_at : start_at + batch]
                    pics = [load_photo(images, row) for row in micro]
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = supervised_loss(model, proc, pics, micro) * len(micro) / len(part)
                    amp.scale(loss).backward()
                    total += float(loss.detach())
                amp.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                before = amp.get_scale()
                amp.step(opt)
                amp.update()
                if amp.get_scale() >= before:
                    break
                attempts += 1
            else:
                raise RuntimeError("image batch did not converge to finite gradients")
            if not math.isfinite(total) or not math.isfinite(float(norm)):
                raise RuntimeError("non-finite image training values")
            losses.append(total)
            seen.update(r["photo"] for r in part)
            used += len(part)
            if step == 1 or step % 10 == 0 or step == goal or step % math.ceil(len(rows) / eff) == 0:
                item = dict(
                    step=step,
                    epoch=epoch,
                    span=len(losses),
                    loss=round(sum(losses) / len(losses), 6),
                    lr=round(lr, 10),
                    grad_norm=round(float(norm), 5),
                    seconds=round(time.monotonic() - start, 2),
                )
                meta["log"].append(item)
                print(compact(item), flush=True)
                losses.clear()
            if step >= goal:
                break
    meta.update(
        unique_images=len(seen),
        examples=used,
        skipped_overflows=attempts,
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / (2**20), 1),
        finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    dump(model, target, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default="artifacts")
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--accumulate", type=int, default=ACCUMULATE)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--max-steps", type=int)
    a = p.parse_args()
    train(a.cache, a.out, a.epochs, a.batch, a.accumulate, a.max_steps)
