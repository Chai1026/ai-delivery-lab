"""A paired ablation: same MiniLM head, with or without low-rank query/value updates."""

import argparse
import csv
from importlib.metadata import version
import json
from math import sqrt
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch import nn
import torch.nn.functional as F

from .data import ROOT, mini_model, prepare
from .metrics import SEED, route_cut, route_stats
from .routing import breakdown, load, readout
from .vision import select_device

EPOCHS, BATCH, LENGTH = 6, 64, 48
RANK, ALPHA = 8, 16
WIDTH = 384


class LowRank(nn.Module):
    """W x + (alpha/rank) B A x. A random, B zero so the initial mapping is unchanged."""

    def __init__(self, linear, rank=RANK, alpha=ALPHA):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.down = nn.Linear(linear.in_features, rank, bias=False)
        self.up = nn.Linear(rank, linear.out_features, bias=False)
        self.scale = alpha / rank
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


def mask4d(mask):
    return (1.0 - mask[:, None, None, :].float()) * -10000.0


def blocks(layers, hidden, mask):
    attention = mask4d(mask)
    for layer in layers:
        hidden = layer(hidden, attention_mask=attention)[0]
    return hidden


def pool(hidden, mask):
    weights = mask[..., None].float()
    mean = (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)
    return F.normalize(mean, dim=1) * sqrt(hidden.shape[-1])


@torch.no_grad()
def encode(bert, tokenizer, part, labels, device):
    texts, gold = part
    tokens = tokenizer(
        list(texts), padding="max_length", max_length=LENGTH, truncation=True, return_tensors="pt"
    )
    x, mask = tokens["input_ids"], tokens["attention_mask"]
    early, pooled = [], []
    for start in range(0, len(texts), BATCH):
        ids, m = x[start : start + BATCH].to(device), mask[start : start + BATCH].to(device)
        h = blocks(bert.encoder.layer[:4], bert.embeddings(ids), m)
        if start == 0:
            full = blocks(bert.encoder.layer[4:], h, m)
            official = bert(input_ids=ids, attention_mask=m).last_hidden_state
            torch.testing.assert_close(full, official, atol=1e-4, rtol=1e-4)
        # The same half-precision cache supplies both experiments. The trainable path is FP32.
        cached = h.half()
        early.append(cached.cpu())
        pooled.append(pool(blocks(bert.encoder.layer[4:], cached.float(), m), m).cpu())
    return {
        "early": torch.cat(early),
        "pooled": torch.cat(pooled),
        "mask": mask,
        "target": torch.tensor(np.searchsorted(labels, gold), dtype=torch.long),
        "gold": np.array(gold),
    }


class Classifier(nn.Module):
    def __init__(self, layers, classes):
        super().__init__()
        self.head = nn.Sequential(nn.Dropout(0.10), nn.Linear(WIDTH, classes))
        self.layers = layers
        if layers is not None:
            for layer in layers:
                attention = layer.attention.self
                attention.query = LowRank(attention.query)
                attention.value = LowRank(attention.value)

    def forward(self, part, index, device):
        if self.layers is None:
            vector = part["pooled"][index].to(device)
        else:
            mask = part["mask"][index].to(device)
            h = part["early"][index].float().to(device)
            vector = pool(blocks(self.layers, h, mask), mask)
        return self.head(vector)


@torch.no_grad()
def predict(model, part, labels, device):
    model.eval()
    scores = [
        model(part, slice(i, i + BATCH), device).cpu() for i in range(0, len(part["gold"]), BATCH)
    ]
    return readout(torch.cat(scores).numpy().astype(float), labels)


def fit(model, train, val, labels, device):
    # Freeze dropout in the pretrained backbone in both arms. Only the head uses dropout.
    params = [dict(params=model.head.parameters(), lr=0.004)]
    if model.layers is not None:
        params.append(
            dict(params=[p for p in model.layers.parameters() if p.requires_grad], lr=0.001)
        )
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    model.eval()
    best, curve, snapshot, best_epoch = -1, [], {}, None
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    start = perf_counter()
    gen = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    for epoch in range(1, EPOCHS + 1):
        model.head.train()
        total = torch.zeros((), device=device)
        for index in torch.randperm(len(train["gold"]), generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            logits = model(train, index, device)
            loss = F.cross_entropy(logits, train["target"][index].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0)
            opt.step()
            total += loss.detach() * len(index)
        pred, _, _ = predict(model, val, labels, device)
        score = float(f1_score(val["gold"], pred, average="macro"))
        stats = dict(
            epoch=epoch,
            train_ce=round(float(total.cpu()) / len(train["gold"]), 6),
            validation_macro_f1=round(score, 6),
        )
        curve.append(stats)
        print(stats, flush=True)
        if score > best:
            best, best_epoch = score, epoch
            snapshot = {k: p.detach().cpu().clone() for k, p in trainable.items()}
    with torch.no_grad():
        for k, p in trainable.items():
            p.copy_(snapshot[k])
    return dict(
        best_epoch=best_epoch,
        curve=curve,
        fit_seconds=round(perf_counter() - start, 2),
        trainable=sum(p.numel() for p in trainable.values()),
    )


def train(cache, out, offline, request):
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = select_device(request)
    parts, audit, labels = load(prepare("routing", cache, offline))
    folder = mini_model(cache, offline)
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    bert = AutoModel.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
    )
    if bert.config.hidden_size != WIDTH or len(bert.encoder.layer) != 6:
        raise ValueError("Unexpected encoder architecture")
    bert.eval().requires_grad_(False).to(device)
    backbone = sum(p.numel() for p in bert.parameters())
    print("Encoding shared MiniLM features on", device, flush=True)
    start = perf_counter()
    train_set, valid = (encode(bert, tokenizer, p, labels, device) for p in parts[:2])
    encode_seconds = round(perf_counter() - start, 2)
    models, output = {}, {}
    # Encode the test once using the unchanged model only after validation choices are frozen.
    from copy import deepcopy

    for name in ["frozen", "lora"]:
        torch.manual_seed(SEED)
        layers = deepcopy(bert.encoder.layer[4:]).cpu() if name == "lora" else None
        model = Classifier(layers, len(labels)).to(device)
        print("Fitting", name, flush=True)
        stats = fit(model, train_set, valid, labels, device)
        pred, _, margin = predict(model, valid, labels, device)
        stats["cutoff"] = route_cut(pred == valid["gold"], margin)
        models[name] = model
        output[name] = stats
    del train_set
    held = encode(bert, tokenizer, parts[2], labels, device)
    with (out / "lora_scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "model", "id", "actual", "predicted", "runner_up", "margin"])
        for name, model in models.items():
            cut = output[name]["cutoff"]
            for split, part in (("validation", valid), ("test", held)):
                gold = part["gold"]
                pred, second, margin = predict(model, part, labels, device)
                result = route_stats(pred == gold, margin, cut)
                result["macro_f1"] = round(float(f1_score(gold, pred, average="macro")), 6)
                output[name][split] = result
                writer.writerows(
                    (split, name, i, y, p, s, float(m))
                    for i, (y, p, s, m) in enumerate(zip(gold, pred, second, margin))
                )
            output[name]["confusions"] = breakdown(gold, pred, margin >= cut)
            print(name, output[name]["test"], flush=True)
    result = dict(
        device=str(device),
        seed=SEED,
        backbone=backbone,
        audit=audit,
        rank=RANK,
        alpha=ALPHA,
        epochs=EPOCHS,
        max_length=LENGTH,
        batch=BATCH,
        shared_train_val_encoding_seconds=encode_seconds,
        models=output,
        versions={
            "python": sys.version.split()[0],
            **{p: version(p) for p in ["torch", "transformers", "safetensors"]},
        },
    )
    (out / "lora.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT / ".cache")
    p.add_argument("--out", type=Path, default=ROOT / ".runs")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = p.parse_args()
    out = args.out.resolve()
    if out == ROOT / "reports" or (ROOT / "reports") in out.parents:
        p.error("Keep public reports immutable")
    out.mkdir(parents=True, exist_ok=True)
    train(args.cache, out, args.offline, args.device)


if __name__ == "__main__":
    main()
