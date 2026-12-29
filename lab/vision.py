"""Pairwise visual verification with a separate flat-background color check."""

import csv
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn

from .fixtures import PALETTE, composite, edits, inspect, partners, split
from .metrics import CASES, SEED, image_cut, image_stats

BATCH = 192
EPOCHS = 4


def select_device(request):
    kind = (
        (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        if request == "auto"
        else request
    )
    if kind == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Use --device auto or --device cpu")
    if kind == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device auto or --device cpu")
    return torch.device(kind)


class PairCNN(nn.Module):
    """The two images and their absolute difference form the three input channels."""

    def __init__(self):
        super().__init__()
        stack = []
        for inp, out in ((3, 12), (12, 24), (24, 40)):
            stack.extend(
                [
                    nn.Conv2d(inp, out, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        self.net = nn.Sequential(
            *stack, nn.Flatten(), nn.Linear(40 * 4 * 4, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, pair):
        delta = torch.abs(pair[:, :1] - pair[:, 1:])
        return self.net(torch.cat((pair, delta), dim=1)).squeeze(1)


def tensor(array, device):
    return torch.from_numpy(array).to(device=device, dtype=torch.float32) / 255


def cosine(pair):
    a, b = pair.reshape(len(pair), 2, -1).astype(np.float64).transpose(1, 0, 2)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.sum(a * b, axis=1) / np.maximum(norm, 1)


def train_epoch(images, y, net, opt, device, epoch):
    rng = np.random.default_rng(SEED + epoch)
    other = partners(images, y, rng)
    order = rng.permutation(len(y))
    cases = rng.choice(3, len(y), p=[0.5, 0.25, 0.25])
    features = np.empty((len(y), 2, 32, 32), dtype=np.uint8)
    for start in range(0, len(y), 512):
        ids = order[start : start + 512]
        features[ids], _, _, _ = edits(images[ids], images[other[ids]], cases[ids], rng)
    x = torch.from_numpy(features[order]).to(device)
    target = torch.from_numpy((cases[order] == 0).astype(np.float32)).to(device)
    net.train()
    total = torch.zeros((), device=device)
    for start in range(0, len(y), BATCH):
        sl = slice(start, start + BATCH)
        net.zero_grad(set_to_none=True)
        logits = net(x[sl].float() / 255)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target[sl])
        loss.backward()
        opt.step()
        total += loss.detach() * len(logits)
    return round(float(total.cpu()) / len(y), 6)


@torch.inference_mode()
def evaluate(images, y, net, device, seed):
    net.eval()
    rng = np.random.default_rng(seed)
    other = partners(images, y, rng)
    n = len(images)
    by_model = {m: {} for m in ("cosine", "cnn")}
    pairs = {}
    for case, key in enumerate(CASES):
        base, neural, allowed = [], [], []
        cache = []
        if key == "color":
            # Same foreground as "valid", with a newly rendered, incorrect background.
            for ref, rgb, color in pairs["valid"]:
                item, _ = inspect(rgb, color)
                wrong = PALETTE[
                    (np.argmax((color[:, None] == PALETTE).all(-1), 1) + 1) % len(PALETTE)
                ]
                edited = composite(item, wrong)
                _, ok = inspect(edited, color)
                allowed.extend(ok)
                cache.append((ref, edited, color))
            base = by_model["cosine"]["valid"].copy()
            neural = by_model["cnn"]["valid"].copy()
        else:
            for start in range(0, n, 512):
                ids = np.arange(start, min(start + 512, n))
                pair, ok, rgb, color = edits(
                    images[ids], images[other[ids]], np.full(len(ids), case), rng
                )
                base.extend(cosine(pair))
                neural.extend(torch.sigmoid(net(tensor(pair, device))).cpu().numpy())
                allowed.extend(ok)
                cache.append((pair[:, 0].copy(), rgb, color))
        pairs[key] = cache
        for method, value in (("cosine", base), ("cnn", neural)):
            by_model[method][key] = np.where(allowed, np.asarray(value, dtype=float), -1.0)
    return by_model, pairs, other


def examples(pairs, scores, cut, out, other):
    """Choose examples by a deterministic rule, including both kinds of error if present."""
    examples, tiles = [], []
    for name, accepted in [
        ("valid", True),
        ("valid", False),
        ("substitute", True),
        ("damage", True),
        ("damage", False),
        ("color", False),
    ]:
        row = scores[name]
        choices = np.flatnonzero((row >= cut) == accepted)
        if not len(choices):
            continue
        # Show the first example of each outcome in the official test order.
        i = int(choices[0])
        ref, rgb, color = pairs[name][i // 512]
        j = i % 512
        original = np.repeat(ref[j, ..., None], 3, axis=2)
        tiles.append(np.concatenate((original, rgb[j]), axis=1))
        examples.append(
            dict(
                case=name,
                id=i,
                partner=int(other[i]) if name == "substitute" else None,
                requested=color[j].tolist(),
                accepted=accepted,
                score=float(row[i]),
            )
        )
    Image.fromarray(np.concatenate(tiles, axis=0)).save(out / "pairs.png", optimize=True)
    return examples


def train(paths, out, request):
    start = perf_counter()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = select_device(request)
    (training, val, test), audit = split(paths)
    net = PairCNN().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    curve = []
    print("Training on", device, flush=True)
    for epoch in range(1, EPOCHS + 1):
        bce = train_epoch(*training, net, opt, device, epoch)
        curve.append(dict(epoch=epoch, train_bce=bce))
        print(f"Epoch {epoch}/{EPOCHS} train BCE {bce:.4f}", flush=True)
    valid, cache, val_other = evaluate(*val, net, device, SEED + 100)
    del cache
    cuts = {m: image_cut(scores) for m, scores in valid.items()}
    held, previews, test_other = evaluate(*test, net, device, SEED + 200)
    results = {
        m: dict(cutoff=cut, validation=image_stats(valid[m], cut), test=image_stats(held[m], cut))
        for m, cut in cuts.items()
    }
    with (out / "vision_scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "case", "id", "label", "partner", "cosine", "cnn"])
        for name, source, scores, other in (
            ("validation", val, valid, val_other),
            ("test", test, held, test_other),
        ):
            for case in CASES:
                writer.writerows(
                    (
                        name,
                        case,
                        i,
                        int(k),
                        other[i] if case == "substitute" else "",
                        float(scores["cosine"][case][i]),
                        float(scores["cnn"][case][i]),
                    )
                    for i, k in enumerate(source[1])
                )
    selected = examples(previews, held["cnn"], cuts["cnn"], out, test_other)
    return dict(
        seed=SEED,
        device=str(device),
        audit=audit,
        parameters=sum(p.numel() for p in net.parameters()),
        epochs=EPOCHS,
        batch=BATCH,
        curve=curve,
        elapsed_seconds=round(perf_counter() - start, 2),
        models=results,
        examples=selected,
    )
