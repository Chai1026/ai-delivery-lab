"""Run fixed comparisons on an untouched novel and on original prompts, one decode per arm."""

import argparse
import json
import math
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median

from bidkit.models import gpu, training_packages

from .corpus import GAP, prepare
from .model import load, token_losses, tokenizer
from .protocol import N_TEST, N_TRAIN, SOURCE, prose_mask, source_hash
from .task import BASE, REVISION, compact, digest, encode, grams, han
from .write import GREEDY, PROMPTS, draft

EXPERIMENT = (*SOURCE, "fiction/prompts.json", "fiction/compare.py", "fiction/write.py")


def scores(pieces):
    """Each input is (number_of_scored_tokens, summed_nll). Pool by token, not by scene."""
    tokens = sum(row[0] for row in pieces)
    nll = math.fsum(row[1] for row in pieces) / tokens
    if not math.isfinite(nll):
        raise ValueError("non-finite loss")
    return {"tokens": tokens, "mean_nll": round(nll, 7), "perplexity": round(math.exp(nll), 5)}


def heldout(model, tok, rows, *, base):
    import torch

    full, without_line = [], []
    model.eval()
    with torch.inference_mode(), model.disable_adapter() if base else nullcontext():
        for start in range(0, len(rows), 4):
            batch = rows[start : start + 4]
            pairs = [encode(tok, s) for s in batch]
            keep = [x for s, enc in zip(batch, pairs, strict=True) for x in prose_mask(tok, s, enc)]
            with torch.autocast("cuda", dtype=torch.float16):
                values = token_losses(model, tok, pairs).double().cpu()
            if len(keep) != len(values):
                raise ValueError("scoring mask is misaligned")
            full.append((len(values), float(values.sum())))
            without_line.append((sum(keep), float(values[keep].sum())))
    return {"full": scores(full), "excluding_line_and_eos": scores(without_line)}


def summary(outputs):
    rows = [p["checks"] for p in outputs]
    return {
        "n": len(rows),
        "exact_once": sum(row["exact_once"] for row in rows),
        "in_scene": sum(row["in_scene"] for row in rows),
        "ends_before_cap": sum(p["ended"] for p in outputs),
        "median_length": median(row["length"] for row in rows),
        "length_110_to_212": sum(110 <= row["length"] <= 212 for row in rows),
        "copies_opening_16": sum(row["copies_opening_16"] for row in rows),
        "mean_repeated_4gram_share": round(fmean(row["repeated_4gram_share"] for row in rows), 5),
        "training_match_18": sum(p["training_match_18"] for p in outputs),
    }


def compare(folder, destination):
    device = gpu()
    import torch

    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    record = json.loads((Path(folder) / "run.json").read_text(encoding="utf-8"))
    if record["source_sha256"] != source_hash():
        raise ValueError("not the same training code")
    train, held, report = prepare(N_TRAIN, N_TEST)
    if report != record["data"]:
        raise ValueError("different split")
    portions = {seq for s in train for seq in grams(han(s.opening + s.target), GAP)}
    if any(portions.intersection(grams(han(s.opening + s.target), GAP)) for s in held):
        raise ValueError("leak between train and test")
    if any(portions.intersection(grams(han(r["opening"] + r["line"]), GAP)) for r in PROMPTS):
        raise ValueError("prompt overlap with the fine-tuning scenes")
    del train
    model, tok = load(folder), tokenizer()
    arms = ("base", "tuned")
    result = {
        "base_model": BASE,
        "revision": REVISION,
        "adapter_sha256": record["files"]["adapter_model.safetensors"],
        "comparison_sha256": source_hash(EXPERIMENT),
        "prompts_sha256": digest(PROMPTS),
        "device": torch.cuda.get_device_name(device),
        "packages": training_packages(),
        "decode": GREEDY,
        "held_out": {**report["test"], "shared_han_window": GAP, "matches": 0},
    }
    for arm in arms:
        loss = heldout(model, tok, held, base=arm == "base")
        print(arm, compact(loss), flush=True)
        result["held_out"][arm] = loss

    answers = []
    for pos, row in enumerate(PROMPTS, 1):
        pair = draft(model, tok, row["opening"], row["line"], compare=True)
        for arm in arms:
            pair[arm]["training_match_18"] = bool(
                portions.intersection(grams(han(pair[arm]["text"]), GAP))
            )
        answers.append({**row, **pair})
        print("sample", pos, row["id"], [pair[k]["checks"]["in_scene"] for k in arms], flush=True)
        # Save only original prompts and new generated text. Do not export the source novels.
        (out / "fiction.json").write_text(
            json.dumps(answers, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    result["original_prompts"] = {
        "unique_openings": len({r["opening"] for r in PROMPTS}),
        "shared_han_window": GAP,
        "matches": 0,
        **{arm: summary([r[arm] for r in answers]) for arm in arms},
    }
    result["answers_sha256"] = sha256((out / "fiction.json").read_bytes()).hexdigest()
    (out / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print("Complete", compact(result["original_prompts"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="artifacts/fiction")
    parser.add_argument("--out", default="runs/comparison")
    args = parser.parse_args()
    compare(args.adapter, args.out)
