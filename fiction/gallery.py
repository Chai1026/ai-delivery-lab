"""Record both arms of the notebook's default writing mode. No retries or response selection."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from bidkit.models import gpu, training_packages

from .author import NGRAM, SAMPLING, STRENGTH, draft
from .compare import EXPERIMENT, summary
from .corpus import GAP, prepare
from .model import load, tokenizer
from .protocol import N_TEST, N_TRAIN, source_hash
from .task import SEED, compact, digest, grams, han
from .write import PROMPTS

FILES = (*EXPERIMENT, "fiction/author.py", "fiction/gallery.py")


def settings():
    return {
        "seed": SEED,
        "scale": STRENGTH,
        "no_repeat_ngram_in_continuation": NGRAM,
        "sampling": SAMPLING,
    }


def generate(folder, destination):
    device = gpu()
    import torch

    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    record = json.loads((Path(folder) / "run.json").read_text(encoding="utf-8"))
    train, held, report = prepare(N_TRAIN, N_TEST)
    if source_hash() != record["source_sha256"] or report != record["data"]:
        raise ValueError("training sources changed")
    phrases = {g for s in train for g in grams(han(s.opening + s.target), GAP)}
    del train, held
    model, tok = load(folder), tokenizer()
    results = []
    for i, row in enumerate(PROMPTS, 1):
        pair = draft(model, tok, row["opening"], row["line"], compare=True)
        for arm in ("base", "tuned"):
            pair[arm]["training_match_18"] = not phrases.isdisjoint(
                grams(han(pair[arm]["text"]), GAP)
            )
        results.append({**row, **pair})
        print(
            "sample",
            i,
            row["id"],
            [pair[k]["checks"]["in_scene"] for k in ("base", "tuned")],
            flush=True,
        )
        (out / "drafts.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )

    info = {
        "base_model": record["base"],
        "revision": record["revision"],
        "adapter_sha256": record["files"]["adapter_model.safetensors"],
        "source_sha256": source_hash(FILES),
        "prompts_sha256": digest(PROMPTS),
        "answers_sha256": sha256((out / "drafts.json").read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(device),
        "packages": training_packages(),
        "settings": settings(),
        "counts": {
            arm: summary([r[arm] for r in results]) for arm in ("base", "tuned")
        },
    }
    (out / "writing.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print("Complete", compact(info["counts"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="artifacts/fiction")
    parser.add_argument("--out", default="runs/writing")
    args = parser.parse_args()
    generate(args.adapter, args.out)
