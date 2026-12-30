"""Verify pinned training source and reproduce the simulated stream in RAM."""

from collections import Counter
from hashlib import sha256
import json
from random import Random
from pathlib import Path

from bidkit.config import AMEND, SEARCH
from bidkit.protocol import compact, plan
from bidkit.simulate import amendment, retrieval_group
from bidkit.train import source_hash as text_hash
from catalog.prepare import ARCHIVES
from catalog.train import source_hash as vision_hash
from catalog.vision import BASE, REVISION

ROOT = Path(__file__).resolve().parents[1]


def record(name):
    return json.loads((ROOT / "docs" / "training" / (name + ".json")).read_text(encoding="utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_run(name, base, revision, digest):
    run = record(name)
    require((run["task"], run["base"], run["revision"]) == (name, base, revision), "wrong recipe")
    require(run["source_sha256"] == digest, "training source has changed")
    require(run["tensors"] == 2 * run["changed_projections"] > 0, "incomplete LoRA")
    require(run["lora_B_l2"] > 0, "zero update")
    count = 0
    for row in run["log"]:
        count += row["span"]
        require(count == row["step"], "non-contiguous training log")
    require(count == run["steps"], "unfinished training")
    print(f"{name}: {run['steps']} steps | {run['trainable']:,} trainable | {run['device']}")
    return run


def replay(recipe):
    run = check_run(recipe.name, recipe.model, recipe.revision, text_hash())
    rng = Random(run["seed"])
    schedule = sha256()
    distinct = set()
    actions = Counter()
    n = run["batch"]
    for _ in range(run["steps"] * run["gradient_accumulation"]):
        if recipe == AMEND:
            batch = [amendment(rng) for _ in range(n)]
            for case, answer in batch:
                distinct.add(sha256(compact(case).encode()).digest())
                for row in plan(case, compact(answer)):
                    pair = answer[row["补遗编号"]]
                    require(pair == [row["动作建议"], row["原条款编号"]], "invalid simulation")
                    actions[pair[0]] += 1
        else:
            batch = retrieval_group(rng, n)
        schedule.update((compact(batch) + "\n").encode())
    require(run["examples"] == run["steps"] * run["gradient_accumulation"] * n, "count mismatch")
    require(schedule.hexdigest() == run["training_stream_sha256"], "training stream has changed")
    if recipe == AMEND:
        print(
            f"  {len(distinct)} different input groups | {sum(actions.values())} updates", dict(actions)
        )
    else:
        print(f"  {run['examples']} query instances, {3 * n} passages per batch")
    return schedule.hexdigest()


def check_vision(cache=None):
    run = check_run("catalog", BASE, REVISION, vision_hash())
    require({k: v[1] for k, v in ARCHIVES.items()} == run["archives"], "changed source archive pins")
    require(
        sum(run["classes"].values()) == sum(run["colors"].values()) == run["unique_images"],
        "image totals",
    )
    require(run["examples"] == run["unique_images"] * run["epochs_planned"], "not all images visited")
    if cache:
        index = (Path(cache) / "selected.json").read_bytes()
        require(sha256(index).hexdigest() == run["index_sha256"], "different photo selection")
        print("  Verified image index from the prepared cloud cache")
    print(f"  {run['unique_images']} unique training images, {run['reserved']} reserved")
    return run["index_sha256"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", help="Optional existing cloud folder with a freshly prepared selected.json"
    )
    args = parser.parse_args()
    for task in (AMEND, SEARCH):
        replay(task)
    check_vision(args.cache)
