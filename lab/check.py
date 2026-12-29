"""Recompute the reported counts and validate held-out score tables using only Python."""

import argparse
import csv
from collections import defaultdict
from itertools import groupby
import json
from math import isfinite, nextafter, inf
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "reports"
CASES = ("valid", "substitute", "damage", "color")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def report(folder, task):
    return json.loads((folder / (task + ".json")).read_text(encoding="utf-8"))


def check_route(folder, task="routing"):
    r = report(folder, task)
    names = ("frozen", "lora") if task == "lora" else ("centroid", "svm")
    labels, truth = set(), {}
    buckets = defaultdict(dict)
    for row in rows(folder / f"{task}_scores.csv"):
        name, split, idx = row["model"], row["split"], int(row["id"])
        label, pred, gap = row["actual"], row["predicted"], float(row["margin"])
        labels.add(label)
        group = buckets[name, split]
        require(idx not in group and gap >= 0 and isfinite(gap), "Duplicate ID or invalid margin")
        require(truth.setdefault((split, idx), label) == label, "Labels differ across models")
        group[idx] = (gap, label, pred)
    require(len(labels) == 77 and len(buckets) == 4, "Unexpected route labels or splits")
    if task == "lora":
        frozen = r["models"]["frozen"]["trainable"]
        tuned = r["models"]["lora"]["trainable"]
        require(tuned - frozen == 2 * 2 * r["rank"] * (384 + 384), "Unexpected adapter count")
        if (folder / "routing_scores.csv").is_file():
            original = {
                (e["split"], int(e["id"])): e["actual"]
                for e in rows(folder / "routing_scores.csv")
                if e["model"] == "svm"
            }
            require(truth == original, "The two routing experiments used different labels")
    for name in names:
        model = r["models"][name]
        cut = model["cutoff"]
        if task == "lora":
            curve = model["curve"]
            require(
                len(curve) == r["epochs"] and 1 <= model["best_epoch"] <= len(curve),
                "Invalid tuning curve",
            )
            best_f1 = max(e["validation_macro_f1"] for e in curve)
            require(
                curve[model["best_epoch"] - 1]["validation_macro_f1"] == best_f1
                and model["validation"]["macro_f1"] == best_f1,
                "Wrong validation epoch",
            )
        val = sorted(buckets[name, "validation"].values(), reverse=True)
        accepted = right = 0
        best = nextafter(val[0][0], inf)
        for margin, tied in groupby(val, key=lambda row: row[0]):
            for _, gold, prediction in tied:
                accepted += 1
                right += gold == prediction
            if right * 100 >= 95 * accepted:
                best = margin
        require(cut == best, "Routing cutoff is not the validation optimum")
        for split in ("validation", "test"):
            items = buckets[name, split]
            n = r["audit"][split]
            require(set(items) == set(range(n)), "Missing routing records")
            auto = [(y, pred) for gap, y, pred in items.values() if gap >= cut]
            ok = sum(y == pred for y, pred in auto)
            total_ok = sum(y == pred for _, y, pred in items.values())
            a = len(auto)
            actual_count, pred_count, true_count = (
                defaultdict(int),
                defaultdict(int),
                defaultdict(int),
            )
            for _, y, pred in items.values():
                actual_count[y] += 1
                pred_count[pred] += 1
                true_count[y] += y == pred
            macro = sum(
                2 * true_count[k] / (actual_count[k] + pred_count[k]) for k in labels
            ) / len(labels)
            expected = dict(
                total=n,
                correct=total_ok,
                accuracy=round(total_ok / n, 6),
                macro_f1=round(macro, 6),
                automatic=a,
                mistakes=a - ok,
                review=n - a,
                coverage=round(a / n, 6),
                precision=round(ok / a, 6) if a else None,
                pass_gate=bool(a and 100 * ok >= 95 * a and 10 * a >= 3 * n),
            )
            require(
                all(model[split][key] == value for key, value in expected.items()),
                f"Routing metrics disagree for {name}/{split}",
            )
            if name == "svm" and split == "test":
                q = {row["queue"]: row for row in rows(folder / "queues.csv")}
                require(set(q) == labels, "Missing queues")
                for label, row in q.items():
                    checks = [
                        sum(y == label for _, y, _ in items.values()),
                        sum(pred == label for _, pred in auto),
                        sum(y == pred == label for y, pred in auto),
                        sum(y == label and gap < cut for gap, y, _ in items.values()),
                    ]
                    require(
                        checks
                        == [
                            int(row[k])
                            for k in (
                                "actual",
                                "auto_routed_here",
                                "correct_auto",
                                "review_from_queue",
                            )
                        ],
                        f"Queue counts disagree for {label}",
                    )
    return buckets


def check_vision(folder):
    r = report(folder, "vision")
    buckets = defaultdict(dict)
    classes = {}
    replacements = {}
    for row in rows(folder / "vision_scores.csv"):
        split, case, idx = row["split"], row["case"], int(row["id"])
        values = float(row["cosine"]), float(row["cnn"])
        label = int(row["label"])
        require(case in CASES and 0 <= label < 10, "Unknown image class or case")
        require(
            all(isfinite(v) and (v == -1 or 0 <= v <= 1.0000001) for v in values),
            "Bad visual score",
        )
        require(classes.setdefault((split, idx), label) == label, "Unpaired classes")
        if case == "substitute":
            replacements[split, idx] = int(row["partner"])
        for name, value in zip(("cosine", "cnn"), values):
            group = buckets[name, split, case]
            require(idx not in group, "Duplicate image record")
            group[idx] = value
    require(len(buckets) == 16, "Unexpected image models, splits or cases")
    for (split, i), j in replacements.items():
        require(i != j and classes[split, i] == classes[split, j], "Bad replacement pairing")
    for name in ("cosine", "cnn"):
        model = r["models"][name]
        cut = model["cutoff"]
        best = 0
        for case in CASES[1:]:
            scores = sorted(buckets[name, "validation", case].values(), reverse=True)
            best = max(best, nextafter(scores[len(scores) // 20], inf))
        require(cut == best, "Image cutoff is not the validation optimum")
        for split in ("validation", "test"):
            rates = {}
            for case in CASES:
                row = model[split]["cases"][case]
                group = buckets[name, split, case]
                n = r["audit"][split]
                require(set(group) == set(range(n)), "Missing image records")
                count = sum(x >= cut for x in group.values())
                rates[case] = count / n
                require(
                    (n, count, round(count / n, 6)) == (row["total"], row["accepted"], row["rate"]),
                    f"Image metrics disagree for {name}/{split}/{case}",
                )
            gate = rates["valid"] >= 0.70 and max(rates[x] for x in CASES[1:]) <= 0.05
            require(model[split]["pass_gate"] == gate, "Wrong gate status")
    for sample in r["examples"]:
        value = buckets["cnn", "test", sample["case"]][sample["id"]]
        require(
            value == sample["score"]
            and sample["accepted"] == (value >= r["models"]["cnn"]["cutoff"]),
            "Incorrect illustration",
        )
    return buckets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEFAULT)
    p.add_argument("--task", choices=["all", "vision", "routing", "lora"], default="all")
    args = p.parse_args()
    tasks = [("routing", check_route), ("vision", check_vision)]
    if (
        args.task == "lora"
        or (args.folder / "lora.json").exists()
        or (args.folder / "lora_scores.csv").exists()
    ):
        tasks.append(("lora", lambda d: check_route(d, "lora")))
    for name, check in tasks:
        if args.task in {"all", name}:
            buckets = check(args.folder)
            print(name, "OK:", sum(map(len, buckets.values())), "individual scores checked")


if __name__ == "__main__":
    main()
