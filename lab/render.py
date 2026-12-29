"""Generate a standalone review without a backend. No third-party scripts or CDN."""

import argparse
from base64 import b64encode
from bisect import bisect_left
from html import escape
import json
from pathlib import Path

from .check import CASES, DEFAULT, check_route, check_vision, report

ROOT = Path(__file__).resolve().parents[1]


def thresholds(end, selected):
    # Include the exact frozen cutoff. Do not round before comparing scores.
    return sorted({end * i / 200 for i in range(201)} | {selected})


def visual(r, buckets):
    series = {}
    for m, model in r["models"].items():
        scores = [sorted(buckets[m, "test", k].values()) for k in CASES]
        cut = model["cutoff"]
        grid = thresholds(1, cut)
        values = [[len(row) - bisect_left(row, x) for row in scores] for x in grid]
        series[m] = dict(grid=grid, values=values, fixed=grid.index(cut))
    for item in r["examples"]:
        item["scores"] = {m: buckets[m, "test", item["case"]][item["id"]] for m in series}
    return dict(data=r, series=series)


def routes(r, buckets):
    series = {}
    for m, model in r["models"].items():
        scores = sorted((gap, y == pred) for gap, y, pred in buckets[m, "test"].values())
        cut = model["cutoff"]
        gaps = [x for x, good in scores]
        bad = sorted(x for x, good in scores if not good)
        grid = thresholds(gaps[-1] + 0.001, cut)
        values = [[len(gaps) - bisect_left(gaps, x), len(bad) - bisect_left(bad, x)] for x in grid]
        series[m] = dict(grid=grid, values=values, fixed=grid.index(cut))
    return dict(data=r, series=series)


def build(folder):
    resources = ROOT / "web"
    raw = (folder / "pairs.png").read_bytes()
    payload = dict(
        vision=visual(report(folder, "vision"), check_vision(folder)),
        routing=routes(report(folder, "routing"), check_route(folder)),
    )
    if (folder / "lora.json").is_file():
        comparison = routes(report(folder, "lora"), check_route(folder, "lora"))
        tuning = comparison["data"]
        if tuning["audit"] != payload["routing"]["data"]["audit"]:
            raise ValueError("LoRA and SVM splits do not agree")
        payload["routing"]["data"]["models"].update(tuning["models"])
        payload["routing"]["series"].update(comparison["series"])
    content = (resources / "review.html").read_text(encoding="utf-8")
    tokens = {
        "CSS": (resources / "review.css").read_text(encoding="utf-8"),
        "JS": (resources / "review.js").read_text(encoding="utf-8"),
        "DATA": json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
        "PAIRS": b64encode(raw).decode("ascii"),
        "NOTICE": escape((ROOT / "docs" / "Fashion-MNIST-LICENSE.txt").read_text(encoding="utf-8")),
    }
    for key, value in tokens.items():
        content = content.replace("@@" + key + "@@", value)
    return content


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEFAULT)
    args = p.parse_args()
    dest = args.folder / "review.html"
    dest.write_text(build(args.folder), encoding="utf-8")
    print("Wrote", dest)


if __name__ == "__main__":
    main()
