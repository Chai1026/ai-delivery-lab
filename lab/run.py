"""Command line entry point. Replays never write to the published reports directory."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

from .data import ROOT, prepare


def main():
    p = argparse.ArgumentParser(description="AI delivery lab: train and freeze one release review")
    p.add_argument("--task", default="all", choices=["all", "vision", "routing"])
    p.add_argument("--cache", type=Path, default=ROOT / ".cache")
    p.add_argument("--out", type=Path, default=ROOT / ".runs")
    p.add_argument("--offline", action="store_true", help="require an already verified cache")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = p.parse_args()
    out = args.out.resolve()
    if out == ROOT / "reports" or (ROOT / "reports") in out.parents:
        p.error("Use a separate directory to preserve the original evidence")
    out.mkdir(parents=True, exist_ok=True)
    for task in ["routing", "vision"] if args.task == "all" else [args.task]:
        print(f"Checking {task} inputs...", flush=True)
        paths = prepare(task, args.cache, args.offline)
        if task == "routing":
            from .routing import train

            data = train(paths, out)
            libraries = ["numpy", "scipy", "scikit-learn"]
        else:
            from .vision import train

            data = train(paths, out, args.device)
            libraries = ["numpy", "torch", "Pillow"]
        data["versions"] = {
            "python": sys.version.split()[0],
            **{lib: version(lib) for lib in libraries},
        }
        (out / f"{task}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for name, row in data["models"].items():
            print(name, "cutoff", row["cutoff"], "test", row["test"], flush=True)


if __name__ == "__main__":
    main()
