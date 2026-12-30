"""Render the published examples again with the adapters you select."""

import argparse
import json
from pathlib import Path

from bidkit.assistant import Assistant
from bidkit.demo import ARCHIVE, CASE, SECOND
from bidkit.export import write_draft
from catalog.vision import Catalogue
from .photo import SAMPLES, image, metadata


def tender_run(weights, output):
    model = Assistant(weights)
    for key, case in (("bridge", CASE), ("equipment", SECOND)):
        result = model.review(case, ARCHIVE)
        write_draft(result, output / key)
        print(key, result["模型原始回答"])
        for row in result["核对清单"]:
            candidates = [item["材料编号"] for item in row["候选材料"]]
            print(
                " ",
                row["补遗编号"],
                row["动作建议"],
                row["原条款编号"],
                candidates,
                row["复核提示"] or "",
            )


def catalog_run(weights, output):
    model = Catalogue(Path(weights) / "catalog")
    for key in SAMPLES:
        source = metadata(key)["source"]
        result = model.describe(image(key))
        entry = {"sample": key, "source": source, "result": result}
        (output / f"{key}.json").write_text(
            json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        print(key, source["photo"], result["模型原始回答"], result["状态"])
    print("Photos © Amazon.com, Amazon Berkeley Objects · CC BY 4.0 · see NOTICE.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("tender", "catalog"))
    p.add_argument("--weights", default="artifacts")
    p.add_argument("--out", required=True, help="a fresh directory in the cloud session")
    args = p.parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=False)
    run = tender_run if args.task == "tender" else catalog_run
    run(args.weights, output)


if __name__ == "__main__":
    main()
