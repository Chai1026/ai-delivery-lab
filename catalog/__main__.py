"""Build a draft from one authorised furniture photo in a CUDA notebook."""

from pathlib import Path
import argparse
import json
from bidkit.protocol import read_json
from .product import validate_facts
from .vision import Catalogue


def main():
    from PIL import Image

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--weights", default="artifacts/catalog")
    p.add_argument("--facts", help="Optional JSON with merchant-approved fields")
    p.add_argument("--out", help="New JSON file. Defaults to stdout")
    args = p.parse_args()
    if args.out and Path(args.out).exists():
        p.error("--out already exists")
    fields = validate_facts(
        read_json(Path(args.facts).read_text(encoding="utf-8-sig")) if args.facts else {}
    )
    with Image.open(args.image) as target:
        result = Catalogue(args.weights).describe(target, fields)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        with Path(args.out).open("x", encoding="utf8") as handle:
            handle.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
