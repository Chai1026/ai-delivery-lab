"""Request only one reserved ABO thumbnail using its public byte range."""

import argparse
from hashlib import sha256
import io
import json

from .pack import ROOT
from catalog.prepare import ARCHIVES, ORIGIN

SAMPLES = ("sofa", "lamp", "rug")


def metadata(name):
    if name not in SAMPLES:
        raise ValueError("unknown demonstration")
    return json.loads((ROOT / "docs/examples" / f"{name}.json").read_text(encoding="utf8"))


def image(name):
    import requests
    from PIL import Image

    item = metadata(name)["source"]
    archive = "abo-images-small.tar"
    start = item["offset"]
    length = item["length"]
    end = start + length - 1
    if not 0 < length < 65536 or not 0 <= start <= end < ARCHIVES[archive][0]:
        raise ValueError("invalid photo range")
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    with requests.get(ORIGIN + archive, headers=headers, stream=True, timeout=(15, 45)) as res:
        res.raise_for_status()
        if (
            res.status_code != 206
            or res.headers.get("Content-Range") != f"bytes {start}-{end}/{ARCHIVES[archive][0]}"
        ):
            raise ValueError("expected a partial response; stopping before a full download")
        raw = res.raw.read(length + 1)
    if len(raw) != length or sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError("photo differs from the source")
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGB")


def example(name, weights="artifacts/catalog", facts=None):
    from bidkit.models import gpu
    from catalog.vision import Catalogue

    gpu()
    photo = image(name)
    print(f"ABO {metadata(name)['source']['photo']} · © Amazon.com · CC BY 4.0")
    return Catalogue(weights).describe(photo, facts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", choices=SAMPLES)
    p.add_argument("--weights", default="artifacts/catalog")
    args = p.parse_args()
    print(json.dumps(example(args.sample, args.weights), ensure_ascii=False, indent=2))
