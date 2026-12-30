"""Reproducible, on-cloud preparation of the CC BY 4.0 Amazon Berkeley Objects subset.

No wholesale archive extraction. Never trust member names as filesystem paths.
"""

import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import re
import tarfile

ARCHIVES = {
    "abo-listings.tar": (87480320, "b7f7ceacb328fa5ab6e143b88e1f948443a877cfc95b67ff09c8ebabd50644e3"),
    "abo-images-small.tar": (
        3253381120,
        "b766c6585c0f882bc64b2315171a0f81c020fc2f46204b2781075198367a01a8",
    ),
}
ORIGIN = "https://amazon-berkeley-objects.s3.amazonaws.com/archives/"
CATEGORIES = {
    "CHAIR": "椅子",
    "SOFA": "沙发",
    "OTTOMAN": "脚凳",
    "STOOL_SEATING": "坐凳",
    "TABLE": "桌子",
    "DESK": "桌子",
    "SHELF": "柜架",
    "CABINET": "柜架",
    "LAMP": "灯具",
    "LIGHT_FIXTURE": "灯具",
    "RUG": "地毯",
    "PLANTER": "花盆",
    "PILLOW": "枕垫",
}
COLORS = {
    "black": "黑色",
    "white": "白色",
    "brown": "棕色",
    "gray": "灰色",
    "grey": "灰色",
    "beige": "米色",
    "ivory": "米色",
    "blue": "蓝色",
    "green": "绿色",
    "red": "红色",
    "gold": "金色",
    "silver": "银色",
}
SEED = 1026
CAP = 260


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def acquire(root, name):
    size, expected = ARCHIVES[name]
    path = root / name
    if path.exists():
        if path.stat().st_size != size or sha(path) != expected:
            raise ValueError(f"invalid cache file {path}. Check and remove it before retrying")
        return path
    import requests

    part = root / (name + ".part")
    with requests.get(ORIGIN + name, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with part.open("wb") as handle:
            for chunk in response.iter_content(2**20):
                handle.write(chunk)
                if handle.tell() > size:
                    raise ValueError("unexpected archive size")
    if part.stat().st_size != size or sha(part) != expected:
        raise ValueError(f"unexpected archive: {name}")
    part.replace(path)
    return path


def normalize(item):
    # No item names, seller text, brands or filenames enter the visual model.
    kinds = {v.get("value") for v in item.get("product_type", [])}
    if len(kinds) != 1:
        return None
    category = CATEGORIES.get(next(iter(kinds)))
    if not category:
        return None
    labels = {
        s.lower().strip()
        for field in item.get("color", [])
        if field.get("language_tag", "").startswith("en")
        for s in field.get("standardized_values", [])
        if isinstance(s, str)
    }
    if not labels or labels.difference(COLORS):
        return None
    colors = {COLORS[k] for k in labels}
    if len(colors) != 1:
        return None
    return (category, next(iter(colors)))


def items(path):
    groups = collections.defaultdict(set)
    for_item = collections.defaultdict(set)
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if not member.isfile() or not re.fullmatch(
                r"listings/metadata/listings_\d+\.json\.gz", member.name
            ):
                continue
            with gzip.open(archive.extractfile(member)) as handle:
                for line in handle:
                    item = json.loads(line)
                    key = item.get("main_image_id")
                    info = normalize(item)
                    if not info or not key or not item.get("item_id"):
                        continue
                    groups[key].add(info)
                    for_item[key].add(item["item_id"])
    return {k: (next(iter(g)), sorted(for_item[k])) for k, g in groups.items() if len(g) == 1}


def offsets(path, selected):
    # A single tar scan indexes files. Seek only the selected images later.
    entries = {}
    wanted = {}
    with tarfile.open(path, "r:", stream=True) as archive:
        for member in archive:
            if not member.isfile():
                continue
            if member.name == "images/metadata/images.csv.gz":
                with gzip.open(archive.extractfile(member), "rt", encoding="utf8") as f:
                    for row in csv.DictReader(f):
                        if row["image_id"] in selected:
                            wanted[row["image_id"]] = row["path"]
            elif member.name.startswith("images/small/") and 0 < member.size <= 2**20:
                entries[member.name[13:]] = (member.offset_data, member.size)
    return {ident: entries[path] for ident, path in wanted.items() if path in entries}


def visual_key(image):
    from PIL import Image

    # Conservative near-duplicate grouping, not a guarantee of unique product families.
    px = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).get_flattened_data())
    bits = sum((px[y * 9 + x] > px[y * 9 + x + 1]) << (y * 8 + x) for y in range(8) for x in range(8))
    return f"{bits:016x}"


def prepare(root):
    from PIL import Image

    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    files = {n: acquire(root, n) for n in ARCHIVES}
    selected = items(files["abo-listings.tar"])
    print("Consistent main image labels", len(selected), flush=True)
    path = files["abo-images-small.tar"]
    locations = offsets(path, selected)
    print("Matched images", len(locations), flush=True)
    groups = collections.defaultdict(list)
    ids, digests, images = set(), set(), set()
    with path.open("rb") as stream:
        for photo, (offset, length) in sorted(locations.items(), key=lambda d: d[1][0]):
            (category, color), item_ids = selected[photo]
            stream.seek(offset)
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("truncated image")
            digest = hashlib.sha256(data).hexdigest()
            if ids.intersection(item_ids) or digest in digests:
                continue
            with Image.open(io.BytesIO(data)) as image:
                if max(image.size) > 256 or min(image.size) < 88:
                    continue
                group = visual_key(image)
            if group in images:
                continue
            ids.update(item_ids)
            images.add(group)
            digests.add(digest)
            groups[category].append(
                dict(
                    photo=photo,
                    listing=item_ids[0],
                    category=category,
                    color=color,
                    offset=offset,
                    length=length,
                    sha256=digest,
                    dhash=group,
                )
            )
    rng = random.Random(SEED)
    train, review = [], []
    for category in sorted(groups):
        examples = sorted(groups[category], key=lambda row: row["photo"])
        rng.shuffle(examples)
        n = max(4, round(0.10 * len(examples)))
        review.extend(examples[:n])
        train.extend(examples[n : n + CAP])
    if set(CATEGORIES.values()) != {x["category"] for x in train} or not review:
        raise RuntimeError("missing categories")
    rng.shuffle(train)
    for f in ("sha256", "dhash", "photo", "listing"):
        if {r[f] for r in train}.intersection(r[f] for r in review):
            raise RuntimeError("duplicate item across splits")
    payload = dict(train=train, review=review)
    index = root / "selected.json"
    index.write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")), encoding="utf8"
    )
    print("Training records", len(train), "reserved photos", len(review), "manifest", sha(index))
    print("Category counts", dict(collections.Counter(r["category"] for r in train)))
    print("Color counts", dict(collections.Counter(r["color"] for r in train)))
    return payload


def load_photo(handle, row):
    from PIL import Image

    handle.seek(row["offset"])
    data = handle.read(row["length"])
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("mismatched image bytes")
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


if __name__ == "__main__":
    from bidkit.models import gpu

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    args = p.parse_args()
    gpu()
    prepare(Path(args.cache))
