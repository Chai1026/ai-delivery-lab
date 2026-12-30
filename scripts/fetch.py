"""Fetch a verified set of adapters into a cloud runtime. Never fetch base models here."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from bidkit.models import gpu
from .pack import CREDITS, PAYLOAD, ROOT

BUNDLES = {"tender": ("amend", "search"), "catalog": ("catalog",)}
RELEASE = "https://github.com/Chai1026/ai-delivery-lab/releases/download/v1.0.0/"
LIMIT = 16 * 2**20


def verified_zip(raw, recipe, pin):
    if recipe not in BUNDLES["tender"] + BUNDLES["catalog"] or pin["name"] != recipe + "-lora.zip":
        raise ValueError("unknown file")
    if len(raw) != pin["size"] or len(raw) > LIMIT or sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError("corrupt or unexpected adapter package")
    expected = [f"{recipe}/{name}" for name in (*PAYLOAD, *CREDITS)]
    with ZipFile(io.BytesIO(raw)) as z:
        if sorted(z.namelist()) != sorted(expected) or sum(i.file_size for i in z.infolist()) > LIMIT:
            raise ValueError("unrecognised archive layout")
        # Read only literal names. No member controls a path or its permissions.
        files = {name: z.read(f"{recipe}/{name}") for name in (*PAYLOAD, *CREDITS)}
    record = (ROOT / "docs/training" / f"{recipe}.json").read_bytes()
    if files["run.json"] != record:
        raise ValueError("the model does not match the published run")
    meta = json.loads(record)
    for name in PAYLOAD[:2]:
        if sha256(files[name]).hexdigest() != meta["files"][name]:
            raise ValueError(f"invalid member: {name}")
    return files


def download(recipe, pin):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util import Retry

    if pin["name"] != recipe + "-lora.zip" or not 0 < pin["size"] <= LIMIT:
        raise ValueError("unexpected release metadata")
    raw = bytearray()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        with session.get(RELEASE + pin["name"], stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(256 * 1024):
                raw.extend(chunk)
                if len(raw) > pin["size"]:
                    raise ValueError("oversized download")
    return verified_zip(raw, recipe, pin)


def complete(directory, recipe):
    folder = directory / recipe
    if not folder.exists():
        return False
    record = (ROOT / "docs/training" / f"{recipe}.json").read_bytes()
    if not (folder / "run.json").is_file() or (folder / "run.json").read_bytes() != record:
        raise FileExistsError(f"{folder} contains another run. Set --out to a new directory")
    for name, digest in json.loads(record)["files"].items():
        if not (folder / name).is_file() or sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"different or missing adapter: {folder / name}. Use a fresh --out")
    return True


def fetch(bundle, directory):
    gpu()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pins = {r["name"]: r for r in json.loads((ROOT / "release.json").read_text())}
    for recipe in BUNDLES[bundle]:
        if complete(directory, recipe):
            print("Already verified", recipe)
            continue
        pin = pins[recipe + "-lora.zip"]
        files = download(recipe, pin)
        with TemporaryDirectory(dir=directory) as temp:
            folder = Path(temp) / recipe
            folder.mkdir()
            for name, raw in files.items():
                dest = folder / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
            folder.rename(directory / recipe)
        print("Verified", recipe, pin["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", choices=sorted(BUNDLES))
    p.add_argument("--out", default="artifacts")
    args = p.parse_args()
    fetch(args.bundle, args.out)
