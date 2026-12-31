"""Create or fetch the v1.1.0 fiction adapter. Never extract arbitrary archive paths."""

import argparse
import io
import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from bidkit.models import gpu

from .protocol import MODULES, N_TRAIN, RANK, ROOT, source_hash
from .task import BASE, REVISION

NAME = "fiction-lora.zip"
PUBLIC = "https://github.com/Chai1026/ai-delivery-lab/releases/download/v1.1.0/" + NAME
PAYLOAD = ("adapter_config.json", "adapter_model.safetensors", "run.json")
DOCS = {
    "MODEL_CARD.md": "fiction/MODEL_CARD.md",
    "books.json": "fiction/books.json",
    "Apache-2.0.txt": "docs/Apache-2.0.txt",
}
LIMIT = 32 * 2**20
HERE = Path(__file__).parent


def fingerprint(data):
    return sha256(data).hexdigest()


def check_members(files):
    record = json.loads(files["run.json"])
    config = json.loads(files["adapter_config.json"])
    if (
        record["task"] != "fiction"
        or record["base"] != BASE
        or record["revision"] != REVISION
        or record["source_sha256"] != source_hash()
        or record["examples"] != N_TRAIN
        or record["steps"] != record["log"][-1]["step"]
        or record["steps"] != sum(row["span"] for row in record["log"])
        or record["lora_B_l2"] <= 0
        or record["changed_projections"] != 36 * len(MODULES)
        or config["base_model_name_or_path"] != BASE
        or config["revision"] != REVISION
        or config["r"] != RANK
        or config["peft_type"] != "LORA"
        or set(config["target_modules"]) != set(MODULES)
    ):
        raise ValueError("unexpected weights or training configuration")
    for name in PAYLOAD[:2]:
        if fingerprint(files[name]) != record["files"][name]:
            raise ValueError("adapter hash mismatch")
    for name, path in DOCS.items():
        if files[name] != (ROOT / path).read_bytes():
            raise ValueError("different model card or credits")


def package(folder, dest):
    files = {name: (Path(folder) / name).read_bytes() for name in PAYLOAD}
    files.update({name: (ROOT / path).read_bytes() for name, path in DOCS.items()})
    check_members(files)
    if sum(map(len, files.values())) > LIMIT:
        raise ValueError("unexpected package size")
    path = Path(dest) / NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "x") as archive:
        for name, data in files.items():
            entry = ZipInfo("fiction/" + name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED)
    return {"name": NAME, "size": path.stat().st_size, "sha256": fingerprint(path.read_bytes())}


def validate_pin(pin):
    if (
        pin["name"] != NAME
        or not 0 < pin["size"] <= LIMIT
        or not re.fullmatch("[0-9a-f]{64}", pin["sha256"])
    ):
        raise ValueError("invalid fiction release metadata")


def verify(raw, pin):
    validate_pin(pin)
    if len(raw) != pin["size"] or fingerprint(raw) != pin["sha256"]:
        raise ValueError("corrupt or unexpected archive")
    expected = (*PAYLOAD, *DOCS)
    with ZipFile(io.BytesIO(raw)) as archive:
        if (
            sorted(archive.namelist()) != sorted("fiction/" + n for n in expected)
            or sum(f.file_size for f in archive.infolist()) > LIMIT
        ):
            raise ValueError("unsafe archive layout")
        files = {name: archive.read("fiction/" + name) for name in expected}
    if files["run.json"] != (ROOT / "docs/training/fiction.json").read_bytes():
        raise ValueError("mismatched training record")
    check_members(files)
    return files


def retrieve(pin):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util import Retry

    validate_pin(pin)
    raw = bytearray()
    with requests.Session() as http:
        http.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
                )
            ),
        )
        with http.get(PUBLIC, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(262144):
                raw.extend(chunk)
                if len(raw) > pin["size"]:
                    raise ValueError("oversized response")
    return verify(raw, pin)


def fetch(dest="artifacts"):
    gpu()
    pin = json.loads((HERE / "release.json").read_text(encoding="utf8"))
    validate_pin(pin)
    dest = Path(dest)
    target = dest / "fiction"
    if target.exists() or target.is_symlink():
        expected = set(PAYLOAD) | set(DOCS)
        if (
            target.is_symlink()
            or not target.is_dir()
            or {f.name for f in target.iterdir()} != expected
            or not all(f.is_file() and not f.is_symlink() for f in target.iterdir())
            or sum(f.stat().st_size for f in target.iterdir()) > LIMIT
        ):
            raise FileExistsError("Use a new directory for the published adapter")
        files = {n: (target / n).read_bytes() for n in expected}
        if files["run.json"] != (ROOT / "docs/training/fiction.json").read_bytes():
            raise FileExistsError("A different training run exists here")
        check_members(files)
        return target
    files = retrieve(pin)
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        new = Path(tmp) / "fiction"
        new.mkdir()
        for name, data in files.items():
            (new / name).write_bytes(data)
        new.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "fetch"))
    parser.add_argument("--adapter", default="artifacts/fiction")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.action == "pack":
        print(json.dumps(package(args.adapter, args.out or "releases")))
    else:
        print("Verified", fetch(args.out or "artifacts"))
