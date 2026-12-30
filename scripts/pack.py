"""Build a minimal adapter archive directly from a completed cloud run."""

from pathlib import Path
import argparse
import hashlib
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("search", "amend", "catalog")
PAYLOAD = ("adapter_config.json", "adapter_model.safetensors", "run.json")
CREDITS = ("NOTICE.md", "LICENSE", "docs/Apache-2.0.txt", "docs/BGE-MIT.txt")


def pack(weights, out, name):
    folder = Path(weights) / name
    if name not in NAMES:
        raise ValueError("unexpected recipe")
    config = json.loads((folder / "adapter_config.json").read_text())
    meta = json.loads((folder / "run.json").read_text())
    if meta["task"] != name or meta["log"][-1]["step"] != meta["steps"]:
        raise ValueError("incomplete run")
    if config["base_model_name_or_path"] != meta["base"] or config["revision"] != meta["revision"]:
        raise ValueError("base model mismatch")
    Path(out).mkdir(exist_ok=True, parents=True)
    dest = Path(out) / (name + "-lora.zip")
    with ZipFile(dest, "x") as z:
        for item in (*PAYLOAD, *CREDITS):
            raw = ((folder if item in PAYLOAD else ROOT) / item).read_bytes()
            if item in PAYLOAD[:2] and hashlib.sha256(raw).hexdigest() != meta["files"][item]:
                raise ValueError("model hash mismatch")
            key = ZipInfo(f"{name}/{item}", date_time=(1980, 1, 1, 0, 0, 0))
            key.external_attr = 0o100644 << 16
            z.writestr(key, raw, compress_type=ZIP_DEFLATED)
    return {
        "name": dest.name,
        "size": dest.stat().st_size,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=NAMES)
    p.add_argument("--weights", default="artifacts")
    p.add_argument("--out", default="releases")
    a = p.parse_args()
    print(json.dumps(pack(a.weights, a.out, a.name)))
