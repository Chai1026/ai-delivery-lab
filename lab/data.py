"""Pinned public data. Validate cached bytes before any decompression or parsing."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "datasets.json"
MAX_SIZE = 96 * 1024 * 1024
MODEL_URL = "https://www.modelscope.cn/models/sentence-transformers/all-MiniLM-L6-v2/resolve/"


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read(MAX_SIZE + 1)).hexdigest()


def ensure(entry, cache, offline):
    name = entry["file"]
    url = entry["url"]
    if (
        Path(name).name != name
        or not url.startswith(("https://raw.githubusercontent.com/", MODEL_URL))
        or not url.endswith("/" + name)
    ):
        raise ValueError("Expected a pinned upstream filename")
    mirror = entry.get("mirror")
    if mirror and mirror != "https://storage.googleapis.com/tensorflow/tf-keras-datasets/" + name:
        raise ValueError("Unexpected mirror URL")
    dest = cache / name
    if dest.is_file() and dest.stat().st_size <= MAX_SIZE and digest(dest) == entry["sha256"]:
        return dest
    if offline:
        raise ValueError(f"{name}: missing file or corrupt cache. Run without --offline.")
    for attempt in range(3):
        partial = None
        try:
            with NamedTemporaryFile(dir=cache, delete=False) as tmp:
                partial = Path(tmp.name)
                with urlopen(mirror if mirror and attempt == 1 else url, timeout=90) as response:
                    while block := response.read(256 * 1024):
                        if tmp.tell() + len(block) > MAX_SIZE:
                            raise ValueError(f"{name}: exceeded size limit")
                        tmp.write(block)
            if digest(partial) != entry["sha256"]:
                raise ValueError(f"{name}: SHA-256 check failed")
            partial.replace(dest)
            return dest
        except (OSError, ValueError):
            if attempt == 2:
                raise
            sleep(2**attempt)
        finally:
            if partial:
                partial.unlink(missing_ok=True)


def prepare(task, cache, offline=False):
    entries = json.loads(LOCK.read_text(encoding="utf-8"))
    selected = [e for e in entries if (task == "vision") == e["file"].endswith(".gz")]
    if task not in ("vision", "routing") or len(selected) != (4 if task == "vision" else 3):
        raise ValueError("Unexpected task or incomplete data manifest")
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        return {p.name: p for p in pool.map(lambda e: ensure(e, cache, offline), selected)}


def mini_model(cache, offline):
    """Verify all six model files and keep weights outside version control."""
    entries = json.loads((ROOT / "minilm.json").read_text(encoding="utf-8"))
    expected = {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "model.safetensors",
    }
    if {e["file"] for e in entries} != expected or len(entries) != len(expected):
        raise ValueError("Check MiniLM manifest")
    folder = cache / "minilm"
    folder.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        if not entry["url"].startswith(MODEL_URL):
            raise ValueError("Unexpected model host")
        path = ensure(entry, folder, offline)
        if path.stat().st_size != entry["bytes"]:
            raise ValueError("Bad model size")
    return folder
