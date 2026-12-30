"""Exercise the package reader with in-memory placeholders, never real weights."""

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from scripts.fetch import complete, verified_zip
from scripts.pack import CREDITS, PAYLOAD


def example_package(extra=None):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in (*CREDITS, *PAYLOAD):
            archive.writestr("search/" + name, b"stub")
        if extra:
            archive.writestr(extra, b"ignored")
    raw = buffer.getvalue()
    return raw, dict(name="search-lora.zip", size=len(raw), sha256=hashlib.sha256(raw).hexdigest())


class ReleaseTests(TestCase):
    def test_damage_and_path_rejected(self):
        raw, pin = example_package()
        with self.assertRaisesRegex(ValueError, "corrupt"):
            verified_zip(raw[:-1], "search", pin)
        with self.assertRaisesRegex(ValueError, "corrupt"):
            verified_zip(raw, "search", {**pin, "sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "unknown"):
            verified_zip(raw, "catalog", pin)
        for path in ("../outside", "search/README.md", "/tmp/unwanted"):
            raw, pin = example_package(path)
            with self.assertRaisesRegex(ValueError, "archive layout"):
                verified_zip(raw, "search", pin)

    def test_record_is_pinned_separately_from_archive(self):
        raw, pin = example_package()
        with self.assertRaisesRegex(ValueError, "published run"):
            verified_zip(raw, "search", pin)

    def test_protect_existing_work(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("scripts.fetch.ROOT", root):
                self.assertFalse(complete(root, "search"))
                ref = root / "docs/training/search.json"
                ref.parent.mkdir(parents=True)
                ref.write_text(json.dumps({"files": {"example": "0" * 64}}))
                (root / "search").mkdir()
                with self.assertRaises(FileExistsError):
                    complete(root, "search")
                (root / "search/run.json").write_bytes(ref.read_bytes())
                with self.assertRaisesRegex(ValueError, "missing"):
                    complete(root, "search")
