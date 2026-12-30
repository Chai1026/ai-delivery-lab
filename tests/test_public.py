"""Run-to-source consistency, notebook integrity and published example contracts."""

import ast
import hashlib
import json
from pathlib import Path
from unittest import TestCase

from bidkit.demo import CASE, SECOND
from bidkit.protocol import plan
from bidkit.train import source_hash as text_hash
from catalog.product import draft
from catalog.train import source_hash as vision_hash
from scripts.photo import SAMPLES, metadata
from scripts.trace import record

ROOT = Path(__file__).resolve().parents[1]


class PublishedArtifacts(TestCase):
    def test_recipes_and_release(self):
        files = json.loads((ROOT / "release.json").read_text())
        self.assertEqual(len(files), 3)
        self.assertEqual(
            {f["name"] for f in files}, {"amend-lora.zip", "search-lora.zip", "catalog-lora.zip"}
        )
        for row in files:
            self.assertRegex(row["sha256"], r"^[a-f0-9]{64}$")
            self.assertTrue(0 < row["size"] < 16 * 2**20)
        for name in ("amend", "search", "catalog"):
            run = record(name)
            self.assertEqual(run["source_sha256"], vision_hash() if name == "catalog" else text_hash())
            self.assertEqual(run["steps"], sum(entry["span"] for entry in run["log"]))
            self.assertEqual(run["changed_projections"] * 2, run["tensors"])
            self.assertGreater(run["lora_B_l2"], 0)

    def test_published_tender_inputs_and_outputs(self):
        for name, scenario in (("bridge", CASE), ("equipment", SECOND)):
            result = json.loads((ROOT / "docs/examples" / (name + ".json")).read_text(encoding="utf8"))
            self.assertEqual(result["原始输入"], scenario)
            rows = plan(scenario, result["模型原始回答"])
            for expected, actual in zip(rows, result["核对清单"], strict=True):
                self.assertEqual(expected, {k: actual[k] for k in expected})

    def test_listing_examples(self):
        for sample in SAMPLES:
            entry = metadata(sample)
            self.assertEqual(entry["sample"], sample)
            self.assertLess(entry["source"]["length"], 65536)
            self.assertRegex(entry["source"]["sha256"], r"^[a-f0-9]{64}$")
            reply = entry["result"].copy()
            raw = reply.pop("模型原始回答")
            self.assertEqual(draft(raw), reply)
        rug = metadata("rug")["result"]["模型原始回答"]
        self.assertIsNone(draft(rug, {"色系": "灰色"})["建议品名"])

    def test_notebook_pin_and_syntax(self):
        h = hashlib.sha256()
        paths = [p for sub in ("bidkit", "catalog", "scripts") for p in (ROOT / sub).glob("*.py")]
        paths.extend([ROOT / "requirements.txt", ROOT / "release.json"])
        for path in sorted(paths):
            h.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
        for name in ("tender", "catalog"):
            note = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf8"))
            code = ["".join(c["source"]) for c in note["cells"] if c["cell_type"] == "code"]
            self.assertIn(h.hexdigest(), code[0])
            self.assertTrue(all(not c.get("outputs") for c in note["cells"]))
            for src in code:
                ast.parse(src)
