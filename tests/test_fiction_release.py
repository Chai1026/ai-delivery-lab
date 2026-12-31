"""Verify the published fiction experiment without downloading a model or any novel."""

import ast
import json
import math
import unittest
from hashlib import sha256

from fiction.bundle import NAME, validate_pin
from fiction.compare import EXPERIMENT, summary
from fiction.corpus import BOOKS, GAP
from fiction.protocol import (
    EFFECTIVE_BATCH,
    MODULES,
    N_TEST,
    N_TRAIN,
    ROOT,
    source_hash,
)
from fiction.task import BASE, REVISION, SEED, assess, digest
from fiction.write import GREEDY, PROMPTS
from notebooks.build_fiction import OUTPUT, build


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class ReleasedFiction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_info = read("docs/training/fiction.json")
        cls.pairs = read("docs/examples/fiction.json")
        cls.comp = read("docs/fiction-comparison.json")

    def test_recipe_and_optimization(self):
        r = self.run_info
        self.assertEqual((BASE, REVISION, SEED), (r["base"], r["revision"], r["seed"]))
        self.assertEqual(source_hash(), r["source_sha256"])
        self.assertEqual(N_TRAIN, r["examples"])
        self.assertEqual(r["batch"] * r["gradient_accumulation"], EFFECTIVE_BATCH)
        self.assertEqual(r["steps"] * EFFECTIVE_BATCH, N_TRAIN * r["epochs"])
        self.assertEqual(r["changed_projections"], 36 * len(MODULES))
        self.assertEqual(r["tensors"], r["changed_projections"] * 2)
        self.assertGreater(r["lora_B_l2"], 0)
        self.assertEqual(r["trainable"], 5898240)
        count = 0
        for entry in r["log"]:
            count += entry["span"]
            self.assertEqual(entry["step"], count)
            self.assertTrue(all(math.isfinite(v) for v in entry.values()))
        self.assertEqual(count, r["steps"])

    def test_source_books_and_held_out(self):
        report, held = self.run_info["data"], self.comp["held_out"]
        for split, n in (("train", N_TRAIN), ("test", N_TEST)):
            books = {str(b["id"]) for b in BOOKS if b["split"] == split}
            self.assertEqual(set(report[split]["books"]), books)
            self.assertEqual(sum(report[split]["books"].values()), n)
            self.assertEqual(report[split]["examples"], n)
        for name, expected in report["test"].items():
            self.assertEqual(held[name], expected)
        self.assertEqual((held["shared_han_window"], held["matches"]), (GAP, 0))
        for key in "full", "excluding_line_and_eos":
            self.assertEqual(held["base"][key]["tokens"], held["tuned"][key]["tokens"])
            for arm in ("base", "tuned"):
                dist = held[arm][key]
                self.assertGreater(dist["tokens"], 0)
                self.assertAlmostEqual(
                    math.log(dist["perplexity"]), dist["mean_nll"], places=5
                )
        self.assertLess(
            held["tuned"]["excluding_line_and_eos"]["tokens"],
            held["tuned"]["full"]["tokens"],
        )

    def test_all_pairs_and_counts(self):
        c = self.comp
        self.assertEqual(c["comparison_sha256"], source_hash(EXPERIMENT))
        self.assertEqual(
            c["adapter_sha256"], self.run_info["files"]["adapter_model.safetensors"]
        )
        self.assertEqual(c["prompts_sha256"], digest(PROMPTS))
        self.assertEqual(c["decode"], GREEDY)
        answers = (ROOT / "docs/examples/fiction.json").read_bytes()
        self.assertEqual(c["answers_sha256"], sha256(answers).hexdigest())
        counts = c["original_prompts"]
        self.assertEqual((len(self.pairs), counts["unique_openings"]), (24, 20))
        for pair, prompt in zip(self.pairs, PROMPTS, strict=True):
            self.assertEqual({k: pair[k] for k in prompt}, prompt)
            for arm in ("base", "tuned"):
                output = pair[arm]
                self.assertEqual(
                    assess(pair["opening"], pair["line"], output["text"]),
                    output["checks"],
                )
                self.assertTrue(0 < output["tokens"] <= GREEDY["max_new_tokens"])
                self.assertIsInstance(output["training_match_18"], bool)
        for arm in ("base", "tuned"):
            self.assertEqual(counts[arm], summary([row[arm] for row in self.pairs]))

    def test_release_and_notebook(self):
        pin = read("fiction/release.json")
        validate_pin(pin)
        self.assertEqual(pin["name"], NAME)
        self.assertEqual(build(), OUTPUT.read_text(encoding="utf-8"))
        cells = [cell for cell in read(OUTPUT)["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(cells), 3)
        for cell in cells:
            ast.parse("".join(cell["source"]))
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
        self.assertFalse(any((ROOT / "fiction").rglob("*.safetensors")))


if __name__ == "__main__":
    unittest.main()
