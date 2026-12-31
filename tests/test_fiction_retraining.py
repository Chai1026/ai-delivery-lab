"""Cross-check both published notebook runs against the archived evidence, offline."""

import json
import unittest
from datetime import datetime
from hashlib import sha256

from fiction.protocol import ROOT
from fiction.task import assess


def read(path):
    return json.loads((ROOT / path).read_bytes())


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


class ReproductionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = read("docs/training/fiction.json")
        cls.second = read("docs/retraining/fiction.json")
        cls.proof = read("docs/retraining/fiction-verification.json")

    def test_two_notebook_modes_and_edits(self):
        reuse, refit = self.proof["reuse"], self.proof["retraining"]
        self.assertEqual(self.proof["release"], "v1.1.0")
        for run, mode in [(reuse, "试用已训练模型"), (refit, "重新训练")]:
            self.assertEqual(run["notebook_mode"], mode)
            self.assertEqual(run["notebook_sha256"], digest("notebooks/fiction.ipynb"))
        self.assertEqual(
            reuse["first_pair_text_matches"], {"base": True, "tuned": True}
        )
        for name, action in [("append", "续写下一段"), ("rewrite", "重写末段")]:
            edit = reuse[name]
            self.assertEqual(edit["action"], action)
            self.assertTrue(edit["prior_paragraphs_unchanged"])
            self.assertEqual(edit["paragraphs_including_opening"], 3)
            self.assertGreater(edit["new_text_chars"], 0)
        self.assertTrue(reuse["undo_restored_first_append"])
        events = [
            self.first["finished_utc"],
            reuse["started_utc"],
            reuse["finished_utc"],
            refit["started_utc"],
            self.second["start_utc"],
            self.second["finished_utc"],
            refit["finished_utc"],
            self.proof["verified_utc"],
        ]
        times = [datetime.fromisoformat(d) for d in events]
        self.assertEqual(sorted(set(times)), times)

    def test_public_weights_replay_all_pairs(self):
        outputs = (("comparison", "fiction"), ("writing", "drafts"))
        for mode, file in outputs:
            with self.subTest(mode=mode):
                repeat = self.proof["repeated_" + mode]
                answers = f"docs/examples/{file}.json"
                report = f"docs/fiction-{mode}.json"
                self.assertEqual(repeat["examples"], len(read(answers)))
                self.assertEqual(repeat["same_texts"], {"base": 24, "tuned": 24})
                self.assertTrue(repeat["same_answers_file"])
                self.assertTrue(repeat[f"same_{mode}_file"])
                self.assertEqual(repeat["answers_sha256"], digest(answers))
                self.assertEqual(repeat[mode + "_sha256"], digest(report))
                self.assertEqual(read(report)["answers_sha256"], digest(answers))

    def test_retraining_uses_the_same_inputs_and_recipe(self):
        refit = self.proof["retraining"]
        self.assertEqual(refit["run_sha256"], digest("docs/retraining/fiction.json"))
        keys = set(refit["same_input_and_settings"])
        self.assertTrue(
            {
                "base",
                "revision",
                "data",
                "order_sha256",
                "source_sha256",
                "seed",
                "modules",
                "trainable",
                "rank",
                "steps",
                "batch",
                "gradient_accumulation",
                "learning_rate",
                "supervised_tokens",
            }
            <= keys
        )
        for key in keys | {"device", "packages", "python"}:
            self.assertEqual(self.first[key], self.second[key], key)
        run = self.second
        self.assertEqual(run["device"], self.proof["hardware"])
        self.assertEqual(run["changed_projections"], 144)
        self.assertEqual(run["skipped_overflows"], 0)
        self.assertGreater(run["lora_B_l2"], 0)
        self.assertEqual(sum(e["span"] for e in run["log"]), run["steps"])
        self.assertEqual(run["log"][-1]["step"], 256)
        seconds = (
            datetime.fromisoformat(run["finished_utc"])
            - datetime.fromisoformat(run["start_utc"])
        ).total_seconds()
        self.assertAlmostEqual(seconds, run["log"][-1]["seconds"], delta=2)
        name = "adapter_model.safetensors"
        self.assertEqual(
            self.first["files"][name] == run["files"][name], refit["same_weights_file"]
        )

    def test_retrained_first_pair_matches_the_recorded_outcome(self):
        reference = read("docs/examples/drafts.json")[0]
        refit = self.proof["retraining"]
        actual = refit["regenerated_pair"]
        first_text, second_text = reference["tuned"]["text"], actual["tuned"]["text"]
        self.assertEqual(first_text[:64], second_text[:64])
        self.assertNotEqual(first_text[64], second_text[64])
        notes = (ROOT / "docs/retraining/README.md").read_text(encoding="utf-8")
        excerpts = [
            line.split("|")[2].strip()
            for line in notes.splitlines()
            if line.startswith("| [") and "| 说罢，" in line
        ]
        for excerpt, text in zip(excerpts, (first_text, second_text), strict=True):
            self.assertIn(excerpt, text)
        for key in ("opening", "line"):
            self.assertEqual(reference[key], actual[key])
        for arm in ("base", "tuned"):
            text = actual[arm]["text"]
            self.assertEqual(
                actual[arm]["checks"], assess(actual["opening"], actual["line"], text)
            )
            self.assertEqual(
                text == reference[arm]["text"], refit["first_pair_text_matches"][arm]
            )
