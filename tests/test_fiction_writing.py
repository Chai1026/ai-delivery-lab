"""Test repetition control and restoring LoRA scale, with no torch/PEFT dependency."""

import json
import sys
import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fiction.author import NGRAM, ContinuationOnly, draft, scaled
from fiction.compare import summary
from fiction.gallery import FILES, settings
from fiction.protocol import ROOT, source_hash
from fiction.task import assess, digest
from fiction.write import PROMPTS


class GenerationTest(unittest.TestCase):
    def test_prefix_is_visible_to_model_but_exempt_from_repeat_filter(self):
        class Array:
            def __init__(self, values):
                self.values = values
                self.shape = (1, len(values))

            def __getitem__(self, indices):
                return Array(self.values[indices[1]])

        processor = Mock(return_value="after")
        check = ContinuationOnly(7, processor)
        self.assertEqual(
            check(Array([1] * 7 + [2] * (NGRAM - 1)), "unchanged"), "unchanged"
        )
        processor.assert_not_called()
        self.assertEqual(check(Array([1] * 7 + [2] * NGRAM), "before"), "after")
        self.assertEqual(processor.call_args.args[0].values, [2] * NGRAM)

    def test_weights_restore_after_exception(self):
        class Layer:
            def __init__(self):
                self.scaling = {"default": 2.0}

            def set_scale(self, name, value):
                self.scaling[name] = 2.0 * value

        modules = [Layer() for _ in range(144)]
        model = SimpleNamespace(modules=lambda: iter(modules))
        with patch.dict(
            sys.modules, {"peft.tuners.lora.layer": SimpleNamespace(LoraLayer=Layer)}
        ):
            with self.assertRaises(RuntimeError), scaled(model, 0.75):
                self.assertTrue(all(m.scaling["default"] == 1.5 for m in modules))
                raise RuntimeError("cancelled")
            self.assertTrue(all(m.scaling["default"] == 2 for m in modules))
            for bad in (0, 1.01, -1, float("nan")):
                with self.assertRaises(ValueError), scaled(model, bad):
                    pass
            modules.pop()
            with self.assertRaises(ValueError), scaled(model, 1):
                pass

    def test_undo_and_failed_edit_preserve_last_success(self):
        from fiction.workshop import Manuscript

        book = Manuscript()
        prompt = PROMPTS[0]
        source = (None, None, "新开一篇", prompt["opening"], prompt["line"])
        with self.assertRaises(ValueError):
            book.undo()
        with patch(
            "fiction.workshop.draft", return_value={"tuned": {"text": "这是一份旧稿。"}}
        ):
            book.write(*source)
        previous = book.text()
        self.assertIn("旧稿", previous)
        with patch(
            "fiction.workshop.draft", return_value={"tuned": {"text": "改了一个结尾。"}}
        ):
            book.write(None, None, "重写末段", "", prompt["line"])
        self.assertNotIn("旧稿", book.text())
        with (
            patch("fiction.workshop.draft", side_effect=RuntimeError("failed")),
            self.assertRaises(RuntimeError),
        ):
            book.write(*source)
        self.assertIn("改了", book.text())
        book.undo()
        self.assertEqual(book.text(), previous)
        with self.assertRaises(ValueError):
            book.undo()
        self.assertEqual(book.text(), previous)

    def test_feedback_is_only_based_on_visible_conditions(self):
        from fiction.workshop import review

        opening, line = PROMPTS[0]["opening"], PROMPTS[0]["line"]
        text = "沈七道：“" + line + "”" + "不走水路" * 8
        tips = review(
            {"tuned": {"checks": assess(opening, line, text), "ended": False}}
        )
        self.assertTrue(any("开口" in s for s in tips))
        self.assertTrue(any("重复" in s or "反复" in s for s in tips))
        self.assertTrue(any("末句" in s for s in tips))

    def test_development_prompts_are_separate_from_gallery(self):
        table = json.loads((ROOT / "docs/examples/settings.json").read_bytes())
        self.assertEqual(len(table), 9)
        self.assertEqual({item["strength"] for item in table}, {0.55, 0.75, 1.0})
        self.assertEqual(len({(x["opening"], x["strength"]) for x in table}), 9)
        self.assertFalse(
            {x["opening"] for x in table}.intersection({x["opening"] for x in PROMPTS})
        )
        for x in table:
            self.assertEqual(
                x["tuned"]["checks"],
                assess(x["opening"], x["line"], x["tuned"]["text"]),
            )

    def test_default_parameters_and_unmodified_greedy_path(self):
        opened, line = PROMPTS[0]["opening"], PROMPTS[0]["line"]
        with patch("fiction.author.original", return_value={"stage": "raw"}) as raw:
            self.assertEqual(
                draft(None, None, opened, line, creative=False, compare=True),
                {"stage": "raw"},
            )
            raw.assert_called_once_with(
                None, None, opened, line, compare=True, seed=1026
            )
        for options in [
            {"strength": 0},
            {"strength": 1.01},
            {"seed": 2**32},
            {"seed": -1},
        ]:
            with self.assertRaises(ValueError):
                draft(None, None, opened, line, **options)

    def test_saved_workshop_responses_and_sampling_settings(self):
        data = (ROOT / "docs/examples/drafts.json").read_bytes()
        note = json.loads((ROOT / "docs/fiction-writing.json").read_bytes())
        run = json.loads((ROOT / "docs/training/fiction.json").read_bytes())
        self.assertEqual(note["answers_sha256"], sha256(data).hexdigest())
        self.assertEqual(note["source_sha256"], source_hash(FILES))
        self.assertEqual(note["prompts_sha256"], digest(PROMPTS))
        self.assertEqual(note["settings"], settings())
        self.assertEqual(
            note["adapter_sha256"], run["files"]["adapter_model.safetensors"]
        )
        pairs = json.loads(data)
        for prompt, row in zip(PROMPTS, pairs, strict=True):
            self.assertEqual({k: row[k] for k in prompt}, prompt)
            for side in ("base", "tuned"):
                response = row[side]
                check = assess(row["opening"], row["line"], response["text"])
                self.assertEqual(response["checks"], check)
                self.assertIsInstance(response["training_match_18"], bool)
        for side in ("base", "tuned"):
            self.assertEqual(
                note["counts"][side], summary([row[side] for row in pairs])
            )


if __name__ == "__main__":
    unittest.main()
