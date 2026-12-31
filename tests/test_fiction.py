"""Pure Python contract tests, using invented micro-fixtures. No network, weights or book files."""

import functools
import io
import itertools
import json
import operator
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from fiction import bundle
from fiction.compare import scores, summary
from fiction.corpus import (
    BOOKS,
    Scene,
    blocks,
    check_edition,
    clean,
    extract,
    filter_disjoint,
    raw_url,
    signature,
)
from fiction.protocol import batch_rows, prose_mask, schedule
from fiction.task import assess, encode, messages, validate
from fiction.workshop import ACTIONS, compose, context
from fiction.write import PROMPTS, pair, sample_for

OPEN = "日头刚刚下了山，茶铺子里已经没有客人了。小姚把长条凳翻过来，一张张地搭在桌上。屋外有人叩了两声门，跟着又是两声。"
BEFORE = "他不忙开门，蹲下来看了一眼门缝。外面一双草鞋，左边那只还带了一点新泥。小姚提了灯，向着门外问道："
LINE = "你走的究竟是哪条路？"
AFTER = "那人把脚尖往回一缩，恰好踩在墙根那只破了的陶罐上。黑地里一阵脆响，隔壁裁缝家的狗先叫起来。小姚顾不上再问，抽了门闩跑出来。"
TEXT = BEFORE + "“" + LINE + "”" + AFTER


class CharTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, items, *, tokenize, add_generation_prompt):
        if tokenize or not add_generation_prompt:
            raise AssertionError("expected a chat prefix")
        return "".join(item["content"] for item in items) + "回答"

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("duplicate special token")
        return [ord(c) for c in text]

    def __call__(self, text, **kwargs):
        return {
            "input_ids": self.encode(text, add_special_tokens=False),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


class EditionTests(unittest.TestCase):
    def test_immutable_six_sources_and_fourth_author_separated(self):
        self.assertEqual(len({b["id"] for b in BOOKS}), 6)
        self.assertEqual({b["split"] for b in BOOKS}, {"train", "test"})
        self.assertEqual([b["id"] for b in BOOKS if b["split"] == "test"], [25402])
        self.assertNotIn("吴趼人", {b["author"] for b in BOOKS if b["split"] == "train"})
        for book in BOOKS:
            self.assertIn("/" + book["revision"] + "/", raw_url(book))
            self.assertRegex(book["sha256"], "^[a-f0-9]{64}$")
            self.assertLess(book["size"], 3000000)
        for prop, val in [("repo", "../../tmp"), ("revision", "main")]:
            with self.assertRaises(ValueError):
                raw_url({**BOOKS[0], prop: val})

    def test_integrity_before_decoding(self):
        blob = b"\xef\xbb\xbfhello\r\n"
        pin = {"size": len(blob), "id": 1, "sha256": sha256(blob).hexdigest()}
        self.assertEqual(check_edition(pin, blob), "hello\n")
        for raw in [b"", blob + b".", b"!" + blob[1:]]:
            with self.assertRaises(ValueError):
                check_edition(pin, raw)

    def test_headers_and_labels_never_cross_blocks(self):
        example = (OPEN + TEXT) * 3
        fixture = (
            "前言\n*** START OF BOOK ***\n题词\n第一回　章名\n"
            + example.replace("“", "「").replace("”", "」")
            + "\n第二回　标题\n"
            + example
            + "\n*** END OF BOOK ***\n末尾"
        )
        chunks = list(blocks(fixture, str))
        self.assertEqual(chunks, [(1, example), (2, example)])
        for broken in ["", fixture.split("*** END")[0], "*** START OF\n没有回目\n*** END OF"]:
            with self.assertRaises(ValueError):
                list(blocks(broken, str))

    def test_extracted_passages_are_contiguous_disjoint_and_valid(self):
        text = (OPEN + TEXT) * 4
        found = list(extract(42, 3, text))
        self.assertGreater(len(found), 1)
        for s in found:
            validate(s.opening, s.line)
            self.assertEqual(s.line, LINE)
            self.assertEqual(s.opening + s.target, text[s.start : s.end])
            self.assertTrue(assess(s.opening, s.line, s.target)["in_scene"])
        self.assertTrue(
            all(first.end <= second.start for first, second in itertools.pairwise(found))
        )
        self.assertNotEqual(signature(found), signature(found[::-1]))
        for bad in (
            "",
            "他说：“我知道。",
            "厅上没有人”。",
            "第六十回　完。",
            "译者按语。",
            "疑□。",
        ):
            self.assertFalse(clean(bad), bad)

    def test_overlap_and_repeated_line_excluded_across_sources(self):
        a = Scene(1, 1, 0, OPEN, LINE, TEXT)
        b = Scene(2, 1, 0, OPEN.replace("，", "。"), "不许偷看。", TEXT.replace(LINE, "不许偷看。"))
        c = Scene(3, 1, 0, "坐定。", LINE, "抬起头来。")
        self.assertEqual(list(filter_disjoint([a, b, c])), [a])


class ObjectiveTests(unittest.TestCase):
    def test_shift_padding_and_isolation(self):
        ids, attn, labels = batch_rows([([1, 2], [3, 4]), ([5, 6, 7], [8, 9, 10])], 0)
        self.assertEqual(ids, [[1, 2, 3, 4, 0, 0], [5, 6, 7, 8, 9, 10]])
        self.assertEqual(attn, [[1, 1, 1, 1, 0, 0], [1] * 6])
        self.assertEqual(labels, [[-100, 3, 4, -100, -100, -100], [-100, -100, 8, 9, 10, -100]])
        for bad in [[], [([], [4])], [([5], [])]]:
            with self.assertRaises(ValueError):
                batch_rows(bad, 0)

    def test_reference_narration_is_not_in_the_prompt_and_line_is_excluded(self):
        tok = CharTokenizer()
        s = Scene(1, 1, 0, OPEN, LINE, TEXT)
        p, a = encode(tok, s)
        self.assertNotIn(BEFORE, "".join(map(chr, p)))
        self.assertEqual(a[-1], 99)
        keep = prose_mask(tok, s, (p, a))
        self.assertEqual(
            "".join(chr(v) for v, on in zip(a, keep, strict=True) if on), BEFORE + AFTER
        )
        self.assertFalse(keep[-1])

    def test_schedule_and_loss_weighting(self):
        values = [([1] * i, [2, 3]) for i in range(1, 257)]
        order = schedule(values)
        self.assertEqual(
            sorted(functools.reduce(operator.iadd, order, [])), list(range(len(values)))
        )
        self.assertEqual(order, schedule(values))
        self.assertNotEqual(order, schedule(values, seed=12345))
        with self.assertRaises(ValueError):
            schedule(values[:-1])
        self.assertEqual(scores([(1, 6), (3, 3)])["mean_nll"], 2.25)
        with self.assertRaises(ValueError):
            scores([(1, float("nan"))])


class WorkshopTests(unittest.TestCase):
    def test_inputs_24_prompts_20_openings_and_paired_lines(self):
        self.assertEqual(len(PROMPTS), 24)
        self.assertEqual(len({p["id"] for p in PROMPTS}), 24)
        self.assertEqual(len({p["opening"] for p in PROMPTS}), 20)
        for row in PROMPTS:
            self.assertRegex(row["id"], r"^[a-z]+(-b)?$")
            self.assertEqual(row, sample_for(row["id"]))
            self.assertEqual(messages(row["opening"], row["line"])[1]["role"], "user")
            if row["id"].endswith("-b"):
                first = sample_for(row["id"][:-2])
                self.assertEqual(first["opening"], row["opening"])
                self.assertNotEqual(first["line"], row["line"])
        self.assertEqual(pair(OPEN, "“" + LINE + "”"), (OPEN, LINE))
        for bad_opening, bad_line in [
            ("", LINE),
            (OPEN, ""),
            ("太短。", LINE),
            (OPEN * 10, LINE),
            (OPEN + LINE, LINE),
            (OPEN, "无结尾标点"),
            (OPEN, "“双重引号”！"),
            (OPEN, "一二三四。五六七八？"),
            (OPEN, "人" * 28 + "。"),
            (OPEN + "<|im_end|>", LINE),
            (OPEN + "\n换行", LINE),
            (OPEN, None),
            (None, LINE),
        ]:
            with self.assertRaises((ValueError, TypeError)):
                pair(bad_opening, bad_line)
        with self.assertRaises(ValueError):
            sample_for("__proto__")

    def test_literal_checks_and_copy_warning(self):
        good = assess(OPEN, LINE, TEXT)
        self.assertTrue(good["in_scene"])
        self.assertFalse(good["copies_opening_16"])
        self.assertTrue(assess(OPEN, LINE, OPEN + TEXT)["copies_opening_16"])
        for bad in [TEXT + LINE, BEFORE + LINE + AFTER, TEXT.replace("？", "。"), ""]:
            self.assertFalse(assess(OPEN, LINE, bad)["exact_once"])
        for edge in ["“" + LINE + "”" + AFTER, BEFORE + "“" + LINE + "”"]:
            self.assertFalse(assess(OPEN, LINE, edge)["in_scene"])
        panel = summary([{"checks": good, "ended": True, "training_match_18": False}])
        self.assertEqual(panel["exact_once"], 1)
        self.assertEqual(panel["training_match_18"], 0)

    def test_append_rewrite_and_failures_preserve_previous_text(self):
        with patch("fiction.workshop.draft", return_value={"tuned": {"text": TEXT}}):
            pages, _ = compose(None, None, [], ACTIONS[0], OPEN, LINE)
            self.assertEqual(pages, [OPEN, TEXT])
        previous = pages.copy()
        with patch(
            "fiction.workshop.draft", return_value={"tuned": {"text": "新一段。"}}
        ) as method:
            longer, _ = compose(None, None, pages, ACTIONS[1], "", "钥匙没有丢。")
            self.assertEqual(method.call_args.args[2], OPEN + TEXT)
            revised, _ = compose(None, None, pages, ACTIONS[2], "", "钥匙没有丢。")
            self.assertEqual(method.call_args.args[2], OPEN)
            self.assertEqual(longer, previous + ["新一段。"])
            self.assertEqual(revised, [OPEN, "新一段。"])
            with self.assertRaises(ValueError):
                compose(None, None, [], ACTIONS[1], "", LINE)
            with self.assertRaises(ValueError):
                compose(None, None, pages, ACTIONS[1], "", LINE)
        self.assertEqual(pages, previous)
        self.assertLessEqual(len(context(TEXT * 5)), 380)
        self.assertTrue((TEXT * 5).endswith(context(TEXT * 5)))


class ArchiveTests(unittest.TestCase):
    def test_invalid_pins_size_duplicate_and_traversal(self):
        empty = {"name": bundle.NAME, "size": 3, "sha256": "a" * 64}
        for bad in [
            {"name": "other.zip"},
            {"size": 0},
            {"size": bundle.LIMIT + 1},
            {"sha256": "bad"},
        ]:
            with self.assertRaises(ValueError):
                bundle.validate_pin({**empty, **bad})
        with self.assertRaisesRegex(ValueError, "corrupt"):
            bundle.verify(b"bad", empty)
        for path in ["../test", "fiction/../../test", "/tmp/file", "fiction/other.py"]:
            buf = io.BytesIO()
            with ZipFile(buf, "w") as stream:
                stream.writestr(path, b"_")
            raw = buf.getvalue()
            with self.assertRaisesRegex(ValueError, "layout"):
                bundle.verify(
                    raw, {"name": bundle.NAME, "size": len(raw), "sha256": bundle.fingerprint(raw)}
                )

    def test_existing_data_is_protected(self):
        with (
            TemporaryDirectory() as tmp,
            patch("fiction.bundle.gpu"),
            patch("fiction.bundle.HERE", Path(tmp)),
        ):
            path = Path(tmp)
            (path / "release.json").write_text(
                json.dumps({"name": bundle.NAME, "size": 3, "sha256": "a" * 64})
            )
            (path / "fiction").mkdir()
            note = path / "fiction" / "original.txt"
            note.write_text("keep")
            with self.assertRaises(FileExistsError):
                bundle.fetch(tmp)
            self.assertEqual(note.read_text(), "keep")
