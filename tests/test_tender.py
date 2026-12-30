"""Contract tests run without loading checkpoints or requiring a GPU."""

import copy
import csv
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from bidkit.assistant import Assistant
from bidkit.demo import ARCHIVE, CASE, SECOND
from bidkit.export import safe_cell, write_draft
from bidkit.protocol import (
    MAX_INPUT,
    compact,
    plan,
    read_json,
    supervised_pair,
    validate_archive,
    validate_case,
)
from bidkit.simulate import amendment, retrieval_group

GOOD = {"N1": ["替换", "R3"], "N2": ["取消", "R2"], "N3": ["待核", "-"]}


class ProtocolTests(TestCase):
    def test_sources_are_copied(self):
        rows = plan(CASE, compact(GOOD))
        self.assertEqual(rows[0]["原文"], CASE["原条款"]["R3"][1])
        self.assertEqual(rows[0]["检索请求"], CASE["补遗"]["N1"][1])
        self.assertIsNone(rows[1]["检索请求"])
        self.assertIsNone(rows[2]["检索请求"])
        self.assertTrue(rows[2]["复核提示"])

    def test_refusal_on_invalid_batch(self):
        for raw in (
            "",
            "x" * 2401,
            '{"N1":["新增","-"],"N1":["替换","R3"],"N2":["取消","R2"],"N3":["待核","-"]}',
            "[]",
            compact({"N1": ["取消", "R2"]}),
            compact({**GOOD, "N4": ["新增", "-"]}),
            compact({**GOOD, "N1": ["待核", "R3"]}),
            compact({**GOOD, "N2": ["替换", "R4"]}),
            compact({**GOOD, "N2": ["取消", "R100"]}),
            compact({**GOOD, "N2": ["合格", "-"]}),
            compact({**GOOD, "N1": ["替换", "R3", "新日期"]}),
        ):
            with self.subTest(raw=raw[:24]):
                rows = plan(CASE, raw)
                self.assertEqual(len(rows), 3)
                self.assertTrue(all(r["动作建议"] == "待核" and r["检索请求"] is None for r in rows))

    def test_conflicting_order(self):
        rows = plan(CASE, compact({**GOOD, "N2": ["取消", "R3"]}))
        for r in rows[:2]:
            self.assertIn("生效顺序", r["复核提示"])
            self.assertEqual((r["动作建议"], r["原条款编号"]), ("待核", "-"))

    def test_keep_uses_the_original_and_unknown_lot_is_manual(self):
        output = {"N1": ["新增", "-"], "N2": ["保留", "R8"], "N3": ["新增", "-"]}
        rows = plan(SECOND, compact(output))
        self.assertEqual(rows[0]["检索请求"], SECOND["补遗"]["N1"][1])
        self.assertEqual(rows[1]["检索请求"], SECOND["原条款"]["R8"][1])
        self.assertEqual(rows[2]["复核提示"], "请确认标段")
        self.assertIsNone(rows[2]["检索请求"])

    def test_validate_untrusted_fields(self):
        with self.assertRaises(ValueError):
            read_json('{"原条款":{"R1":1,"R1":2}}')
        for original in (
            {"R0": ["A", "ok"]},
            {"R1": ["未注明", "ok"]},
            {"R1": ["A", "<|endoftext|>"]},
            {"R1": ["A", "字" * 321]},
        ):
            with self.assertRaises(ValueError):
                validate_case({**CASE, "原条款": original})
        with self.assertRaises(ValueError):
            validate_archive({"../file": ["A", "ok"]})
        with self.assertRaises(ValueError):
            validate_archive({"M": ["未注明", "ok"]})

    def test_supervised_answer_mask(self):
        tok = Mock(eos_token_id=91)
        tok.apply_chat_template.return_value = [1, 3, 5]
        tok.encode.return_value = [12, 22]
        seq, labels = supervised_pair(tok, CASE, GOOD)
        self.assertEqual(seq, [1, 3, 5, 12, 22, 91])
        self.assertEqual(labels, [-100, -100, -100, 12, 22, 91])
        tok.apply_chat_template.return_value = [1] * (MAX_INPUT + 1)
        with self.assertRaises(ValueError):
            supervised_pair(tok, CASE, GOOD)

    def test_simulator_link_integrity(self):
        a, b = Random(39), Random(39)
        for _ in range(48):
            case, pairs = amendment(a)
            self.assertEqual((case, pairs), amendment(b))
            for row in plan(case, compact(pairs)):
                key = row["补遗编号"]
                self.assertEqual(pairs[key], [row["动作建议"], row["原条款编号"]])

    def test_multi_positive_labels(self):
        queries, docs, mask = retrieval_group(Random(5), 20)
        self.assertEqual((len(queries), len(docs)), (20, 60))
        for idx, row in enumerate(mask):
            self.assertTrue(row[3 * idx])
            self.assertFalse(any(row[2::3]))
        # When all topics are present, the sibling of one query belongs to a different one.
        self.assertEqual([sum(column) for column in zip(*mask)], [1, 1, 0] * 20)


class ReviewTests(TestCase):
    def setUp(self):
        self.service = object.__new__(Assistant)
        self.service.generate = Mock(return_value=compact(GOOD))
        self.service.candidates = Mock(return_value=[])

    def test_lot_filter_precedes_search(self):
        original = copy.deepcopy(CASE)
        self.service.review(CASE, ARCHIVE)
        self.service.candidates.assert_called_once()
        _, docs, top = self.service.candidates.call_args.args
        self.assertEqual(top, 2)
        self.assertEqual(set(docs), {k for k, value in ARCHIVE.items() if value[0] == "桥梁标"})
        self.assertEqual(original, CASE)

    def test_no_other_lot_fallback(self):
        result = self.service.review(CASE, {"M03": ARCHIVE["M03"]})
        self.assertIn("暂无材料", result["核对清单"][0]["复核提示"])
        self.service.candidates.assert_not_called()
        for k in (0, True, 11):
            with self.assertRaises(ValueError):
                self.service.review(CASE, ARCHIVE, k)

    def test_export_safe_cells_and_no_overwrite(self):
        for value in ("  =7", "+7", "-7", "@x", "＠x", "\r22", "＝1", "\ttext"):
            self.assertEqual(safe_cell(value), "'" + value)
        self.assertEqual(safe_cell("-"), "-")
        result = self.service.review(CASE, ARCHIVE)
        with TemporaryDirectory() as out:
            dest = Path(out) / "review"
            write_draft(result, dest)
            with (dest / "checklist.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["状态"], "待人工确认")
            self.assertEqual(read_json((dest / "trace.json").read_text(encoding="utf8")), result)
            with self.assertRaises(FileExistsError):
                write_draft(result, dest)
