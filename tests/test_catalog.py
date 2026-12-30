"""Checks on catalogue constraints, without any external data or model weights."""

from collections import Counter
from unittest import TestCase

from catalog.prepare import normalize
from catalog.product import draft, validate_facts
from catalog.train import iter_batches

ANSWER = '{"类目":"沙发","色系":"灰色"}'


def mock_listing(*colors, kind="SOFA", locale="en_US"):
    return {
        "product_type": [{"value": kind}],
        "color": [{"language_tag": locale, "standardized_values": list(colors)}],
        "item_name": [{"value": "seller-provided title"}],
    }


class CatalogueContract(TestCase):
    def test_consistent_labels(self):
        self.assertEqual(normalize(mock_listing("Grey", "Gray")), ("沙发", "灰色"))
        self.assertEqual(normalize(mock_listing(" IVORY  ", kind="CHAIR")), ("椅子", "米色"))
        self.assertIsNone(normalize(mock_listing("grey", "red")))
        self.assertIsNone(normalize(mock_listing("grey", "unknown")))
        self.assertIsNone(normalize(mock_listing("grey", kind="OTHER")))
        self.assertIsNone(normalize(mock_listing("grey", locale="fr_FR")))
        self.assertIsNone(normalize(mock_listing()))

    def test_no_guessed_material_size_or_id(self):
        proposed = draft(ANSWER)
        self.assertEqual(proposed["建议品名"], "灰色沙发")
        self.assertEqual(proposed["待补充"], ["尺寸", "材质", "货号"])
        self.assertEqual(proposed["商家提供"], {})
        self.assertIn("人工确认", proposed["状态"])
        self.assertEqual(draft(ANSWER, {"货号": "A102"})["待补充"], ["尺寸", "材质"])

    def test_conflicting_merchant_record(self):
        first = draft(ANSWER, {"色系": "棕色", "货号": "A02"})
        self.assertIsNone(first["建议品名"])
        self.assertIn("暂停", first["状态"])
        self.assertEqual(first["商家提供"]["色系"], "棕色")
        self.assertEqual(first["图片建议"]["色系"], "灰色")
        self.assertIn("色系冲突", first["需核对"][0])

    def test_no_unexpected_output_keys(self):
        for raw in (
            "",
            "[]",
            '{"类目":"椅子","类目":"沙发","色系":"灰色"}',
            '{"类目":"椅子","色系":"紫色"}',
            '{"类目":"沙发","色系":"灰色","材质":"皮"}',
        ):
            result = draft(raw)
            self.assertIsNone(result["建议品名"])
            self.assertEqual(result["图片建议"], {})
            self.assertTrue(result["需核对"])

    def test_reject_unsupported_facts(self):
        for facts in ({"类目": "鞋子"}, {"货号": " "}, {"材质": "a\nb"}, {"折扣": "五折"}):
            with self.assertRaises(ValueError):
                validate_facts(facts)

    def test_no_lost_tail_between_epochs(self):
        original = list(range(21))
        batches = list(iter_batches(original, seed=1026, epochs=2, effective=8))
        self.assertEqual([len(b) for _, b in batches], [8, 8, 5] * 2)
        for epoch in (1, 2):
            self.assertEqual(Counter(i for e, b in batches if e == epoch for i in b), Counter(original))
        self.assertEqual(original, list(range(21)))
