from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from lab.data import ensure
from lab.fixtures import PALETTE, composite, damage, edits, inspect, partners
from lab.metrics import CASES, image_cut, image_stats, route_cut, route_stats, wilson95
from lab.routing import clean, readout
from lab.vision import PairCNN, cosine


class DataTests(unittest.TestCase):
    def test_cache_is_verified_even_offline(self):
        with TemporaryDirectory() as root:
            cache = Path(root)
            file = cache / "public.csv"
            file.write_bytes(b"csv")
            entry = dict(
                file="public.csv",
                url="https://raw.githubusercontent.com/org/x/public.csv",
                sha256=sha256(b"csv").hexdigest(),
            )
            self.assertEqual(ensure(entry, cache, True), file)
            file.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                ensure(entry, cache, True)

    def test_reject_untrusted_downloads(self):
        for filename, url in [
            ("../a", "https://raw.githubusercontent.com/org/../a"),
            ("a", "http://raw.githubusercontent.com/org/a"),
            ("a", "https://raw.githubusercontent.com.example.org/a"),
        ]:
            with self.assertRaises(ValueError):
                ensure(dict(file=filename, url=url, sha256="unused"), Path.cwd(), True)

    def test_normalized_duplicates_and_conflicts(self):
        train = [("same!", "x"), ("Red", "a"), ("red!", "a"), ("Y", "b"), ("Y?", "c")]
        locked = [(" SAME ", "x")]
        pool, info = clean(train, locked)
        self.assertEqual(pool, [("Red", "a")])
        self.assertEqual(
            (info["overlap_rows"], info["duplicate_rows"], info["conflict_rows"]), (1, 1, 2)
        )
        self.assertEqual(locked, [(" SAME ", "x")])


class PolicyTests(unittest.TestCase):
    def test_margin_ties_are_atomic(self):
        score = np.array([0.6, 0.5, 0.5, 0.2])
        correct = np.array([True, True, False, True])
        self.assertEqual(route_cut(correct, score), 0.6)
        summary = route_stats(correct, score, 0.6)
        self.assertFalse(summary["pass_gate"])
        self.assertEqual(summary["automatic"], 1)

    def test_recover_after_an_early_error(self):
        correct = np.arange(20) > 0
        margin = np.arange(20, 0, -1) / 20
        self.assertEqual(route_cut(correct, margin), 0.05)
        self.assertTrue(route_stats(correct, margin, 0.05)["pass_gate"])

    def test_no_auto_is_not_perfect(self):
        correct, gap = np.zeros(3, bool), np.ones(3)
        r = route_stats(correct, gap, route_cut(correct, gap))
        self.assertIsNone(r["precision"])
        self.assertFalse(r["pass_gate"])
        self.assertEqual(r["review"], 3)
        self.assertIsNone(wilson95(0, 0))

    def test_grade_ties_and_color_block(self):
        a = np.array([0.8, 0.8] + [0.4] * 18)
        data = dict(valid=np.ones(20), substitute=a, damage=a / 2, color=-np.ones(20))
        cut = image_cut(data)
        self.assertGreater(cut, 0.8)
        self.assertTrue(image_stats(data, cut)["pass_gate"])
        self.assertFalse(image_stats(data, 0.8)["pass_gate"])
        self.assertEqual(image_stats(data, 0)["cases"]["color"]["accepted"], 0)

    def test_bad_cut_inputs(self):
        with self.assertRaises(ValueError):
            image_cut({k: np.array([np.nan]) for k in CASES})
        with self.assertRaises(ValueError):
            route_cut(np.array([True]), np.array([np.inf]))

    def test_class_order_is_explicit(self):
        a, b, gap = readout(np.array([[0.7, 0.2, 0.7]]), np.array(["z", "x", "a"]))
        self.assertEqual((a[0], b[0], gap[0]), ("z", "a", 0))


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8)
        self.images = self.rng.integers(26, 232, size=(28, 28, 28), dtype=np.uint8)

    def test_masks_are_pixel_based(self):
        rgb = composite(self.images[:3], PALETTE[:3])
        _, ok = inspect(rgb, PALETTE[:3])
        self.assertFalse(ok.any())  # No visible background.
        patches = self.images[:3].copy()
        patches[:, :18] = 0
        rgb = composite(patches, PALETTE[:3])
        rgb[1, :3] = PALETTE[3]
        rgb[2] = PALETTE[2]
        _, ok = inspect(rgb, PALETTE[:3])
        self.assertEqual(ok.tolist(), [True, False, False])

    def test_color_veto_survives_edit_pipeline(self):
        pair, ok, rgb, colors = edits(self.images[:4], self.images[4:8], np.arange(4), self.rng)
        self.assertEqual(ok.tolist(), [True, True, True, False])
        self.assertEqual(pair.shape, (4, 2, 32, 32))
        np.testing.assert_array_equal(inspect(rgb, colors)[0], pair[:, 1])

    def test_damage_removes_visible_pixels(self):
        before = np.count_nonzero(self.images, axis=(1, 2))
        after = np.count_nonzero(damage(self.images, self.rng), axis=(1, 2))
        self.assertTrue(np.all((after > 0) & (after <= 0.94 * before)))

    def test_swaps_stay_in_class(self):
        labels = np.arange(len(self.images)) % 4
        swapped = partners(self.images, labels, self.rng)
        self.assertTrue(np.all(np.arange(len(labels)) != swapped))
        np.testing.assert_array_equal(labels, labels[swapped])
        with self.assertRaises(ValueError):
            partners(self.images[:1], labels[:1], self.rng)

    def test_network_and_cosine_shapes(self):
        pair = np.ones((3, 2, 32, 32), dtype=np.uint8)
        pair[-1, 1] = 0
        np.testing.assert_allclose(cosine(pair), [1.0, 1.0, 0.0])
        logits = PairCNN()(torch.tensor(pair, dtype=torch.float32))
        self.assertEqual(logits.shape, (3,))
        self.assertTrue(torch.isfinite(logits).all())


class AdapterTests(unittest.TestCase):
    def test_frozen_weights_and_zero_residual(self):
        from lab.lora import LowRank

        base = torch.nn.Linear(16, 8)
        layer = LowRank(base, rank=4, alpha=8)
        x = torch.randn(12, 16)
        before = base.weight.detach().clone()
        torch.testing.assert_close(layer(x), base(x), rtol=0, atol=0)
        opt = torch.optim.SGD(layer.parameters(), lr=0.1)
        layer(x).square().mean().backward()
        opt.step()
        self.assertFalse(base.weight.requires_grad)
        self.assertIsNone(base.weight.grad)
        self.assertTrue(torch.equal(before, base.weight))
        self.assertGreater(layer.up.weight.abs().sum().item(), 0)

    def test_masked_mean_ignores_padding(self):
        from lab.lora import pool

        hidden = torch.randn(3, 6, 12)
        mask = torch.ones(3, 6)
        mask[:, -2:] = 0
        actual = pool(hidden, mask)
        hidden[:, -2:] = 1000
        torch.testing.assert_close(actual, pool(hidden, mask))


if __name__ == "__main__":
    unittest.main()
