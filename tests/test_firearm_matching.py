"""Correctness tests for the cartridge-case pipeline: signatures, splits, sampler, LR maths.

No training. The only generated data is a 6-firearm, 32x32 corpus written to a temp dir.
    py -3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.data import (  # noqa: E402
    FirearmBatchSampler,
    band_limited,
    build_synthetic,
    load_index,
    make_splits,
    rotate,
)
from src.lr import (  # noqa: E402
    ScoreLR,
    abstain_analysis,
    cllr,
    expected_calibration_error,
    posteriors,
    tippett,
)
from src.train import pair_index, score_pairs  # noqa: E402


def fake_rows(n_firearms: int = 8, per_firearm: int = 3) -> list[dict]:
    rows = []
    for f in range(n_firearms):
        for c in range(per_firearm):
            rows.append(
                {
                    "casing_id": f"CANT{f:03d}{c}",
                    "firearm_id": f"F{f:03d}",
                    "model": f"pistol-{f % 3}",
                    "ammo": "9mm-fmj",
                    "consecutive_group": f"G{f // 2:03d}",
                    "study": "S0",
                    "rotate_deg": 0.0,
                    "row": f * per_firearm + c,
                }
            )
    return rows


class TestSignatureMaths(unittest.TestCase):
    def test_rotate_zero_and_full_turn_are_identity(self):
        rng = np.random.default_rng(0)
        img = band_limited((32, 32), rng)
        self.assertLess(float(np.abs(rotate(img, 0.0) - img).max()), 1e-6)
        self.assertLess(float(np.abs(rotate(img, 360.0) - img).max()), 1e-4)

    def test_band_limited_is_standardised(self):
        field = band_limited((64, 64), np.random.default_rng(1))
        self.assertEqual(field.shape, (64, 64))
        self.assertAlmostEqual(float(field.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(field.std()), 1.0, places=4)

    def test_corpus_writes_the_documented_shape(self):
        with tempfile.TemporaryDirectory() as td:
            build_synthetic(td, n_firearms=6, casings_per_firearm=3, size=32, pin_size=16, seed=0)
            rows = load_index(Path(td))
            self.assertEqual(len(rows), 18)
            for key in ("casing_id", "firearm_id", "model", "ammo", "consecutive_group",
                        "rotate_deg", "row"):
                self.assertIn(key, rows[0])
            self.assertEqual(np.load(Path(td) / "breech.npy").shape, (18, 32, 32))
            self.assertEqual(np.load(Path(td) / "firing_pin.npy").shape, (18, 16, 16))

    def test_consecutively_machined_firearms_share_a_subclass_signature(self):
        """Regression: cycling the model every firearm made the subclass branch dead code.

        Casings arrive at random rotations, so the rotation has to come back off before two
        guns' toolmarks can be compared at all.
        """
        with tempfile.TemporaryDirectory() as td:
            build_synthetic(td, n_firearms=6, casings_per_firearm=4, size=32, pin_size=16, seed=0)
            rows = load_index(Path(td))
            groups = {r["firearm_id"]: r["consecutive_group"] for r in rows}
            self.assertEqual(groups["F000"], groups["F001"])
            self.assertNotEqual(groups["F001"], groups["F002"])

            breech = np.load(Path(td) / "breech.npy")

            def gun_signature(gun: str) -> np.ndarray:
                imgs = [rotate(breech[r["row"]], -r["rotate_deg"])[8:-8, 8:-8]
                        for r in rows if r["firearm_id"] == gun]
                return np.mean(imgs, axis=0).ravel()

            def rho(x: np.ndarray, y: np.ndarray) -> float:
                return float(np.corrcoef(x, y)[0, 1])

            twin = rho(gun_signature("F000"), gun_signature("F001"))
            stranger = rho(gun_signature("F000"), gun_signature("F002"))
            self.assertGreater(twin, 0.25)          # subclass twins correlate
            self.assertLess(abs(stranger), 0.25)    # unrelated gun does not


class TestSplitsAndSampler(unittest.TestCase):
    def test_firearms_are_disjoint_and_nothing_is_lost(self):
        rows = fake_rows()
        cfg = {"protocol": "firearm", "seed": 0}
        with tempfile.TemporaryDirectory() as td:
            splits = make_splits(rows, cfg, td)
            groups = {k: {r["firearm_id"] for r in v} for k, v in splits.items()}
            self.assertTrue(groups["train"] and groups["val"] and groups["test"])
            self.assertFalse(groups["train"] & groups["test"])
            self.assertFalse(groups["train"] & groups["val"])
            self.assertFalse(groups["val"] & groups["test"])
            self.assertEqual(sum(len(v) for v in splits.values()), len(rows))
            self.assertTrue((Path(td) / "split.json").exists())

    def test_too_few_firearms_is_an_error(self):
        cfg = {"protocol": "firearm", "seed": 0}
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                make_splits(fake_rows(n_firearms=4, per_firearm=2), cfg, td)

    def test_sampler_yields_p_firearms_times_k_casings(self):
        rows = fake_rows(n_firearms=4, per_firearm=3)
        sampler = FirearmBatchSampler(rows, p=3, k=2, n_batches=4, seed=0)
        self.assertEqual(len(sampler), 4)
        for batch in sampler:
            self.assertEqual(len(batch), 6)
            guns = [rows[i]["firearm_id"] for i in batch]
            self.assertEqual(len(set(guns)), 3)
            for g in set(guns):
                self.assertEqual(guns.count(g), 2)

    def test_pairs_and_scores(self):
        rows = fake_rows(n_firearms=4, per_firearm=2)
        pairs = pair_index(rows)
        self.assertEqual(len(pairs), 8 * 7 // 2)
        self.assertEqual(sum(lab for _, _, lab in pairs), 4)   # 4 firearms x 1 same pair
        emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        s, y = score_pairs(emb, [(0, 1, 1), (0, 2, 0)])
        self.assertAlmostEqual(float(s[0]), 1.0, places=6)
        self.assertAlmostEqual(float(s[1]), 0.0, places=6)
        self.assertEqual(list(y), [1, 0])


class TestLikelihoodRatio(unittest.TestCase):
    def test_cllr_of_an_uninformative_system_is_one(self):
        """Regression: sum/(2N) gave 0.5 for LR=1, i.e. half the published value."""
        lrs = np.ones(8)
        labels = np.array([1, 0] * 4)
        self.assertAlmostEqual(cllr(lrs, labels), 1.0, places=9)

    def test_cllr_of_a_strong_system_is_near_zero(self):
        lrs = np.array([50.0, 50.0, 0.02, 0.02])
        labels = np.array([1, 1, 0, 0])
        self.assertLess(cllr(lrs, labels), 0.1)

    def test_cllr_needs_both_classes(self):
        with self.assertRaises(ValueError):
            cllr(np.ones(4), np.ones(4))

    def test_posteriors_and_abstain(self):
        self.assertAlmostEqual(float(posteriors(np.array([1.0]))[0]), 0.5, places=9)
        rep = abstain_analysis(np.array([100.0, 0.01, 1.0]), np.array([1, 0, 1]))
        self.assertEqual(rep["same_calls"], 1)
        self.assertEqual(rep["diff_calls"], 1)
        self.assertAlmostEqual(rep["abstain_rate"], 1 / 3)
        self.assertEqual(rep["errors_among_decisions"], 0)

    def test_score_lr_orders_scores(self):
        same = np.linspace(0.85, 0.95, 40)
        diff = np.linspace(0.05, 0.15, 40)
        cal = ScoreLR(same, diff)
        self.assertGreater(float(cal(0.92)[0]), 1.0)
        self.assertLess(float(cal(0.08)[0]), 1.0)

    def test_ece_and_tippett_have_the_right_shape(self):
        lrs = np.array([10.0, 0.1, 5.0, 0.2])
        labels = np.array([1, 0, 1, 0])
        ece = expected_calibration_error(posteriors(lrs), labels)
        self.assertGreaterEqual(ece["ece"], 0.0)
        self.assertTrue(ece["bins"])
        points = tippett(lrs, labels, n_points=10)
        self.assertEqual(len(points), 10)
        for p in points:
            self.assertIn("log10_lr", p)
            self.assertTrue(0.0 <= p["p_same_at_least"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
