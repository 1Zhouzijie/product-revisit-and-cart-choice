"""Constraints that hold across the published aggregate results."""

import unittest

from revisit.cohort import ROOT
from revisit.verify import ID_FIELDS, read_table


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = {k: read_table(ROOT / "results", k) for k in ID_FIELDS}

    def test_coverage_and_nested_denominators(self):
        scores = self.tables["prediction/scores"]
        totals = {"steps": [0, 0], "pace": [0, 0]}
        for (site, condition, model), r in self.tables["prediction/joint_loss"].items():
            any_cart = scores[site, condition, model, "是否加购"]
            choice = scores[site, condition, model, "已加购时首件是否为A"]
            self.assertEqual(any_cart["visits"], r["visits"])
            self.assertEqual(any_cart["positives"], choice["visits"])
            self.assertEqual(choice["visits"], r["carts"])
            if model == "逻辑回归":
                totals[condition][0] += int(r["visits"])
                totals[condition][1] += int(r["carts"])
        self.assertEqual(totals, {"steps": [46524, 9686], "pace": [24450, 4969]})

    def test_loss_decomposition(self):
        for r in self.tables["prediction/joint_loss"].values():
            self.assertAlmostEqual(
                float(r["joint_gain"]),
                float(r["any_contribution"]) + float(r["choice_contribution"]),
                places=11,
            )
            self.assertAlmostEqual(
                float(r["joint_gain"]),
                float(r["joint_loss_without"]) - float(r["joint_loss_with"]),
                places=11,
            )

    def test_behavioral_decomposition(self):
        gaps = self.tables["behavior/entry_and_order"]
        for site, scope in self.tables["behavior/samples"]:
            first, entry, order = [
                float(gaps[site, scope, k]["差值百分点"])
                for k in ["首件率差", "是否入车部分", "顺序部分"]
            ]
            self.assertAlmostEqual(first, entry + order, places=9)
            for band in "1234":
                a, b, p, q = [
                    float(self.tables["behavior/rates"][site, scope, k, band]["比例百分比"])
                    for k in ["首件是A", "首件是其他商品", "加购任意商品", "已加购时首件是A"]
                ]
                self.assertAlmostEqual(a + b, p, places=9)
                self.assertAlmostEqual(100 * a / p, q, places=9)
