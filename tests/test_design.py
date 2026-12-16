"""Small deterministic examples covering time ordering, leakage and task scoring."""

import unittest

import numpy as np
import torch

from revisit.cohort import (
    GAP,
    hash_users,
    market_eligible,
    sample_sessions,
    sorted_events,
)
from revisit.metrics import StepAUC
from revisit.models import adjacent_windows, build_features, lr_input
from revisit.redistribution import make_prob, score_vectors
from revisit.transformer import split_losses, tf_input


class DesignTests(unittest.TestCase):
    def test_first_other_then_target(self):
        items = np.array([4, 5, 6, 7, 8, 7, 8, 7, 7, 7])
        t = 2 * GAP + np.arange(len(items)) * 1000
        kinds = np.array([0, 0, 0, 0, 0, 0, 1, 1, 3, 2])
        events = sorted_events([np.ones(len(t)), t, items, kinds])
        rows, _ = sample_sessions(events)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["items"], [4, 5, 6, 7, 8, 7])
        self.assertEqual(rows[0]["label"], 2)
        self.assertTrue(all(rows[0][key] for key in ("ever", "buy", "remove", "after")))
        np.testing.assert_array_equal(
            adjacent_windows(rows, 1).ravel(), [0, 1, 1000, 2000, 2000, 5000]
        )

    def test_cart_tied_with_anchor_is_excluded(self):
        events = [
            np.ones(6),
            2 * GAP + np.array([0, 1, 2, 3, 4, 4]),
            np.array([1, 2, 3, 4, 2, 2]),
            np.array([0, 0, 0, 0, 0, 1]),
        ]
        with self.assertRaisesRegex(ValueError, "No qualifying"):
            sample_sessions(events)

    def test_hash_screen(self):
        users = [1, 68, 1000000000, 2**63 - 1, *range(500)]
        expected = hash_users(users) % 10 == 0
        np.testing.assert_array_equal([market_eligible(u) for u in users], expected)

    def test_popularity_uses_strictly_earlier_training_prefixes(self):
        rows = [
            dict(items=[1, 2, 3, 4, 1], times=list(range(i - 4, i + 1)), time=i)
            for i in [10, 10, 15, 16]
        ]
        x = build_features(rows, np.array([0, 0, 2, 2]))
        np.testing.assert_allclose(np.expm1(x[:, 0]), [0, 0, 4, 4])

    def test_hidden_clock_controls_both_models(self):
        x = np.arange(42, dtype=float).reshape(6, 7)
        other = x.copy()
        other[:, 3] += 10
        k = np.arange(6)
        np.testing.assert_array_equal(lr_input(x, k, False), lr_input(other, k, False))
        self.assertTrue(torch.equal(tf_input(x, False), tf_input(other, False)))
        self.assertFalse(torch.equal(tf_input(x, True), tf_input(other, True)))

    def test_conditional_head_has_no_gradient_from_noncart(self):
        logits = torch.zeros((3, 2), requires_grad=True)
        cart, choice = split_losses(logits, torch.tensor([0, 1, 2]))
        (cart + choice).backward()
        self.assertEqual(logits.grad[0, 1].item(), 0.0)
        self.assertLess(logits.grad[1, 1].item(), 0.0)
        self.assertGreater(logits.grad[2, 1].item(), 0.0)

    def test_exact_step_pairs_and_ties(self):
        auc = StepAUC(
            np.array([0, 0, 1, 1, 2]),
            np.array([1, 0, 0, 1, 0], bool),
            np.array([0.2, 0.1, 0.9, 0.9, 0.05]),
            np.ones(5, bool),
        )
        self.assertEqual(auc.pairs, 2)
        np.testing.assert_allclose(auc(np.ones((5, 1))), [0.75])

    def test_probability_redistribution(self):
        x0 = make_prob(np.array([[[0.5, 0.2], [0.5, 0.4], [0.4, 0.5]]]))
        x1 = make_prob(np.array([[[0.5, 0.4], [0.5, 0.2], [0.6, 0.5]]]))
        values, _ = score_vectors(x0, x1, np.array([1, 2, 0]))
        np.testing.assert_allclose(values["moved"], [[0.1, 0.1, 0.0]])
        np.testing.assert_allclose(values["choice"] + values["any"], values["gain"])
