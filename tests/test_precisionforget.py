import unittest
from fractions import Fraction as F

from precisionforget.core import (
    drift_population,
    momentum_effective_updates,
    round_to_grid,
    run_steps,
    spacing,
    stochastic_round_expectation,
    vanishing_share,
)


class TestRoundToGrid(unittest.TestCase):
    def test_nearest(self):
        self.assertEqual(round_to_grid(F(2, 5), 1), 0)
        self.assertEqual(round_to_grid(F(3, 5), 1), 1)
        self.assertEqual(round_to_grid(F(-3, 5), 1), -1)

    def test_tie_to_even(self):
        self.assertEqual(round_to_grid(F(1, 2), 1), 0)
        self.assertEqual(round_to_grid(F(3, 2), 1), 2)
        self.assertEqual(round_to_grid(F(5, 2), 1), 2)
        self.assertEqual(round_to_grid(F(-1, 2), 1), 0)

    def test_bad_delta(self):
        with self.assertRaises(ValueError):
            round_to_grid(1, 0)


class TestSpacing(unittest.TestCase):
    def test_bf16_spacing_at_one(self):
        self.assertEqual(spacing(1, 7), F(1, 128))

    def test_spacing_doubles_per_binade(self):
        self.assertEqual(spacing(2, 7), 2 * spacing(1, 7))
        self.assertEqual(spacing(F(1, 2), 7), spacing(1, 7) / 2)

    def test_spacing_at_exact_power_of_two(self):
        self.assertEqual(spacing(8, 7), F(1, 16))
        self.assertEqual(spacing(F(15, 2), 7), F(1, 32))


class TestVanishing(unittest.TestCase):
    def test_below_half_spacing_freezes_forever(self):
        final, moved, intended = run_steps(0, [F(2, 5)] * 100, delta=1)
        self.assertEqual(final, 0)
        self.assertEqual(moved, 0)
        self.assertEqual(intended, 40)

    def test_above_half_spacing_amplifies(self):
        final, moved, intended = run_steps(0, [F(3, 5)] * 100, delta=1)
        self.assertEqual(final, 100)
        self.assertEqual(moved, 100)
        self.assertGreater(final, intended)

    def test_master_copy_rescues_accumulation(self):
        final, _, intended = run_steps(0, [F(2, 5)] * 100, delta=1,
                                       master=True)
        self.assertEqual(final, intended)

    def test_tie_parity_trap(self):
        self.assertEqual(run_steps(0, [F(1, 2)] * 10, delta=1)[0], 0)
        self.assertEqual(run_steps(1, [F(1, 2)] * 10, delta=1)[0], 2)
        self.assertEqual(run_steps(2, [F(1, 2)] * 10, delta=1)[0], 2)

    def test_alternating_updates(self):
        final, moved, _ = run_steps(0, [F(2, 5), F(-2, 5)] * 100, delta=1)
        self.assertEqual((final, moved), (0, 0))
        final, moved, _ = run_steps(0, [F(3, 5), F(-3, 5)] * 100, delta=1)
        self.assertEqual(final, 0)
        self.assertEqual(moved, 200)


class TestFloatingCensus(unittest.TestCase):
    def test_frozen_share_bf16_vs_fp32(self):
        weights = [F(2) ** k for k in range(-4, 9)]
        self.assertEqual(vanishing_share(weights, F(1, 100), 7), F(7, 13))
        self.assertEqual(vanishing_share(weights, F(1, 100), 23), 0)

    def test_relative_threshold(self):
        weights = [F(2) ** k for k in range(-4, 9)]
        for w in weights:
            self.assertEqual(
                round_to_grid(w + w * F(1, 256), spacing(w, 7)), w)
            self.assertNotEqual(
                round_to_grid(w + w * F(1, 128), spacing(w, 7)), w)


class TestOldNewDrift(unittest.TestCase):
    def test_coarse_blocks_old_keeps_new(self):
        weights = [F(1)] * 64
        old_bf, _ = drift_population(weights, [F(1, 1000)] * 200,
                                     mantissa_bits=7)
        new_bf, _ = drift_population(weights, [F(1, 50)] * 200,
                                     mantissa_bits=7)
        old_fp, _ = drift_population(weights, [F(1, 1000)] * 200,
                                     mantissa_bits=23)
        self.assertEqual(old_bf, 0)
        self.assertGreater(new_bf / 64, F(39, 10))
        self.assertGreater(old_fp, 0)

    def test_lr_must_grow_to_unfreeze_old(self):
        weights = [F(1)] * 64
        old2, _ = drift_population(weights, [F(2, 1000)] * 200,
                                   mantissa_bits=7)
        old4, _ = drift_population(weights, [F(4, 1000)] * 200,
                                   mantissa_bits=7)
        self.assertEqual(old2, 0)
        self.assertGreater(old4, 0)


class TestReversalAndStorage(unittest.TestCase):
    def test_algorithm_reversal(self):
        a_coarse, _, _ = run_steps(0, [F(11, 1000)] * 1000, delta=F(1, 8))
        b_coarse, _, _ = run_steps(0, [F(1)] * 10, delta=F(1, 8))
        a_fine, _, _ = run_steps(0, [F(11, 1000)] * 1000, delta=F(1, 1024))
        b_fine, _, _ = run_steps(0, [F(1)] * 10, delta=F(1, 1024))
        self.assertLess(a_coarse, b_coarse)
        self.assertGreater(a_fine, b_fine)

    def test_momentum_buffer_can_freeze(self):
        grads = [F(1, 100)] * 50
        coarse = momentum_effective_updates(grads, F(9, 10), F(1, 20))
        self.assertTrue(all(u == 0 for u in coarse))
        exact = momentum_effective_updates(grads, F(9, 10), 0)
        self.assertLess(exact[-1], F(-9, 100))

    def test_gradient_storage_rounding(self):
        self.assertEqual(round_to_grid(F(3, 100), F(1, 10)), 0)
        self.assertEqual(round_to_grid(F(6, 100), F(1, 10)), F(1, 10))

    def test_stochastic_rounding_unbiased(self):
        for x in [F(1, 10), F(2, 5), F(1, 2), F(7, 3)]:
            mean, var = stochastic_round_expectation(x, 1)
            self.assertEqual(mean, x)
            self.assertGreaterEqual(var, 0)


if __name__ == "__main__":
    unittest.main()
