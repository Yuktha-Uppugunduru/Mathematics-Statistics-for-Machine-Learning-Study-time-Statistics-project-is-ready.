import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from study_time_statistics import describe, safe_correlation, gradient_descent

class StatisticsTests(unittest.TestCase):
    def test_descriptive_stats(self):
        result = describe(np.array([1, 2, 3, 4], dtype=float))
        self.assertAlmostEqual(result["mean"], 2.5)
        self.assertAlmostEqual(result["median"], 2.5)
        self.assertAlmostEqual(result["population_variance"], 1.25)
        self.assertAlmostEqual(result["sample_variance"], 5/3)

    def test_constant_correlation_guard(self):
        self.assertIsNone(safe_correlation([5, 5, 5], [1, 2, 3]))

    def test_gradient_descent_decreases_loss(self):
        x = np.array([1, 2, 3, 4], dtype=float)
        y = np.array([2, 4, 6, 8], dtype=float)
        _, _, losses, final_loss = gradient_descent(x, y, 0.1, 200)
        self.assertLess(final_loss, losses[0])

if __name__ == "__main__":
    unittest.main()
