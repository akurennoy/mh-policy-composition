import unittest

from scripts.output_evaluation.hh_serving_profile import selection_times


class HHProfileTests(unittest.TestCase):
    def test_selection_matches_expected(self):
        samples = [dict(log_rho=0.), dict(log_rho=10000.), dict(log_rho=-10000.)]
        times, indices = selection_times(samples, "key")
        self.assertEqual(indices, dict(q=0, mh=1, sir=1))
        self.assertTrue(all(value >= 0 for value in times.values()))


if __name__ == "__main__":
    unittest.main()
