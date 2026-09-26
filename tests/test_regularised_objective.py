import unittest
import numpy as np
from harness.gsm_rewards import parse_answer, rewards
from harness.regularised_objective import fresh_chain, contributions, bootstrap


class ProtocolTests(unittest.TestCase):
    def test_parser(self):
        for text in ['#### 1,234.00', 'Work: 1200 + 34\n#### +1234', '#### 1234.000\n']:
            self.assertEqual(parse_answer(text), 1234)
        for text in ['', '1234', '#### 12,34', '#### NaN', '#### 1/2', '#### 1\n#### 2', '#### 1\nmore text', '#### 1 or 2']:
            self.assertIsNone(parse_answer(text), text)
        self.assertEqual(parse_answer('#### -0.00'), 0)
        result = rewards('#### 2', 'solution\n#### 2.00', [7,8], 2, 'cap')
        self.assertEqual((result['correct'], result['short'], result['cap_terminated']), (1,-1,True))
        self.assertEqual(rewards('#### 3', '#### 2', [7,0], 4, 'eos')['correct'], 0)
        eos_only = rewards('', '#### 2', [0], 4, 'eos')
        self.assertTrue(eos_only['empty'])
        self.assertEqual(eos_only['length'], 1)

    def test_rejections_retain_states_and_baseline(self):
        blocks = np.array([[0., -100., 0.], [-10., 0., -100.]])
        states, accepted = fresh_chain(blocks, np.full((2,2), .5))
        np.testing.assert_array_equal(states, [[0,0,2], [0,1,1]])
        np.testing.assert_array_equal(accepted, [[False,True], [True,False]])
        chain = np.take_along_axis(blocks, states, axis=1)
        self.assertTrue(np.all(contributions(np.array([-2.,-1.]), chain, [0,1,2])[:,0] == 0))

    def test_bootstrap_refits_and_preserves_baseline(self):
        rng = np.random.default_rng(12)
        records = [[(rng.normal(size=16), rng.normal(size=(8,3))) for _ in range(4)] for _ in range(2)]
        draws = bootstrap(records, [0,1,2], 12, np.random.default_rng(13))
        self.assertEqual(draws.shape, (12,3))
        self.assertTrue(np.all(draws[:,0] == 0))
        self.assertTrue(np.all(np.isfinite(draws)))
        self.assertGreater(draws[:,2].std(), 0)
        np.testing.assert_array_equal(draws, bootstrap(records, [0,1,2], 12, np.random.default_rng(13)))


if __name__ == '__main__':
    unittest.main()
