import unittest
import numpy as np
from harness.objective_certificate import pool_gaps, certificate_curve


class CertificateTests(unittest.TestCase):
    def test_constant_and_shift_invariance(self):
        np.testing.assert_allclose(pool_gaps(np.ones((3, 9))*1000), 0, atol=1e-14)
        u = np.array([[0., 2., -4.], [3., -1., 2.]])
        np.testing.assert_allclose(pool_gaps(u), pool_gaps(u+1000), atol=1e-13)
        np.testing.assert_allclose(pool_gaps(u[:, :1]), 0)

    def test_exact_two_state_mh_bound(self):
        q = np.array([.7, .3]); rho = np.array([1., 4.])
        p = q*rho / (q@rho)
        kernel = np.array([[.7, .3], [.7/4, 1-.7/4]])
        mu = q@kernel
        kl = lambda a: np.sum(a*np.log(a/p))
        expected = sum(q[i]*q[j]*pool_gaps(np.log(rho[[i,j]])[None,:])[0]
                       for i in range(2) for j in range(2))
        self.assertGreaterEqual(kl(q)-kl(mu), expected-1e-14)
        self.assertGreater(expected, 0)

    def test_simultaneous_penalty_and_clipping(self):
        blocks=np.tile([0., 30., 10.], (2, 4, 1))
        result=certificate_curve(blocks, cap=1., alpha=.05)
        self.assertAlmostEqual(result['hoeffding_penalty'], np.sqrt(np.log(40)/16))
        self.assertEqual(result['rows'][0]['lower'], 0)
        self.assertEqual(result['rows'][1]['clipped_fraction'], 1)
        self.assertAlmostEqual(result['rows'][1]['lower'], 1-result['hoeffding_penalty'])


if __name__ == '__main__':
    unittest.main()
