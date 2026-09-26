import unittest
import numpy as np
from harness.sir_objective import sir_contributions


class SIRObjectiveTests(unittest.TestCase):
    def test_constant_weights(self):
        got=sir_contributions(np.full(32,1000.),np.full((4,5),1000.),[0,1,2,4])
        np.testing.assert_allclose(got,0,atol=1e-10)

    def test_exact_two_candidate_two_state_objective(self):
        q=np.array([.5,.5]); weights=np.array([1.,4.]); u=np.log(weights)
        blocks=np.array([[a,b] for a in u for b in u])
        # One fitting competitor: the balanced fitting pool integrates q exactly.
        got=sir_contributions(u,blocks,[0,1]).mean(0)
        law=np.array([.25+.5/5,.25+.5*4/5])
        target=q*weights/(q@weights)
        kl=lambda v: np.sum(v*np.log(v/target))
        self.assertAlmostEqual(got[1],kl(q)-kl(law),places=12)
        self.assertEqual(got[0],0)
        shifted=sir_contributions(u+1000,blocks+1000,[0,1])
        np.testing.assert_allclose(shifted.mean(0),got,atol=1e-10)


if __name__=='__main__':unittest.main()
