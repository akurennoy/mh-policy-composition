import unittest
import numpy as np
from scripts.certificates.common import curve

class ProtocolTests(unittest.TestCase):
    def test_family_and_shift(self):
        u=np.random.default_rng(1).normal(size=(4,8,17))
        a=curve(u,10,.05,144);b=curve(u+100,10,.05,144)
        np.testing.assert_allclose([r['mean'] for r in a['rows']],[r['mean'] for r in b['rows']],atol=1e-12)
        self.assertAlmostEqual(a['penalty'],10*np.sqrt(np.log(2880)/64))
        self.assertGreater(a['penalty'],curve(u,10,.05,16)['penalty'])
    def test_identical_and_clipping(self):
        self.assertTrue(all(r['lower']==0 and abs(r['mean'])<1e-12 for r in curve(np.zeros((2,8,17)),10,.05,144)['rows']))
        u=np.zeros((2,8,17));u[:,:,0]=1000
        a=curve(u,10,.05,144)['rows'][8]
        self.assertEqual(a['clipped_fraction'],1)
        self.assertEqual(a['clipped_mean'],10)
if __name__=='__main__':unittest.main()
