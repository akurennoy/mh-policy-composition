import unittest
from scripts.output_evaluation.serving_profile import selection_times

class ProfileTests(unittest.TestCase):
    def test_selection_matches_expected(self):
        samples=[dict(log_rho=0.,text='#### 1'),dict(log_rho=10000.,text='#### 2'),dict(log_rho=-10000.,text='#### 2')]
        times,indices=selection_times(samples,'key')
        self.assertEqual(indices,dict(q=0,mh=1,sir=1,vote=1))
        self.assertTrue(all(t>=0 for t in times.values()))
if __name__=='__main__':unittest.main()
