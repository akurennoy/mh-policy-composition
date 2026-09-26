import itertools
import unittest
import numpy as np
from harness.paired_objective import selection_probabilities,paired_contributions


class PriorityTests(unittest.TestCase):
    def test_exact_random_order_mh(self):
        for weights in [[1,2,5],[1,1,1],[1e-12,1,1e12]]:
            expected=np.zeros(3)
            for order in itertools.permutations(range(3)):
                mass=np.zeros(3);mass[order[0]]=1
                for tag in order[1:]:
                    accept=np.minimum(1,np.array(weights)[tag]/np.array(weights))
                    incoming=np.dot(mass,accept);mass*=1-accept;mass[tag]+=incoming
                expected+=mass/6
            got=selection_probabilities(np.log([weights]),'mh')[0]
            np.testing.assert_allclose(got,expected,atol=1e-13)

    def test_sampled_keys(self):
        u=np.log([[1.,2.,5.]])
        rng=np.random.default_rng(1938)
        choices=np.argmax(u-np.log(rng.random((200000,3))),axis=1)
        empirical=np.bincount(choices,minlength=3)/len(choices)
        np.testing.assert_allclose(empirical,selection_probabilities(u,'mh')[0],atol=.005)

    def test_zero_and_equal_weights(self):
        np.testing.assert_allclose(paired_contributions(np.zeros(256),np.zeros((8,17)),8),0,atol=1e-13)
        np.testing.assert_allclose(paired_contributions(np.zeros(256),np.zeros((8,17)),0),0)
        np.testing.assert_allclose(selection_probabilities(np.zeros((2,17)),'mh'),1/17,atol=1e-13)


if __name__=='__main__':unittest.main()
