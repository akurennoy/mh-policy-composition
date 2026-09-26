import unittest
import numpy as np
from harness.llm_tree import enumerate_tree, mh_laws, sir_laws, direct_sir, certificate, evaluate


def fixture():
    # EOS=0 can terminate at the root. Non-EOS continuation 1 has a second node.
    logits = np.asarray([[[2.,1.],[1.,-1.],[0.,1.]],
                         [[1.,2.],[-2.,1.],[2.,0.]]])
    return dict(prefix_tokens=np.array([[-1],[1]]), depth=np.array([0,1]),
        allowed_tokens=np.array([[0,1],[0,1]]), logits=logits,
        full_log_normalizers=np.logaddexp.reduce(logits,axis=2)+.3, eos_ids=np.array([0]))


class TreeTests(unittest.TestCase):
    def test_early_eos_and_masking(self):
        tree=fixture();p=enumerate_tree(tree,.5,2,2)
        self.assertEqual(p['leaf_tokens'],[(0,),(1,0),(1,1)])
        self.assertAlmostEqual(float(p['q'].sum()),1,places=14)
        self.assertLess(p['target_identity_error'],1e-14)
        restricted=enumerate_tree(tree,.5,1,2)
        self.assertEqual(restricted['leaf_tokens'],[(0,)])
        self.assertEqual(float(restricted['q'][0]),1.)

    def test_degenerate_cases(self):
        for weight,horizon,identical in [(.5,1,False),(0.,2,False),(1.,2,False),(.5,2,True)]:
            tree=fixture()
            if identical:tree['logits'][:,2]=tree['logits'][:,1]
            p=enumerate_tree(tree,weight,2,horizon)
            np.testing.assert_allclose(p['q'],np.exp(p['logp']),atol=1e-14)

    def test_mh_dense_and_sir_repeated_draws(self):
        q=np.array([.12,.31,.57]);lr=np.array([-3.,-.7,0.])
        accept=np.exp(np.minimum(lr[None,:]-lr[:,None],0))
        kernel=q[None,:]*accept
        kernel[np.diag_indices(3)]+=1-kernel.sum(axis=1)
        budgets=[1,2,3,5,9]
        mh,_=mh_laws(q,lr,budgets);sir,_=sir_laws(q,lr,[1,2,3,5])
        for m in budgets:
            np.testing.assert_allclose(mh[m],q@np.linalg.matrix_power(kernel,m-1),atol=2e-14)
        for m in [1,2,3,5]:
            np.testing.assert_allclose(sir[m],direct_sir(q,lr,m),atol=2e-13)

    def test_m1_and_precision_gate(self):
        result=evaluate(fixture(),.5,2,2,[1,2,3,5,9],100000,92)
        row=result['rows'][0]
        self.assertEqual(row['mh_gain'],0.)
        self.assertEqual(row['sir_gain'],0.)
        self.assertEqual(row['expected_certificate'],0.)
        self.assertLess(result['validation']['maximum_kl_precision_change'],1e-10)

    def test_constant_weights(self):
        q=np.array([.2,.3,.5]);lr=np.full(3,-.71)
        mh,_=mh_laws(q,lr,[1,2,9]);sir,_=sir_laws(q,lr,[1,2,9])
        for law in [*mh.values(),*sir.values()]:
            np.testing.assert_allclose(law,q,atol=2e-14)
        for row in certificate(q,lr,[1,2,9],10000,54).values():
            self.assertLess(abs(row['mean']),1e-14)


if __name__=='__main__':unittest.main()
