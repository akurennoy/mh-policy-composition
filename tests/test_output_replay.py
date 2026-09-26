import unittest
import numpy as np
from scripts.output_evaluation.replay import sir_weights, vote_index, replay_group, bootstrap_means
from harness.gsm_rewards import rewards

class ReplayTests(unittest.TestCase):
    def pool(self):
        rows=[]
        for i in range(17):
            text='#### '+str(i%2)
            ids=list(range(i+1))
            rows.append(dict(proposal=i,text=text,token_ids=ids,termination='eos',log_rho=float(i),
                acceptance_uniform=None if i==0 else .5,metrics=rewards(text,'#### 1',ids,1024,'eos')))
        return rows
    def test_sir_stable(self):
        np.testing.assert_allclose(sir_weights([9000,9000]),[.5,.5])
        np.testing.assert_allclose(sir_weights([-10000,10000]),[0,1])
        with self.assertRaises(ValueError):sir_weights([float('nan')])
    def test_vote(self):
        self.assertEqual(vote_index(['invalid','#### 2','#### 1']),1)
        self.assertEqual(vote_index(['#### 2','#### 1','#### 1.0']),1)
        self.assertEqual(vote_index(['invalid','also invalid']),0)
    def test_m1_and_cost(self):
        rows=self.pool();out,indices,d=replay_group(rows,'#### 1',1024,'key')
        for method in range(4):np.testing.assert_array_equal(out[0,method],out[0,0])
        self.assertEqual(indices[-1,0],16) # all increasing proposals accepted
        self.assertEqual(out[-1,1,6],153)
        self.assertEqual(out[-1,0,6],1)
        self.assertEqual(out[-1,1,1],17)
        self.assertTrue(np.all(d[:,0]>=1))
    def test_incomplete_and_corruption(self):
        rows=self.pool()
        with self.assertRaises(ValueError):replay_group(rows[:-1],'#### 1',1024,'key')
        rows[2]['metrics']['correct']=999
        with self.assertRaises(ValueError):replay_group(rows,'#### 1',1024,'key')
    def test_cap(self):
        rows=self.pool();rows[0].update(token_ids=[1]*1024,termination='cap')
        rows[0]['metrics']=rewards(rows[0]['text'],'#### 1',rows[0]['token_ids'],1024,'cap')
        out,_,_=replay_group(rows,'#### 1',1024,'key')
        self.assertEqual(out[0,0,5],1)
        self.assertEqual(out[0,0,1],1024)
    def test_prompt_pairing(self):
        x=np.arange(12.).reshape(4,3)
        paired=np.stack([x,x+3],axis=1)
        boot=bootstrap_means(paired,100)
        np.testing.assert_allclose(boot[:,1]-boot[:,0],3)
        np.testing.assert_array_equal(boot,bootstrap_means(paired,100))
if __name__=='__main__':unittest.main()
