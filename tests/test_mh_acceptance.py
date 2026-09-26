import unittest
import numpy as np
from harness.regularised_objective import fresh_chain
from scripts.llm_regularised_paired_analysis import acceptance_summary


class AcceptanceTests(unittest.TestCase):
    def test_rejection_retains_current_state(self):
        states,accepted=fresh_chain(np.log([[4.,1.,2.,8.]]),[[.5,.4,.99]])
        np.testing.assert_array_equal(states,[[0,0,2,3]])
        np.testing.assert_array_equal(accepted,[[False,True,True]])

    def test_equal_weights_and_counts(self):
        records=[[dict(blocks=np.zeros((2,17)),uniforms=np.full((2,16),.9))]]
        a=acceptance_summary(records,100)
        np.testing.assert_array_equal(a['cumulative'],np.ones(16))
        self.assertEqual(sum(a['accepted_per_step']),32)
        self.assertEqual(sum(a['attempted_per_step']),32)

    def test_equal_prompt_weight_with_unequal_blocks(self):
        yes=dict(blocks=np.zeros((1,17)),uniforms=np.full((1,16),.5))
        no=dict(blocks=np.tile(np.r_[0.,np.full(16,-100.)],(3,1)),uniforms=np.full((3,16),.5))
        a=acceptance_summary([[yes],[no]],100)
        np.testing.assert_array_equal(a['cumulative'],np.full(16,.5))
        self.assertEqual(sum(a['accepted_per_step']),16)
        self.assertEqual(sum(a['attempted_per_step']),64)


if __name__=='__main__':unittest.main()
