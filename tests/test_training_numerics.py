import unittest
import torch
from harness.training_numerics import training_attention_masks, nonfinite_gradients


class TrainingNumericsTests(unittest.TestCase):
    def test_real_attention_edges_and_nonempty_padding_rows(self):
        valid=torch.arange(739)[None,:] < torch.tensor([200,739])[:,None]
        masks=training_attention_masks(valid,512)
        pos=torch.arange(739)
        distance=pos[:,None]-pos[None,:]
        for name,mask in masks.items():
            expected=(distance>=0)[None,None] & valid[:,None,None,:]
            if name=='sliding_attention': expected=expected & (distance<512)[None,None]
            for b in range(len(valid)):
                self.assertTrue(torch.equal(mask[b,0,valid[b]],expected[b,0,valid[b]]))
            self.assertTrue(mask.any(-1).all())
            self.assertFalse(expected[0,0,-1].any() if name=='sliding_attention' else False)
            added=mask[0,0,~valid[0]] & ~expected[0,0,~valid[0]]
            self.assertTrue(torch.equal(added.sum(-1),torch.ones((539,),dtype=torch.long)))

    def test_scored_outputs_and_gradients_match_unpadded_sequences(self):
        torch.manual_seed(3)
        valid=torch.arange(9)[None,:] < torch.tensor([2,9])[:,None]
        mask=training_attention_masks(valid,4)['sliding_attention']
        q,k,v=[torch.randn(2,2,9,8,requires_grad=True) for _ in range(3)]
        out=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        loss=(out*valid[:,None,:,None]).sum(); loss.backward()
        for b,length in enumerate([2,9]):
            qi,ki,vi=[t.detach()[b:b+1,:,:length].clone().requires_grad_() for t in [q,k,v]]
            unpadded_mask=training_attention_masks(torch.ones(1,length,dtype=torch.bool),4)['sliding_attention']
            expected=torch.nn.functional.scaled_dot_product_attention(qi,ki,vi,attn_mask=unpadded_mask)
            expected.sum().backward()
            torch.testing.assert_close(out[b:b+1,:,:length],expected)
            for full,part in zip([q,k,v],[qi,ki,vi]):
                torch.testing.assert_close(full.grad[b:b+1,:,:length],part.grad)
                self.assertTrue(torch.isfinite(full.grad).all())

    def test_gradient_check_reports_without_mutation(self):
        p=torch.nn.Parameter(torch.zeros(2)); p.grad=torch.tensor([1.,float('nan')])
        self.assertEqual(nonfinite_gradients([('adapter',p)]),['adapter'])
        self.assertEqual(p.grad[0],1.)
        self.assertTrue(torch.isnan(p.grad[1]))

    def test_reject_left_padding(self):
        with self.assertRaises(ValueError): training_attention_masks(torch.tensor([[0,1,1]]),2)


if __name__=='__main__':unittest.main()
