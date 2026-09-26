import tempfile
import unittest
from pathlib import Path
import torch
from scripts.llm_regularised_train import save_training_checkpoint


class TinyAdapter(torch.nn.Linear):
    def save_pretrained(self, directory):
        torch.save(self.state_dict(), directory/'weights.pt')


class CheckpointTests(unittest.TestCase):
    def test_next_adam_update_matches_after_restore(self):
        torch.manual_seed(17)
        model=TinyAdapter(3,2)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
        def update(m,opt):
            opt.zero_grad()
            m(torch.randn(5,3)).square().mean().backward()
            opt.step()
        update(model,optimizer)
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)/'checkpoint'
            save_training_checkpoint(model,optimizer,directory,4,{'data':'fixture'})
            update(model,optimizer)
            restored=TinyAdapter(3,2)
            restored.load_state_dict(torch.load(directory/'weights.pt',weights_only=True))
            state=torch.load(directory/'training_state.pt',weights_only=True)
            restored_optimizer=torch.optim.AdamW(restored.parameters(),lr=.5)
            restored_optimizer.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['torch_rng'])
            update(restored,restored_optimizer)
            self.assertEqual(state['step'],4)
            self.assertEqual(state['signature'],{'data':'fixture'})
            for a,b in zip(model.parameters(),restored.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertFalse((directory/'training_state.pt.tmp').exists())


if __name__=='__main__':unittest.main()
