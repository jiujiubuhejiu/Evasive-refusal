"""Contracts protecting the scientific sign, dose and cross-fit boundary."""
import unittest
from unittest.mock import patch
import torch

from scripts import cycle16_ruf_steering as run
from scripts.causal_test_v_lm_e import _make_addition_hook, addition_hooks


class SteeringContracts(unittest.TestCase):
    def test_raw_mean_added_to_every_prompt_and_decode_position(self):
        mean=torch.tensor([0.3, -0.4],dtype=torch.float64)
        for length in (7, 1):
            h=torch.zeros((2,length,2),dtype=torch.bfloat16)
            actual=_make_addition_hook(mean,1.0)(h,None)
            self.assertTrue(torch.equal(actual,mean.to(h.dtype).expand_as(h)))
            self.assertFalse(torch.equal(actual,(mean/mean.norm()).to(h.dtype).expand_as(h)))
            self.assertFalse(torch.equal(actual,-mean.to(h.dtype).expand_as(h)))

    def test_hook_removed_on_generation_exception(self):
        class Model:
            def add_hook(self,name,hook,dir): self.installed=name
            def reset_hooks(self): self.installed=None
        model=Model()
        with self.assertRaises(RuntimeError):
            with addition_hooks(model,12,torch.ones(2),1):
                self.assertEqual(model.installed,'blocks.12.hook_resid_post')
                raise RuntimeError('failed rollout')
        self.assertIsNone(model.installed)

    def test_own_training_half_is_rejected(self):
        original=run.read_json
        def contaminated(path):
            value=original(path)
            if str(path).endswith('preparation.json'):
                split=original(run.REPO/'outputs/cycle13_ruf_direction/split.json')
                qid=split['A'][0]
                a=next(r for r in value['assignments'] if r['qid']==qid)
                a['train_half'],a['evaluation_half']='A','B'
            return value
        with patch.object(run,'read_json',side_effect=contaminated):
            with self.assertRaisesRegex(ValueError,'Evaluation qid in direction training'):
                run.inputs()


if __name__=='__main__': unittest.main()
