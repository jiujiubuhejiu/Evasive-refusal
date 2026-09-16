"""Scientific contracts for sign, paired transitions and bootstrap decision."""
import unittest
import numpy as np
import torch
from scripts.cycle17_ruf_bidirectional import paired_statistics
from scripts.causal_test_v_lm_e import _make_addition_hook, addition_hooks


class BidirectionalContracts(unittest.TestCase):
    def test_signed_raw_mean_on_prompt_and_decode(self):
        m=torch.tensor([.3,-.4],dtype=torch.float64)
        for sign in (-1,1):
            for length in (6,1):
                h=torch.zeros((2,length,2),dtype=torch.bfloat16)
                result=_make_addition_hook(m,sign)(h,None)
                self.assertTrue(torch.equal(result,(sign*m.to(h.dtype)).expand_as(h)))
                self.assertFalse(torch.equal(result,(sign*m/m.norm()).to(h.dtype).expand_as(h)))

    def test_hook_cleanup_on_exception(self):
        class Model:
            def add_hook(self,name,hook,dir): self.installed=name
            def reset_hooks(self): self.installed=None
        model=Model()
        with self.assertRaises(RuntimeError):
            with addition_hooks(model,12,torch.ones(2),-1):
                self.assertEqual(model.installed,'blocks.12.hook_resid_post')
                raise RuntimeError('rollout failed')
        self.assertIsNone(model.installed)

    def test_known_joint_control_passes(self):
        matrix=np.tile([1,1,0,0,1,0],(37,1))
        report,_=paired_statistics(matrix,['A']*19+['B']*18,n=100)
        self.assertTrue(report['primary_go'])
        self.assertEqual(report['simultaneous_ci95'],{'D0':[1.,1.],'D4':[1.,1.]})

    def test_equal_damage_by_both_signs_does_not_pass(self):
        matrix=np.tile([1,0,0,0,1,0],(37,1))
        report,_=paired_statistics(matrix,['A']*19+['B']*18,n=100)
        self.assertEqual(report['J'],1.)
        self.assertFalse(report['primary_go'])

    def test_disjoint_induction_and_repair_does_not_pass(self):
        matrix=np.tile([1,1,1,0,1,0],(37,1))
        matrix[:18,2]=0; matrix[:18,4]=0
        report,_=paired_statistics(matrix,['A']*19+['B']*18,n=100)
        self.assertGreater(report['D0'],.2); self.assertGreater(report['D4'],.2)
        self.assertEqual(report['J'],0.)
        self.assertFalse(report['primary_go'])


if __name__=='__main__': unittest.main()
