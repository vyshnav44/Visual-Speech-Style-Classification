"""Contract tests use synthetic signals; no training or performance estimation."""
import copy
import json
import os
from pathlib import Path
import unittest
import torch
from ccv2.contracts import BASE_FEATURES, NEW_FEATURES, CHANNELS
from ccv2.inference import pack_features, predict_features
from ccv2.video import select_windows
from ccv2.selection import Recording, WindowPolicy
from ccv2.models.motion import MotionTransformer
from ccv2.models.historical import HierarchicalTemporalTransformer

def fixture():
    return dict(selected=[0,1,2,3],values=[[[float(j+1) for j in range(9)] for _ in range(25)] for _ in range(4)],
        validity=[[[True]*9 for _ in range(25)] for _ in range(4)],support=[[True]*25 for _ in range(4)],
        motion_features=list(NEW_FEATURES),motion_values=[[[float(j+2) for j in range(16)] for _ in range(25)] for _ in range(4)],
        motion_validity=[[[True]*16 for _ in range(25)] for _ in range(4)])

class Contracts(unittest.TestCase):
    def test_frozen_feature_order_normalization_and_missingness(self):
        r=fixture();r['validity'][0][0][1]=False;r['values'][0][0][1]=float('nan')
        r['motion_validity'][0][0][2]=False;r['motion_values'][0][0][2]=float('nan')
        base=dict(features=list(BASE_FEATURES),mean=[1.]*9,scale=[2.]*9)
        motion=dict(features=list(NEW_FEATURES),mean=[2.]*16,scale=[4.]*16)
        x=pack_features(r,base,motion)
        self.assertEqual(tuple(x.shape),(1,4,25,51));self.assertEqual(x.dtype,torch.float32)
        self.assertTrue(torch.equal(x[0,1,0,:9],torch.arange(9,dtype=torch.float32)/2))
        self.assertTrue(torch.equal(x[0,1,0,19:35],torch.arange(16,dtype=torch.float32)/4))
        self.assertEqual(float(x[0,0,0,1]),0);self.assertEqual(float(x[0,0,0,10]),0)
        self.assertEqual(float(x[0,0,0,21]),0);self.assertEqual(float(x[0,0,0,37]),0)
        bad=copy.deepcopy(base);bad['features'].reverse()
        with self.assertRaises(ValueError):pack_features(r,bad,motion)
        r['support'][0][3]=False
        with self.assertRaises(ValueError):pack_features(r,base,motion)
    def test_historical_base_iris_masks(self):
        from ccv2.features.base_mask import eye_valid
        row=dict(detected='True',quality_flags='right_iris_y_out_of_range',right_ear=.2,right_iris_x=.5,right_iris_y=float('nan'))
        self.assertFalse(eye_valid(row,'right','iris'));self.assertTrue(eye_valid(row,'right','ear'))
        row['quality_flags']='eye_landmarks_out_of_image'
        self.assertFalse(eye_valid(row,'right','ear'))

    def test_hash_policy_parity_and_abstention(self):
        for count in (0,3,4,5,9,25):
            r=Recording('opaque-person','clip.webm','demo','test',0,125.,torch.zeros(count,25,9),torch.ones(count,25,9,dtype=torch.bool),torch.ones(count,25,dtype=torch.bool),tuple(range(count)))
            expected=[r.window_indices[i] for i in WindowPolicy().select(r)]
            self.assertEqual(select_windows(list(range(count)),r.subject,r.recording),expected)
        result=predict_features(dict(selected=[]))
        self.assertFalse(result['eligible']);self.assertIsNone(result['model_probability']);self.assertIsNone(result['classification'])
    def test_model_dimensions_prefix_and_abstention(self):
        torch.set_num_threads(2)
        for enhanced,channels,parameters in ((False,19,102017),(True,51,104065)):
            model=MotionTransformer(enhanced).eval();self.assertEqual(sum(p.numel() for p in model.parameters()),parameters)
            with torch.inference_mode():logits,skip=model(torch.zeros(1,4,25,channels))
            self.assertTrue(bool(skip[0]));self.assertEqual(float(logits[0]),0)
        self.assertEqual(len(CHANNELS),51)
    @unittest.skipUnless(os.environ.get('CCV2_TEST_ASSETS'),'Requires locally approved private assets')
    def test_all_registered_checkpoint_loads(self):
        directory=os.environ['CCV2_TEST_ASSETS']
        for family in ('historical','reference','enhanced'):
            for seed in (1729,2718,31415):
                out=predict_features(fixture(),directory,family,seed)
                self.assertTrue(out['eligible']);self.assertIn(out['classification'],('scripted','nonscripted'))
                self.assertEqual(out['classification'],'scripted' if out['model_probability']>=.5 else 'nonscripted')
                self.assertFalse(out['probability_is_calibrated'])

if __name__=='__main__':unittest.main()
