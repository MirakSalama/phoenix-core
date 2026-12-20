"""Offline guardrails for the bounded Bonsai calibration and both client bindings."""
import json,sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import bonsai_core as b, engine, client, flow
sys.path.insert(0,str(b.LAB))

class Selection(unittest.TestCase):
    def choose(self,fast,corrupt=False):
        class Device:
            k=2048
            def project(self,w,x):
                return np.array([1.0 if corrupt and self.use_bank else 0.0],dtype='f')
        times=[0,1]
        for i in range(5):
            for use in (i%2,1-i%2):
                times.extend([0,.001 if fast and use else .002])
        with patch.dict(sys.modules,ternary=type('Config',(),{'ROWS':2048})),patch.object(b.time,'perf_counter',side_effect=times):
            return b.calibrate(Device(),np.empty((2048,1)))
    def test_speed_gate(self):
        self.assertEqual('resident',self.choose(True)['strategy'])
        self.assertEqual('staged',self.choose(False)['strategy'])
    def test_accuracy_gate(self):
        self.assertFalse(self.choose(True,True)['exact'])
        self.assertEqual('staged',self.choose(True,True)['strategy'])
    def test_binding(self):
        for alias,path in b.PATHS.items():
            self.assertEqual(path.stat().st_size,b.FILES[alias][2])
            self.assertEqual(engine.binding(path),(alias,None))
            self.assertEqual(client.MODELS[alias][1],alias)
            self.assertEqual(flow.stage(alias,16)['strategy'],'ternary')
            with self.assertRaises(ValueError):flow.stage(alias,20)
    def test_template(self):
        for path in b.PATHS.values():
            t=b.get_tokenizer(path)
            ids=t.encode(b.render([dict(role='user',content='Hi')])).ids
            self.assertEqual(ids.count(t.token_to_id('<|im_start|>')),2)
            self.assertEqual(ids.count(248046),1)
            self.assertEqual(t.encode('The capital of France is').ids,[760,6511,314,9338,369])
    def test_reject_out_of_range(self):
        with self.assertRaises(ValueError):engine.Session('bonsai2').generate_ids([248320],2)
        with self.assertRaises(ValueError):engine.Session('lfm3').generate_ids([248046],2)
if __name__=='__main__':unittest.main()
