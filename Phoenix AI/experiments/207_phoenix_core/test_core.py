"""Policy and saved-run regression checks, without opening an NPU context."""
import unittest
from unittest.mock import patch
import core
from core import H,decide,select,scenario_for,summarize,signature
class TestCore(unittest.TestCase):
 def test_gate(self):
  a=dict(ms=10,ok=True,case='0',ids=[5])
  def pairs(*values):return [(a,dict(a,ms=v)) for v in values]
  self.assertEqual(decide(pairs(8,8,8,8,8))['tiles'],16)
  self.assertEqual(decide(pairs(9.8,9.8,9.8,9.8,9.8))['tiles'],20)
  self.assertEqual(decide(pairs(7,7,9,9.9,9.9))['tiles'],20)
  with self.assertRaises(ValueError):decide(pairs(7,7))
  for bad in (dict(ok=False),dict(ids=[6]),dict(case='1')):
   with self.assertRaises(ValueError):decide([(a,dict(a,ms=5,**bad))]*5)
 def test_cache(self):
  for m in ('gemma','vision'):
   with patch.object(core,'calibrate',side_effect=AssertionError):
    r=select(m)
    self.assertEqual(r,summarize(m,H/'runs'/r['path'],signature(m)))
   with patch.object(core,'signature',return_value='different'),patch.object(core,'calibrate',side_effect=RuntimeError):
    with self.assertRaises(RuntimeError):select(m)
   self.assertEqual(select(m),r)
 def test_routes(self):
  for m,f,s in [('gemma','prompt.txt','short'),('vision','small.npy','small'),('vision','full.npy','full')]:
   self.assertEqual(scenario_for(m,H/'examples'/f),s)
  self.assertEqual(scenario_for('gemma',H/'core.py'),'mixed')
  with self.assertRaises(ValueError):signature('yolo')
if __name__=='__main__':unittest.main()
