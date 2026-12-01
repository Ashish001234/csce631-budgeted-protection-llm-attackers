import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import calibration_client as cc
from collection_client import BudgetStop

class CalibrationTests(unittest.TestCase):
    def test_manifest_is_balanced_calibration_only(self):
        m=cc.make_manifest();self.assertEqual(m,cc.make_manifest());ts=m['trials'];self.assertEqual(len(ts),600)
        self.assertEqual(len({t['trial_id'] for t in ts}),600)
        allowed={g['game_id'] for g in json.loads((cc.ROOT/'data/calibration.json').read_text())}
        self.assertEqual({t['game_id'] for t in ts},allowed)
        for start in range(0,600,120):
            block=ts[start:start+120];self.assertEqual(len({(t['model']['id'],t['game_id'],t['policy']) for t in block}),120)
            self.assertEqual({t['repeat'] for t in block},{start//120})
        self.assertEqual({t['policy'] for t in ts},{'uniform','loss_weighted','random'})
    def test_budget_counts_other_local_usage(self):
        with tempfile.TemporaryDirectory() as d, patch.object(cc,'DIRECTORY',Path(d)):
            b=cc.RollingBudget(5);t=cc.make_manifest()['trials'][0]
            with patch.object(b,'totals',return_value=(4.99,0)):
                with self.assertRaises(BudgetStop):b.reserve(t)
            with patch.object(b,'totals',return_value=(0,9.99)):
                with self.assertRaises(BudgetStop):b.reserve(t)
            self.assertEqual(b.rows,[])
    def test_unknown_usage_stays_reserved(self):
        with tempfile.TemporaryDirectory() as d, patch.object(cc,'DIRECTORY',Path(d)):
            b=cc.RollingBudget(5);t=cc.make_manifest()['trials'][0]
            with patch.object(b,'totals',return_value=(0,0)):i=b.reserve(t)
            old=b.rows[i].copy()
            self.assertIsNone(b.settle(i,{'usage':{'prompt_tokens':1,'completion_tokens':2,'total_tokens':99}},t['model']))
            self.assertEqual(b.rows[i],old)
            self.assertIsNotNone(b.settle(i,{'usage':{'prompt_tokens':1,'completion_tokens':2,'total_tokens':3}},t['model']))
            self.assertTrue(b.rows[i]['usage_known'])
    def test_budget_cannot_exceed_amended_cap(self):
        with self.assertRaises(ValueError):cc.RollingBudget(10.01)

if __name__=='__main__':unittest.main()
