import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import evaluation_client as ev
from prepare_evaluation import build

class EvaluationTests(unittest.TestCase):
    def test_reproducible_policies_and_manifest(self):
        policies,manifest,checks=build()
        self.assertEqual(policies,json.loads((ev.OUT/'policies.json').read_text()))
        self.assertEqual(manifest,ev.load_manifest())
        self.assertEqual(checks['failed_optimizer_starts'],0)
    def test_balanced_requests_and_matched_order(self):
        ts=ev.load_manifest()['trials'];self.assertEqual(len(ts),1600)
        self.assertEqual(len({t['trial_id'] for t in ts}),1600)
        counts=Counter((t['model']['id'],t['game_id'],t['policy']) for t in ts)
        self.assertEqual(set(counts.values()),{10});self.assertEqual(len(counts),160)
        orders={}
        for t in ts:orders.setdefault((t['game_id'],t['repeat']),set()).add(tuple(t['display_order']))
        self.assertTrue(all(len(v)==1 for v in orders.values()))
    def test_policy_lotteries_protect_exactly_two(self):
        rows=json.loads((ev.OUT/'policies.json').read_text())['policies']
        for r in rows:
            S=np.array(r['protected_subsets']);p=np.array(r['subset_probabilities']);c=np.array(r['coverage'])
            self.assertTrue(np.all(S.sum(axis=1)==2));self.assertTrue(np.all(p>=0));self.assertAlmostEqual(p.sum(),1)
            np.testing.assert_allclose(p@S,c,atol=1e-8)
    def test_budget_includes_previous_stages_and_own_reservations(self):
        with tempfile.TemporaryDirectory() as d,patch.object(ev,'OUT',Path(d)):
            b=ev.EvaluationBudget(10);t=json.loads((Path(ev.ROOT)/'evaluation/manifest.json').read_text())['trials'][0]
            with patch.object(ev.cc.RollingBudget,'totals',return_value=(9.99,0)):
                with self.assertRaises(ev.cc.client.BudgetStop):b.reserve(t)
            with patch.object(ev.cc.RollingBudget,'totals',return_value=(8.01,.2)):
                b.reserve(t);project,other=b.totals()
                self.assertGreater(project,8.01);self.assertEqual(other,.2)
                self.assertFalse(b.rows[0]['usage_known'])
    def test_modified_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as d,patch.object(ev,'OUT',Path(d)):
            source=ev.ROOT/'evaluation'
            for name in ['policy_lock.json','policies.json','manifest.json','policy_checks.json']:(Path(d)/name).write_bytes((source/name).read_bytes())
            (Path(d)/'manifest.json').write_text('{}')
            with self.assertRaises(ValueError):ev.load_manifest()

if __name__=='__main__':unittest.main()
