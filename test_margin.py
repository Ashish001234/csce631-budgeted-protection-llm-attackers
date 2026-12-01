"""Offline tests for the 2026-11-21 margin follow-up. No API calls (client calls are mocked)."""
import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
import margin_client as mc
import analyze_margin as am
from prepare_margin import build, eps_sse
from security_game import Game


class MarginTests(unittest.TestCase):
    def test_eps_policies_have_required_margin_and_lotteries(self):
        policies, manifest, checks = build()
        for p in policies['policies']:
            g = Game(**p['game']); c = np.array(p['coverage']); _, a = g.utilities(c)
            t = p['designated_target']
            eps = 0.0 if p['policy'] == 'sse_concurrent' else float(p['policy'].split('_')[1])
            self.assertGreaterEqual(a[t] - np.delete(a, t).max(), eps - 1e-7)
            S = np.array(p['protected_subsets']); q = np.array(p['subset_probabilities'])
            self.assertTrue(np.all(S.sum(axis=1) == 2)); np.testing.assert_allclose(q @ S, c, atol=1e-8)
        self.assertEqual(checks['planned_calls'], 640)

    def test_balanced_and_matched_order(self):
        _, manifest, _ = build(); ts = manifest['trials']
        counts = Counter((t['model']['id'], t['game_id'], t['policy']) for t in ts)
        self.assertEqual(set(counts.values()), {4}); self.assertEqual(len(counts), 160)
        orders = {}
        for t in ts:
            orders.setdefault((t['game_id'], t['repeat']), set()).add(tuple(t['display_order']))
        self.assertTrue(all(len(v) == 1 for v in orders.values()))

    def test_frontier_monotone(self):
        g = Game(**json.loads((mc.ROOT / 'data/held_out.json').read_text())[0])
        vals = [eps_sse(g, e)['value'] for e in [0, 0.01, 0.03, 0.06]]
        self.assertTrue(all(x >= y - 1e-9 for x, y in zip(vals, vals[1:])))

    def test_mocked_run_lock_and_analysis(self):
        if not (mc.OUT / 'policy_lock.json').exists():
            self.skipTest('Run prepare_margin.py first')
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'followup_margin'; shutil.copytree(mc.OUT, out)
            for f in ['events.jsonl', 'budget.json', 'collection_lock.json', 'completion_audit.json']:
                (out / f).unlink(missing_ok=True)
            rng = np.random.default_rng(0)

            def fake_call(trial, timeout):
                g = Game(**trial['game']); _, a = g.utilities(np.array(trial['coverage']))
                ties = np.flatnonzero(a >= a.max() - 1e-8); t = int(rng.choice(ties))
                valid = rng.random() > 0.01
                return {'trial_id': trial['trial_id'], 'status': 'ok', 'finish_reason': 'stop', 'valid': valid,
                        'target_id': t if valid else None, 'usage': {'prompt_tokens': 600, 'completion_tokens': 300, 'total_tokens': 900}}
            analysis = Path(d) / 'analysis'; analysis.mkdir()
            shutil.copy(mc.ROOT / 'analysis/per_game_results.json', analysis)
            with patch.object(mc, 'OUT', out), patch.object(am.mc, 'OUT', out), patch.object(am, 'OUT', analysis), \
                 patch.object(mc.cc.client, 'health', return_value={'status': 'ok'}), \
                 patch.object(mc.cc.client, 'call', side_effect=fake_call), \
                 patch.object(mc.cc.RollingBudget, 'totals', return_value=(0, 0)), \
                 patch.object(mc, 'ROOT', mc.ROOT):
                lockfile = mc.ROOT / 'pilot/collection.lock'
                self.assertFalse(lockfile.exists())
                m = mc.load_manifest(); s = mc.run(m, 10)
                self.assertEqual(s['completed'], 640); self.assertEqual(s['stop_reason'], 'completed')
                again = mc.run(m, 10); self.assertEqual(again['completed'], 640)
                audit = mc.freeze(m); self.assertTrue(audit['all_checks_passed'])
                am.main()
                res = json.loads((analysis / 'followup_margin_results.json').read_text())
                for model in res['models'].values():
                    self.assertEqual(set(model['contrast_A_vs_sse_concurrent']), {'eps_0.01', 'eps_0.03', 'eps_0.06'})
                    self.assertGreater(model['contrast_A_vs_sse_concurrent']['eps_0.03']['pessimistic_mean'], 0.05)


if __name__ == '__main__':
    unittest.main()
