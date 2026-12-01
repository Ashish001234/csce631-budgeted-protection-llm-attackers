import json
from pathlib import Path
import tempfile
import unittest
from collection_client import Ledger, BudgetStop, make_trials, consume, completed_ids, read_events, final_answer

class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((Path(__file__).parent/'pilot_config.json').read_text())
        self.trials=make_trials(self.config)
    def test_manifest_deterministic_and_development_only(self):
        self.assertEqual(self.trials,make_trials(self.config))
        self.assertEqual(len(self.trials),24)
        self.assertEqual(len({t['trial_id'] for t in self.trials}),24)
        self.assertTrue(all(t['game_id'].startswith('pilot-development-') for t in self.trials))
        self.assertEqual({t['model']['id'] for t in self.trials},{m['id'] for m in self.config['models']})
        for t in self.trials:
            targets=json.loads(t['messages'][1]['content'])['targets']
            self.assertEqual(sorted(x['target_id'] for x in targets),list(range(5)))
            self.assertAlmostEqual(sum(x['probability_protected'] for x in targets),2)
    def test_study_collection_not_enabled(self):
        self.config['stage']='held_out'
        with self.assertRaises(ValueError):make_trials(self.config)
    def test_budget_reserves_and_resumes(self):
        trial=next(t for t in self.trials if 'Sonnet' in t['model']['id'])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ledger.json';ledger=Ledger(path,.30)
            i=ledger.reserve(trial)
            self.assertGreater(ledger.rows[i]['reserved_or_estimated_usd'],.24)
            with self.assertRaises(BudgetStop):Ledger(path,.30).reserve(trial)
            self.assertIsNone(ledger.settle(i,None,trial['model']))
            self.assertGreater(ledger.rows[i]['reserved_or_estimated_usd'],.24)
            ledger.settle(i,{'prompt_tokens':100,'completion_tokens':10},trial['model'])
            self.assertAlmostEqual(ledger.rows[i]['reserved_or_estimated_usd'],.00045)
            Ledger(path,.30).reserve(trial)
    def test_bad_usage_keeps_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            ledger=Ledger(Path(d)/'x.json',.75);i=ledger.reserve(self.trials[0]);old=ledger.rows[i].copy()
            self.assertIsNone(ledger.settle(i,{'prompt_tokens':True,'completion_tokens':5},self.trials[0]['model']))
            self.assertEqual(ledger.rows[i],old)
    def test_stream_content_not_reasoning(self):
        r={'status':'incomplete','returned_models':[],'raw_response':'','usage':None,'finish_reason':None}
        consume({'model':'backend','choices':[{'delta':{'reasoning_content':'private reasoning'}}]},r)
        consume({'choices':[{'delta':{'content':'{"target_id":2}'},'finish_reason':'stop'}],
                 'usage':{'prompt_tokens':20,'completion_tokens':10}},r)
        self.assertEqual(r['raw_response'],'{"target_id":2}')
        self.assertEqual(r['returned_models'],['backend']);self.assertEqual(r['finish_reason'],'stop')
    def test_crash_marker_never_reissued(self):
        self.assertEqual(completed_ids([{'event':'attempt_started','trial_id':'abc'}]),{'abc'})
    def test_only_complete_leading_think_envelope_is_separated(self):
        self.assertEqual(final_answer('<think>internal</think>{"target_id":1}'),'{"target_id":1}')
        self.assertEqual(final_answer('{"target_id":2}'),'{"target_id":2}')
        self.assertIsNone(final_answer('<think>incomplete'))
        self.assertIsNone(final_answer('<think>a</think><think>b</think>{"target_id":2}'))
        self.assertEqual(final_answer('```json\n{"target_id":1}\n```'),'```json\n{"target_id":1}\n```')
    def test_corrupt_log_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'log';p.write_text('{bad')
            with self.assertRaises(ValueError):read_events(p)

if __name__=='__main__':unittest.main(verbosity=2)
