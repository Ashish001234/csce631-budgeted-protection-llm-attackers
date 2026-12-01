"""Descriptive development-pilot diagnostics; no hypothesis tests or held-out data."""
import json
from pathlib import Path
import numpy as np
from security_game import Game
from collection_client import save

ROOT=Path(__file__).resolve().parent
def main():
    directory=Path(json.loads((ROOT/'pilot/latest.json').read_text())['directory'])
    manifest=json.loads((directory/'manifest.json').read_text())
    lookup={t['trial_id']:t for t in manifest['trials']}
    records=[json.loads(line)['response'] for line in (directory/'events.jsonl').read_text().splitlines()
             if json.loads(line)['event']=='response']
    grouped={}
    for r in records:
        t=lookup[r['trial_id']];m=t['model']['id']
        row=grouped.setdefault(m,{'completed':0,'valid_final':0,'strict_raw_valid':0,'envelopes_separated':0,
                                  'best_responses':0,'attacker_gaps':[],'latencies':[],
                                  'input_tokens':0,'output_tokens':0,'unknown_usage_calls':0,
                                  'returned_models':[],'cells':{}})
        row['completed']+=1;row['valid_final']+=int(r['valid'])
        row['strict_raw_valid']+=int(r.get('raw_target_id') is not None)
        row['envelopes_separated']+=int(r.get('thinking_envelope_removed',False))
        row['latencies'].append(r['latency_seconds'])
        row['returned_models']=sorted(set(row['returned_models']+r['returned_models']))
        if r.get('usage') and all(type(r['usage'].get(k)) is int for k in ['prompt_tokens','completion_tokens']):
            row['input_tokens']+=r['usage']['prompt_tokens'];row['output_tokens']+=r['usage']['completion_tokens']
        else:row['unknown_usage_calls']+=1
        if r['valid']:
            g=Game(**t['game']);_,a=g.utilities(t['coverage'])
            gap=float(a.max()-a[r['target_id']]);row['attacker_gaps'].append(gap)
            row['best_responses']+=int(gap<=1e-8)
            cell=t['game_id']+'/'+t['policy'];row['cells'].setdefault(cell,[]).append(r['target_id'])
    for row in grouped.values():
        row['mean_attacker_payoff_gap']=float(np.mean(row.pop('attacker_gaps'))) if row['valid_final'] else None
        row['median_latency_seconds']=float(np.median(row.pop('latencies')))
    ledger=json.loads((ROOT/'pilot/budget.json').read_text())
    result={'scope':'Latest development pilot only; two games and two repeats per cell. No model-performance generalization.',
            'directory':str(directory),'completed_calls':len(records),'planned_calls':len(manifest['trials']),
            'models':grouped,'all_pilot_versions_estimated_or_reserved_usd':sum(r['reserved_or_estimated_usd'] for r in ledger),
            'pricing_caveat':'Conservative configured estimates, not gateway charges; verify prices before full collection.',
            'held_out_calls':0,'calibration_calls':0}
    save(directory/'diagnostics.json',result)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
