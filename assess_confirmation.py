"""Freeze requested collection settings only after a complete passing confirmation."""
import hashlib
import json
from pathlib import Path
from collection_client import ROOT, now, save, read_events, digest, final_answer, parse_target, make_trials


def main():
    directory=Path(json.loads((ROOT/'pilot/latest.json').read_text())['directory'])
    manifest=json.loads((directory/'manifest.json').read_text())
    trials=manifest['trials']; ids={t['trial_id'] for t in trials}
    events=read_events(directory/'events.jsonl')
    records=[e['response'] for e in events if e['event']=='response']
    response_ids=[r['trial_id'] for r in records]
    started=[e['trial_id'] for e in events if e['event']=='attempt_started']
    checks={
        'complete_24_unique_trials':len(trials)==len(ids)==24 and len(records)==24 and set(response_ids)==ids and len(set(response_ids))==24,
        'no_unfinished_or_duplicate_attempts':len(started)==24 and set(started)==ids,
        'all_valid_finished_answers':bool(records) and all(r['status']=='ok' and r['finish_reason']=='stop' and r['valid'] and parse_target(final_answer(r['raw_response']))==r['target_id'] for r in records),
        'all_usage_known':bool(records) and all(isinstance(r.get('usage'),dict) and all(type(r['usage'].get(k)) is int and r['usage'][k]>=0 for k in ['prompt_tokens','completion_tokens']) for r in records),
        'current_request_generation_matches':make_trials(manifest['config'])==trials,
        'current_config_matches':json.loads((ROOT/'pilot_config.json').read_text())==manifest['config'],
        'original_protocol_unchanged':hashlib.sha256((ROOT/'protocol_v1.json').read_bytes()).hexdigest()==manifest['protocol_sha256'],
    }
    decision={'checked_at':now(),'frozen':all(checks.values()),'checks':checks,'completed_calls':len(records),'planned_calls':len(trials),'manifest':str(directory/'manifest.json'),'scope':'Collection prompts and requested settings only. Fitted policies are not frozen; calibration and held-out collection remain disabled.','caveat':'Small operational check, not proof of future reliability or payoff improvement. Gateway prices and backend honoring of optional settings are not independently verified.'}
    save(directory/'freeze_decision.json',decision)
    if decision['frozen']:
        snapshot={'decision':decision,'manifest':manifest,'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['collection_client.py','security_game.py','protocol_v1.json','protocol_amendment_2026-10-30_transport.json']}}
        destination=ROOT/'collection_settings_lock.json'
        if destination.exists():
            raise RuntimeError('Existing settings lock preserved; inspect before creating any amendment')
        save(destination,{'snapshot':snapshot,'sha256':digest(snapshot)})
    print(json.dumps(decision,indent=2))

if __name__=='__main__':main()
