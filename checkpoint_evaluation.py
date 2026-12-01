"""Save a post-run resume checkpoint without inspecting payoff results."""
import json
from datetime import datetime,timezone,timedelta
from zoneinfo import ZoneInfo
import evaluation_client as ev

m=ev.load_manifest();events,rs=ev.records(m);done=ev.cc.client.completed_ids(events)
assert len(rs)==len(done) and not (ev.ROOT/'pilot/collection.lock').exists(), 'Collection still active or has unresolved attempts'
ledger=json.loads((ev.OUT/'budget.json').read_text())
assert len(ledger)==len(done) and {r['trial_id'] for r in ledger}==done
for name,value in json.loads((ev.OUT/'runtime.json').read_text())['source_sha256'].items():assert ev.cc.sha(ev.ROOT/name)==value
budget=ev.EvaluationBudget();project,other=budget.totals();assert project+other<=10
next_trial=next((t for t in m['trials'] if t['trial_id'] not in done),None)
reserve=None;when=None
if next_trial:
    model=next_trial['model'];reserve=((len(json.dumps(next_trial['messages']).encode())+2048)*model['input_price_per_million']+model['max_tokens']*model['output_price_per_million'])/1e6
    if project+other+reserve<=10:when=datetime.now(timezone.utc).astimezone(ZoneInfo('America/Chicago')).isoformat()
    elif other==0:
        rows=[]
        for folder in ['pilot','calibration','evaluation']:rows+=json.loads((ev.ROOT/folder/'budget.json').read_text())
        expiry=sorted((datetime.fromisoformat(r['started_at'])+timedelta(hours=24),r['reserved_or_estimated_usd']) for r in rows if ev.cc.recent(r,'started_at'))
        remaining=project
        for stamp,amount in expiry:
            remaining-=amount
            if remaining+reserve<=10:when=stamp.astimezone(ZoneInfo('America/Chicago')).isoformat();break
checkpoint={'saved_at':ev.cc.client.now(),'completed':len(rs),'remaining':len(m['trials'])-len(rs),'valid':sum(r['valid'] for r in rs),'invalid':sum(not r['valid'] for r in rs),'evaluation_lifetime_estimated_or_reserved_usd':sum(r['reserved_or_estimated_usd'] for r in ledger),'rolling_total_estimated_or_reserved_usd':project+other,'next_request_max_reservation_usd':reserve,'earliest_local_ledger_time_for_next_request':when,'time_caveat':'Assumes no additional shared account spending; time is for the next request only. Trailing 24 hours, not a midnight reset. Credentials must still be valid.','events_sha256':ev.cc.sha(ev.OUT/'events.jsonl'),'manifest_sha256':ev.cc.sha(ev.OUT/'manifest.json'),'policy_lock_sha256':ev.cc.sha(ev.OUT/'policy_lock.json'),'unresolved_attempts':0,'unknown_usage_reservations':sum(not r['usage_known'] for r in ledger),'no_interim_payoff_analysis':True,'resume_command':"& './project/Start-Evaluation.ps1' -Mode Run -RemainingBudget 10"}
ev.cc.client.save(ev.OUT/'resume_checkpoint.json',checkpoint)
print(json.dumps(checkpoint,indent=2))
