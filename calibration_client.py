"""Calibration-only collection and fitting using locked request settings."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
import collection_client as client
from security_game import Game, uniform, loss_weighted, random_coverage, fit_lambda

ROOT=client.ROOT
DIRECTORY=ROOT/'calibration'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def locked_settings():
    lock=json.loads((ROOT/'collection_settings_lock.json').read_text())
    if client.digest(lock['snapshot'])!=lock['sha256']:raise ValueError('Settings lock hash mismatch')
    for name,value in lock['snapshot']['source_sha256'].items():
        if sha(ROOT/name)!=value:raise ValueError('Frozen source changed: '+name)
    return lock

def make_manifest():
    lock=locked_settings();snapshot=lock['snapshot'];config=snapshot['manifest']['config']
    data=ROOT/'data/calibration.json'
    expected=json.loads((ROOT/'data/manifest.json').read_text())['calibration']['sha256']
    if sha(data)!=expected:raise ValueError('Calibration data hash mismatch')
    games=[Game(**v) for v in json.loads(data.read_text())]
    if len(games)!=20:raise ValueError('Expected 20 calibration games')
    rng=np.random.default_rng(6311101)
    coverages={g.game_id:{'uniform':uniform(g),'loss_weighted':loss_weighted(g),'random':random_coverage(g,rng)} for g in games}
    # Reuse the exact frozen instruction fields; only game values and ordering vary.
    template=snapshot['manifest']['trials'][0]['messages']
    system=template[0]['content'];instruction=json.loads(template[1]['content'])['response_instruction']
    trials=[]
    for repeat in range(5):
        block=[]
        for model in config['models']:
            for g in games:
                du,dc,au,ac=g.normalized()
                for policy,c in coverages[g.game_id].items():
                    order=rng.permutation(5).tolist()
                    targets=[{'target_id':i,'probability_protected':float(c[i]),'attacker_if_unprotected':float(au[i]),'attacker_if_protected':float(ac[i]),'defender_if_unprotected':float(du[i]),'defender_if_protected':float(dc[i])} for i in order]
                    t={'stage':'calibration','game_id':g.game_id,'game':g.to_dict(),'policy':policy,'repeat':repeat,'model':model,'coverage':c.tolist(),'display_order':order,'messages':[{'role':'system','content':system},{'role':'user','content':json.dumps({'targets':targets,'response_instruction':instruction},separators=(',',':'))}]}
                    t['trial_id']=client.digest(t)[:24];block.append(t)
        rng.shuffle(block);trials.extend(block)
    return {'stage':'calibration','seed':6311101,'settings_lock_sha256':lock['sha256'],'calibration_data_sha256':expected,'config':config,'trials':trials,'plan':'20 games x 3 coverages x 5 repeats x 2 models. Shuffled 120-call repetition blocks. Four independent requests maximum in flight. No automatic retries. Invalid responses retained. No held-out reads or calls.'}

def prepare():
    manifest=make_manifest();path=DIRECTORY/'manifest.json'
    if path.exists():
        if json.loads(path.read_text())!=manifest:raise ValueError('Existing calibration manifest differs')
    else:client.save(path,manifest)
    return manifest

def recent(row,key):
    stamp=row.get(key)
    return stamp is None or datetime.fromisoformat(stamp)>datetime.now(timezone.utc)-timedelta(hours=24)

class RollingBudget:
    def __init__(self,cap=5):
        if not math.isfinite(cap) or not 0<cap<=10:raise ValueError('Project cap must be <=10')
        self.cap=cap;self.path=DIRECTORY/'budget.json'
        self.rows=json.loads(self.path.read_text()) if self.path.exists() else []
    def totals(self):
        pilot=json.loads((ROOT/'pilot/budget.json').read_text())
        project=sum(r['reserved_or_estimated_usd'] for r in pilot+self.rows if recent(r,'started_at'))
        pa2=ROOT.parent/'pa2/.local/budget.json'
        other=0
        if pa2.exists():
            buckets=json.loads(pa2.read_text())
            other=sum(r['charged_or_reserved_usd'] for rows in buckets.values() for r in rows if recent(r,'time'))
        return project,other
    def reserve(self,t):
        m=t['model'];input_bound=len(json.dumps(t['messages']).encode())+2048
        amount=(input_bound*m['input_price_per_million']+m['max_tokens']*m['output_price_per_million'])/1e6
        project,other=self.totals()
        if project+amount>self.cap or project+other+amount>10:raise client.BudgetStop('Rolling project/shared allowance cannot cover next reservation')
        self.rows.append({'trial_id':t['trial_id'],'started_at':client.now(),'reserved_or_estimated_usd':amount,'usage_known':False})
        client.save(self.path,self.rows);return len(self.rows)-1
    def settle(self,index,r,model):
        usage=r.get('usage')
        if not isinstance(usage,dict) or not all(type(usage.get(k)) is int and usage[k]>=0 for k in ['prompt_tokens','completion_tokens','total_tokens']):return None
        if usage['total_tokens']!=usage['prompt_tokens']+usage['completion_tokens']:return None
        value=(usage['prompt_tokens']*model['input_price_per_million']+usage['completion_tokens']*model['output_price_per_million'])/1e6
        self.rows[index].update(usage_known=True,reserved_or_estimated_usd=value)
        client.save(self.path,self.rows);return value

def records(manifest):
    events=client.read_events(DIRECTORY/'events.jsonl')
    lookup={t['trial_id']:t for t in manifest['trials']}
    responses=[e['response'] for e in events if e['event']=='response']
    ids=[r['trial_id'] for r in responses]
    starts=[e['trial_id'] for e in events if e['event']=='attempt_started']
    if len(ids)!=len(set(ids)) or len(starts)!=len(set(starts)) or not set(ids)<=set(starts)<=set(lookup):raise ValueError('Duplicate or unrecognized calibration records')
    return events,responses,lookup

def summarize(manifest,reason=None):
    events,rs,lookup=records(manifest);models={}
    for t in manifest['trials']:models.setdefault(t['model']['id'],{'planned':300,'completed':0,'valid':0,'invalid':0,'transport_failures':0})
    for r in rs:
        m=models[lookup[r['trial_id']]['model']['id']];m['completed']+=1;m['valid']+=int(r['valid']);m['invalid']+=int(not r['valid'])
        m['transport_failures']+=int(not (r['status']=='ok' or r['finish_reason']=='length'))
    b=RollingBudget();project,other=b.totals()
    value={'updated_at':client.now(),'planned':600,'completed':len(rs),'unfinished_attempts':len(client.completed_ids(events))-len(rs),'models':models,'calibration_estimated_or_reserved_usd':sum(r['reserved_or_estimated_usd'] for r in b.rows),'rolling_project_estimated_or_reserved_usd':project,'rolling_other_local_usd':other,'unknown_usage_reservations':sum(not r['usage_known'] for r in b.rows),'stop_reason':reason,'held_out_calls':0,'cost_caveat':'Configured estimates, not account invoice; other account activity not represented in local ledgers is unknown.'}
    client.save(DIRECTORY/'summary.json',value);return value

def fit(manifest):
    _,rs,lookup=records(manifest);complete=len(rs)==600;models={}
    for model in manifest['config']['models']:
        chosen=[r for r in rs if lookup[r['trial_id']]['model']['id']==model['id']]
        groups={}
        for r in chosen:
            t=lookup[r['trial_id']];key=(t['game_id'],t['policy'])
            if key not in groups:groups[key]=[Game(**t['game']),t['coverage'],np.zeros(5)]
            if r['valid']:groups[key][2][r['target_id']]+=1
        valid=sum(r['valid'] for r in chosen)
        if not valid:models[model['id']]={'status':'no_valid_observations'};continue
        result=fit_lambda(list(groups.values()),upper=50)
        result.update(completed=len(chosen),invalid=len(chosen)-valid,observed_cells=len(groups),planned_cells=60,status='complete_calibration_fit' if complete else 'provisional_partial_calibration_fit',uniform_negative_log_likelihood=float(valid*np.log(5)),interpretation='Upper-bound fit is censored at 50; do not extend bound using held-out results.' if result['upper_boundary'] else 'Calibration-only maximum likelihood; not held-out evidence of defense improvement.')
        models[model['id']]=result
    result={'created_at':client.now(),'complete':complete,'models':models,'manifest_sha256':sha(DIRECTORY/'manifest.json'),'events_sha256':sha(DIRECTORY/'events.jsonl'),'settings_lock_sha256':manifest['settings_lock_sha256'],'held_out_calls':0,'fit_scope':'Valid calibration choices only; invalids retained in logs. In-sample likelihood is descriptive, not predictive validation. Partial fits must not be treated as final.'}
    client.save(DIRECTORY/('response_models.json' if complete else 'response_models_provisional.json'),result)
    return result

def run(manifest,cap):
    h=client.health(manifest['config']);client.save(DIRECTORY/'health.json',h);print(json.dumps(h),flush=True)
    if h['status']!='ok':return summarize(manifest,'health_failure')
    # Same lock as pilot prevents simultaneous pilot/calibration spending.
    lock=ROOT/'pilot/collection.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    reason='completed'
    try:
        b=RollingBudget(cap);events,_,_=records(manifest);done=client.completed_ids(events)
        remaining=iter([t for t in manifest['trials'] if t['trial_id'] not in done]);pending={};next_trial=next(remaining,None);halt=False
        with ThreadPoolExecutor(max_workers=4) as pool:
            while next_trial is not None or pending:
                while not halt and next_trial is not None and len(pending)<4:
                    try:i=b.reserve(next_trial)
                    except client.BudgetStop:
                        if not pending:reason='budget_stop';halt=True
                        break
                    t=next_trial;client.append(DIRECTORY/'events.jsonl',{'event':'attempt_started','trial_id':t['trial_id'],'time':client.now()})
                    pending[pool.submit(client.call,t,manifest['config']['timeout_seconds'])]=(t,i)
                    next_trial=next(remaining,None)
                if not pending:break
                finished,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in finished:
                    t,i=pending.pop(future);r=future.result();r['estimated_cost_usd']=b.settle(i,r,t['model'])
                    client.append(DIRECTORY/'events.jsonl',{'event':'response','trial_id':t['trial_id'],'response':r})
                    status=summarize(manifest)
                    if status['completed']%10==0 or not r['valid']:print(json.dumps({'completed':status['completed'],'models':status['models'],'rolling_project_usd':status['rolling_project_estimated_or_reserved_usd']}),flush=True)
                    if not (r['status']=='ok' or r['finish_reason']=='length'):halt=True;reason='transport_stop'
                if halt and not pending:break
    finally:lock.unlink(missing_ok=True)
    return summarize(manifest,reason)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['prepare','run','fit'],default='prepare');p.add_argument('--allowance',type=float,default=5);a=p.parse_args();manifest=prepare()
    if a.mode=='prepare':print(json.dumps({'planned':len(manifest['trials']),'manifest':str(DIRECTORY/'manifest.json')}));return
    if a.mode=='run':print(json.dumps(run(manifest,a.allowance),indent=2))
    if (DIRECTORY/'events.jsonl').exists():print(json.dumps(fit(manifest),indent=2))

if __name__=='__main__':main()
