"""Resumable held-out collection. Readiness is offline; no interim payoff analysis."""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import json
import os
import calibration_client as cc
from prepare_evaluation import verify_inputs

ROOT=cc.ROOT
OUT=ROOT/'evaluation'

def load_manifest():
    verify_inputs();lock=json.loads((OUT/'policy_lock.json').read_text());s=lock['snapshot']
    if cc.client.digest(s)!=lock['sha256']:raise ValueError('Policy lock changed')
    for file,key in [('policies.json','policies_sha256'),('manifest.json','manifest_sha256'),('policy_checks.json','checks_sha256')]:
        if cc.sha(OUT/file)!=s[key]:raise ValueError('Frozen evaluation file changed: '+file)
    for file,value in s['source_sha256'].items():
        if cc.sha(ROOT/file)!=value:raise ValueError('Frozen policy source changed')
    return json.loads((OUT/'manifest.json').read_text())

class EvaluationBudget(cc.RollingBudget):
    def __init__(self,cap=10):
        super().__init__(cap);self.path=OUT/'budget.json';self.rows=json.loads(self.path.read_text()) if self.path.exists() else []
    def totals(self):
        project,other=cc.RollingBudget(self.cap).totals()
        return project+sum(r['reserved_or_estimated_usd'] for r in self.rows if cc.recent(r,'started_at')),other

def records(manifest):
    es=cc.client.read_events(OUT/'events.jsonl');rs=[e['response'] for e in es if e['event']=='response'];ids=[r['trial_id'] for r in rs];starts=[e['trial_id'] for e in es if e['event']=='attempt_started'];expected={t['trial_id'] for t in manifest['trials']}
    if len(ids)!=len(set(ids)) or len(starts)!=len(set(starts)) or not set(ids)<=set(starts)<=expected:raise ValueError('Duplicate or unknown evaluation records')
    return es,rs

def status(manifest,reason=None):
    es,rs=records(manifest);lookup={t['trial_id']:t for t in manifest['trials']};models={}
    for r in rs:
        model=lookup[r['trial_id']]['model']['id'];v=models.setdefault(model,{'completed':0,'valid':0,'invalid':0});v['completed']+=1;v['valid']+=int(r['valid']);v['invalid']+=int(not r['valid'])
    b=EvaluationBudget();project,other=b.totals();result={'updated_at':cc.client.now(),'planned':1600,'completed':len(rs),'unfinished_attempts':len(cc.client.completed_ids(es))-len(rs),'models':models,'rolling_project_estimated_or_reserved_usd':project,'rolling_other_local_usd':other,'available_before_next_reservation_usd':max(0,10-project-other),'unknown_usage_reservations':sum(not r['usage_known'] for r in b.rows),'stop_reason':reason,'no_interim_payoff_analysis':True}
    cc.client.save(OUT/'collection_status.json',result);return result

def readiness(manifest):
    result=status(manifest,'prepared_not_started' if not (OUT/'events.jsonl').exists() else None)
    calibration=json.loads((ROOT/'calibration/manifest.json').read_text());lookup={t['trial_id']:t for t in calibration['trials']};rs=[e['response'] for e in cc.client.read_events(ROOT/'calibration/events.jsonl') if e['event']=='response'];projection=0.;by_model={}
    for m in manifest['models']:
        selected=[r for r in rs if lookup[r['trial_id']]['model']['id']==m['id']]
        if any(r.get('estimated_cost_usd') is None for r in selected):raise ValueError('Cannot project unknown calibration costs')
        value=sum(r['estimated_cost_usd'] for r in selected)/len(selected)*800;by_model[m['id']]=value;projection+=value
    result.update(projected_full_evaluation_usd=projection,projection_by_model_usd=by_model,projection_note='Planning estimate from calibration mean cost at configured rates; different evaluation policies may change output lengths. Not a billing quote or authorization to overspend.',budget_window='Trailing 24 hours; not a midnight reset.',next_step='Run explicitly when ready; checkpoint at the budget cap and resume without changing settings or trial count.')
    cc.client.save(OUT/'readiness.json',result);return result

def run(manifest,cap):
    h=cc.client.health({'models':manifest['models']});cc.client.save(OUT/'health.json',h)
    if h['status']!='ok':return status(manifest,'health_failure')
    lock=ROOT/'pilot/collection.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    reason='completed'
    try:
        b=EvaluationBudget(cap);es,_=records(manifest);done=cc.client.completed_ids(es);todo=iter(t for t in manifest['trials'] if t['trial_id'] not in done);t=next(todo,None);pending={};halt=False
        with ThreadPoolExecutor(max_workers=4) as pool:
            while t is not None or pending:
                while not halt and t is not None and len(pending)<4:
                    try:i=b.reserve(t)
                    except cc.client.BudgetStop:
                        if not pending:halt=True;reason='budget_stop'
                        break
                    cc.client.append(OUT/'events.jsonl',{'event':'attempt_started','trial_id':t['trial_id'],'time':cc.client.now()})
                    pending[pool.submit(cc.client.call,t,manifest['timeout_seconds'])]=(t,i);t=next(todo,None)
                if not pending:break
                finished,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in finished:
                    trial,i=pending.pop(future);r=future.result();r['estimated_cost_usd']=b.settle(i,r,trial['model']);cc.client.append(OUT/'events.jsonl',{'event':'response','trial_id':trial['trial_id'],'response':r});s=status(manifest)
                    if s['completed']%20==0 or not r['valid']:print(json.dumps(s),flush=True)
                    if not (r['status']=='ok' or r['finish_reason']=='length'):halt=True;reason='transport_stop'
                if halt and not pending:break
    finally:lock.unlink(missing_ok=True)
    return status(manifest,reason)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['prepare','run'],default='prepare');p.add_argument('--allowance',type=float,default=10);a=p.parse_args();m=load_manifest();print(json.dumps(run(m,a.allowance) if a.mode=='run' else readiness(m),indent=2))

if __name__=='__main__':main()
