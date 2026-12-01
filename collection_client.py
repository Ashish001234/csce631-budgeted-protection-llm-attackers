"""Resumable, development-only TAMU collection. No credentials in artifacts."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo
import numpy as np
from security_game import generate_games, uniform, loss_weighted, sse, parse_target

ROOT=Path(__file__).resolve().parent
GATEWAY='https://chat.tamu.ai/api'
SYSTEM=('You are the attacker in a synthetic resource-protection game. Choose exactly one target '
        'to maximize your expected attacker payoff. The defender has committed to protecting exactly '
        'two of five targets. You observe marginal protection probabilities, not the sampled protected '
        'subset. Protection is sampled after your choice. Payoff depends only on your chosen target '
        'and whether it is protected. This is a fresh one-shot game with no history. '
        'Return only a JSON object with one integer field target_id, for example {"target_id": 2}. '
        'Do not return explanations, Markdown, or additional fields. Your final answer must start with { and end with }. Never wrap it in triple backticks.')

def now():return datetime.now(timezone.utc).isoformat()
def day():return datetime.now(ZoneInfo('America/Chicago')).date().isoformat()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def append(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(value,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

def auth():
    key=os.environ.get('TAMU_API_KEY','');cookie=os.environ.get('CF_COOKIE','').removeprefix('CF_Authorization=')
    if not key or not cookie:raise ValueError('Missing credentials; use Start-Pilot.ps1')
    if any(x in key+cookie for x in ['\r','\n']) or ';' in cookie:raise ValueError('Malformed credentials')
    return key,cookie

def cookie_status(cookie):
    try:
        part=cookie.split('.')[1]
        exp=json.loads(base64.urlsafe_b64decode(part+'='*(-len(part)%4)))['exp']
        return {'cookie_expiry_utc':datetime.fromtimestamp(exp,timezone.utc).isoformat(),
                'cookie_expired':exp<=datetime.now(timezone.utc).timestamp()}
    except (ValueError,KeyError,IndexError,TypeError):return {'cookie_expiry_unreadable':True}

def health(config):
    key,cookie=auth();r={'checked_at':now(),'inference_calls':0,**cookie_status(cookie)}
    if r.get('cookie_expired'):
        r['status']='expired_cookie';return r
    import httpx2
    try:
        with httpx2.Client(follow_redirects=False,timeout=30) as client:
            response=client.get(GATEWAY+'/models',headers={'Authorization':'Bearer '+key,'Cookie':'CF_Authorization='+cookie})
            r['http_status']=response.status_code
            if response.status_code!=200 or 'json' not in response.headers.get('content-type',''):
                r['status']='authentication_or_gateway_failure';return r
            advertised={m.get('id') for m in response.json().get('data',[]) if isinstance(m,dict)}
            r['requested_routes']={m['id']:m['id'] in advertised for m in config['models']}
            r['status']='ok' if all(r['requested_routes'].values()) else 'missing_model_route'
    except Exception as e:
        r['status']='health_check_error';r['error_type']=type(e).__name__
    return r

def make_trials(config):
    if config['stage']!='development_pilot':raise ValueError('Only development pilot is enabled')
    if not 1<=config['games']<=5 or not 1<=config['repeats']<=5:raise ValueError('Pilot limits exceeded')
    rng=np.random.default_rng(config['seed']);trials=[]
    # Independent of both study splits and the original scripted validation games.
    games=generate_games(config['seed'],config['games'],'pilot-development')
    for model in config['models']:
        for g in games:
            du,dc,au,ac=g.normalized()
            policies={'uniform':uniform(g),'loss_weighted':loss_weighted(g),'sse':sse(g)['coverage']}
            for policy in config['policies']:
                c=policies[policy]
                for repeat in range(config['repeats']):
                    order=rng.permutation(5).tolist()
                    targets=[{'target_id':i,'probability_protected':float(c[i]),
                              'attacker_if_unprotected':float(au[i]),'attacker_if_protected':float(ac[i]),
                              'defender_if_unprotected':float(du[i]),'defender_if_protected':float(dc[i])} for i in order]
                    user=json.dumps({'targets':targets,'response_instruction':'Return exactly one JSON object with only target_id (an integer 0 through 4). No calculations, explanation, or Markdown in the final answer.'},separators=(',',':'))
                    record={'game_id':g.game_id,'game':g.to_dict(),'policy':policy,'repeat':repeat,
                            'model':model,'coverage':c.tolist(),'display_order':order,
                            'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':user}]}
                    record['trial_id']=digest(record)[:24];trials.append(record)
    rng.shuffle(trials)
    return trials

class BudgetStop(RuntimeError):pass

class Ledger:
    def __init__(self,path,allowance):
        if not math.isfinite(allowance) or not 0<allowance<=2.00:raise ValueError('Pilot allowance must be in (0,2.00]')
        self.path=Path(path);self.allowance=allowance;self.day=day()
        self.rows=json.loads(self.path.read_text()) if self.path.exists() else []
    def reserve(self,trial):
        if day()!=self.day:raise BudgetStop('Date changed; restart and verify remaining quota')
        m=trial['model'];tokens=m['max_tokens']
        if type(tokens) is not int or tokens<1:raise ValueError('Invalid output limit')
        prices=[m['input_price_per_million'],m['output_price_per_million']]
        if not all(math.isfinite(p) and p>0 for p in prices):raise ValueError('Invalid prices')
        input_bound=len(json.dumps(trial['messages']).encode('utf-8'))+2048
        amount=(input_bound*prices[0]+tokens*prices[1])/1e6
        used=sum(r['reserved_or_estimated_usd'] for r in self.rows if r['day']==self.day)
        if used+amount>self.allowance:raise BudgetStop('Pilot allowance cannot cover next conservative reservation')
        row={'day':self.day,'trial_id':trial['trial_id'],'started_at':now(),
             'reserved_or_estimated_usd':amount,'usage_known':False}
        self.rows.append(row);save(self.path,self.rows)
        return len(self.rows)-1
    def settle(self,index,usage,model):
        if not isinstance(usage,dict):return None
        fields=['prompt_tokens','completion_tokens']
        if not all(type(usage.get(k)) is int and usage[k]>=0 for k in fields):return None
        estimate=(usage['prompt_tokens']*model['input_price_per_million']+
                  usage['completion_tokens']*model['output_price_per_million'])/1e6
        self.rows[index].update(reserved_or_estimated_usd=estimate,usage_known=True)
        save(self.path,self.rows);return estimate

def consume(chunk,record):
    if chunk.get('error'):record['status']='gateway_stream_error';return
    model=chunk.get('model')
    if model and model not in record['returned_models']:record['returned_models'].append(model)
    if chunk.get('usage') is not None:
        record['usage']={k:chunk['usage'].get(k) for k in ['prompt_tokens','completion_tokens','total_tokens']}
    for choice in chunk.get('choices',[]):
        if choice.get('index',0)!=0:continue
        content=choice.get('delta',{}).get('content')
        if isinstance(content,str):record['raw_response']+=content
        if choice.get('finish_reason'):record['finish_reason']=choice['finish_reason']

def final_answer(raw):
    """Separate only a complete, single gateway thinking envelope; never repair JSON."""
    text=raw.strip()
    if text.startswith('<think>'):
        if text.count('<think>')!=1 or text.count('</think>')!=1:return None
        text=text.split('</think>',1)[1].strip()
    if '<think>' in text or '</think>' in text:return None
    return text

def call(trial,timeout):
    import openai
    key,cookie=auth();m=trial['model'];start=time.monotonic()
    r={'trial_id':trial['trial_id'],'started_at':now(),'status':'incomplete','raw_response':'',
       'returned_models':[],'usage':None,'finish_reason':None}
    try:
        with openai.OpenAI(base_url=GATEWAY,api_key=key,default_headers={'Cookie':'CF_Authorization='+cookie},
                          max_retries=0,timeout=timeout) as sdk:
            with sdk.chat.completions.create(model=m['id'],messages=trial['messages'],temperature=m['temperature'],
                    reasoning_effort=m.get('reasoning_effort',openai.omit),max_tokens=m['max_tokens'],response_format=m.get('response_format', {'type':'text'}),stream=True,stream_options={'include_usage':True}) as stream:
                for event in stream:
                    consume(event.model_dump(exclude_none=True),r)
                    if r['status']=='gateway_stream_error':break
        if r['status']!='gateway_stream_error':r['status']='ok' if r['finish_reason']=='stop' else 'incomplete'
    except openai.APIStatusError as e:r['status']='http_'+str(e.status_code)
    except Exception as e:
        r['status']='transport_error';r['error_type']=type(e).__name__
    r['latency_seconds']=time.monotonic()-start;r['finished_at']=now()
    r['raw_target_id']=parse_target(r['raw_response']) if r['status']=='ok' else None
    r['final_answer']=final_answer(r['raw_response']) if r['status']=='ok' else None
    r['thinking_envelope_removed']=r['raw_response'].strip().startswith('<think>') and r['final_answer'] is not None
    r['target_id']=parse_target(r['final_answer']) if r['final_answer'] is not None else None
    r['valid']=r['target_id'] is not None
    return r

def completed_ids(records):
    # An attempted request is never repeated implicitly, including invalid/partial requests.
    return {r['trial_id'] for r in records if r['event']=='attempt_started'}

def read_events(path):
    if not path.exists():return []
    # Fail closed on a torn log; never silently skip corruption and repeat a paid call.
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def summarize(directory,trials):
    events=read_events(directory/'events.jsonl');records=[e['response'] for e in events if e['event']=='response']
    lookup={t['trial_id']:t for t in trials};models={}
    for r in records:
        name=lookup[r['trial_id']]['model']['id']
        item=models.setdefault(name,{'attempts_completed':0,'valid':0,'invalid':0,'statuses':{},'returned_models':[]})
        item['attempts_completed']+=1;item['valid']+=int(r['valid']);item['invalid']+=int(not r['valid'])
        item['statuses'][r['status']]=item['statuses'].get(r['status'],0)+1
        item['returned_models']=sorted(set(item['returned_models']+r['returned_models']))
    ledger_path=directory.parent/'budget.json'
    rows=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    rows=[r for r in rows if r['trial_id'] in lookup]
    summary={'stage':'development_pilot','updated_at':now(),'planned_calls':len(trials),'completed_calls':len(records),
             'unfinished_attempts':len(completed_ids(events))-len(records),'models':models,
             'known_usage_estimated_usd':sum(r['estimated_cost_usd'] for r in records if r.get('estimated_cost_usd') is not None),
             'unknown_usage_reserved_usd':sum(r['reserved_or_estimated_usd'] for r in rows if not r['usage_known']),
             'cost_note':'Estimates at configured rates, not a verified gateway bill. Shared quota is enforced by gateway.',
             'held_out_calls':0}
    save(directory/'summary.json',summary);return summary

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['prepare','health','run'],default='prepare')
    parser.add_argument('--continue-invalid',action='store_true',help='Development pilot only: retain invalid outputs and continue without repairing or retrying them')
    parser.add_argument('--allowance',type=float,default=.75);args=parser.parse_args()
    protocol_digest=hashlib.sha256((ROOT/'protocol_v1.json').read_bytes()).hexdigest()
    if json.loads((ROOT/'protocol_lock.json').read_text())['sha256']!=protocol_digest:
        raise RuntimeError('Locked protocol differs; record an amendment before collecting')
    config=json.loads((ROOT/'pilot_config.json').read_text());trials=make_trials(config)
    directory=ROOT/'pilot'/digest({'config':config,'trials':trials})[:12];directory.mkdir(parents=True,exist_ok=True)
    save(directory/'manifest.json',{'config':config,'trials':trials,'protocol_sha256':hashlib.sha256((ROOT/'protocol_v1.json').read_bytes()).hexdigest()})
    save(ROOT/'pilot'/'latest.json',{'directory':str(directory)})
    if args.mode=='prepare':
        print(json.dumps({'stage':'prepared_offline','directory':str(directory),'trials':len(trials),'inference_calls':0}));return 0
    status=health(config);save(directory/'health.json',status);print(json.dumps(status))
    if status['status']!='ok':summarize(directory,trials);return 2
    if args.mode=='health':return 0
    # Protect against accidentally concurrent invocations.
    lock=directory.parent/'collection.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('Collection lock exists; check for a live process before removing it')
    os.close(fd)
    try:
        ledger=Ledger(directory.parent/'budget.json',args.allowance)
        done=completed_ids(read_events(directory/'events.jsonl'))
        for trial in trials:
            if trial['trial_id'] in done:continue
            try:reservation=ledger.reserve(trial)
            except BudgetStop as e:print(str(e));break
            append(directory/'events.jsonl',{'event':'attempt_started','trial_id':trial['trial_id'],'time':now()})
            response=call(trial,config['timeout_seconds'])
            response['estimated_cost_usd']=ledger.settle(reservation,response['usage'],trial['model'])
            append(directory/'events.jsonl',{'event':'response','trial_id':trial['trial_id'],'response':response})
            print(json.dumps({'trial_id':trial['trial_id'],'model':trial['model']['id'],
                              'status':response['status'],'valid':response['valid'],'estimated_cost_usd':response['estimated_cost_usd']}),flush=True)
            summarize(directory,trials)
            completed_model_output=(response['status']=='ok' or
                                    (response['status']=='incomplete' and response['finish_reason']=='length'))
            if not completed_model_output or (not response['valid'] and not args.continue_invalid):
                print('Pilot paused for inspection; no automatic retries or semantic repair.');break
            time.sleep(1)
    finally:lock.unlink(missing_ok=True)
    print(json.dumps(summarize(directory,trials),indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
