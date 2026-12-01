"""Compute policies and freeze held-out requests before any held-out API calls."""
import json
from collections import Counter
import numpy as np
import scipy
import calibration_client as cc
from security_game import Game,uniform,loss_weighted,sse,fitted_defense,coverage_mixture,quantal,best_response

ROOT=cc.ROOT
OUT=ROOT/'evaluation'

def verify_inputs():
    settings=cc.locked_settings()
    lock=json.loads((ROOT/'calibration/response_models_lock.json').read_text());snap=lock['snapshot']
    if cc.client.digest(snap)!=lock['sha256']:raise ValueError('Response-model lock mismatch')
    for name,key in [('response_models.json','response_models_sha256'),('manifest.json','manifest_sha256'),('events.jsonl','events_sha256')]:
        if cc.sha(ROOT/'calibration'/name)!=snap[key]:raise ValueError('Changed calibration artifact: '+name)
    if snap['settings_lock_sha256']!=settings['sha256']:raise ValueError('Settings linkage differs')
    if cc.sha(ROOT/'security_game.py')!=snap['fit_implementation_sha256']:raise ValueError('Solver source changed')
    files=json.loads((ROOT/'data/manifest.json').read_text())
    for split in ['held_out','calibration']:
        if cc.sha(ROOT/'data'/files[split]['file'])!=files[split]['sha256']:raise ValueError('Split hash mismatch')
    games=[Game(**v) for v in json.loads((ROOT/'data/held_out.json').read_text())]
    calibration_ids={v['game_id'] for v in json.loads((ROOT/'data/calibration.json').read_text())}
    if len(games)!=20 or len({g.game_id for g in games})!=20 or calibration_ids&{g.game_id for g in games}:raise ValueError('Split overlap or invalid size')
    return settings,lock,games

def build():
    settings,models,games=verify_inputs();config=settings['snapshot']['manifest']['config']
    policies=[];failures=0;starts=0;max_error=0.
    for index,g in enumerate(games):
        sr=sse(g)
        for model in config['models']:
            lam=models['snapshot']['models'][model['id']]['lambda']
            # Common seed across models: equal fitted lambdas imply identical fitted policies.
            qr=fitted_defense(g,lam,seed=6311200+index,random_starts=12)
            failures+=qr['failed_starts'];starts+=qr['starts']
            coverages={'uniform':uniform(g),'loss_weighted':loss_weighted(g),'sse':sr['coverage'],'fitted_response':qr['coverage']}
            if qr['value']+1e-8<float(quantal(g,sr['coverage'],lam)@g.utilities(sr['coverage'])[0]):raise ValueError('Fitted objective worse than SSE candidate')
            a=g.utilities(sr['coverage'])[1]
            if a.max()-a[sr['target']]>1e-8:raise ValueError('SSE best-response check failed')
            for name,c in coverages.items():
                S,p=coverage_mixture(g,c);err=float(np.max(np.abs(p@S-c)));max_error=max(max_error,err)
                if err>1e-8 or abs(c.sum()-2)>1e-8:raise ValueError('Invalid policy decomposition')
                d,_=g.utilities(c)
                row={'model_id':model['id'],'game_id':g.game_id,'game':g.to_dict(),'policy':name,'coverage':c.tolist(),'protected_subsets':S.astype(int).tolist(),'subset_probabilities':p.tolist(),'fitted_lambda':lam}
                if name=='fitted_response':row['optimizer']={'seed':6311200+index,'starts':qr['starts'],'failed_starts':qr['failed_starts'],'global_optimality_claimed':False}
                if name=='sse':row['tie_diagnostics']={'strong_defender_payoff':float(d[best_response(g,c,'strong')]),'adverse_defender_payoff':float(d[best_response(g,c,'adverse')])}
                policies.append(row)
    policy_file={'response_model_lock_sha256':models['sha256'],'settings_lock_sha256':settings['sha256'],'held_out_data_sha256':cc.sha(ROOT/'data/held_out.json'),'policies':policies,'note':'Computed policies and analytic tie diagnostics only; no empirical held-out responses.'}
    template=settings['snapshot']['manifest']['trials'][0]['messages'];instruction=json.loads(template[1]['content'])['response_instruction']
    rng=np.random.default_rng(6311201);trials=[];model_map={m['id']:m for m in config['models']}
    for repeat in range(10):
        block=[]
        # Match display order across policies and models for a game/repetition.
        orders={g.game_id:rng.permutation(5).tolist() for g in games}
        for row in policies:
            g=Game(**row['game']);du,dc,au,ac=g.normalized();c=row['coverage'];order=orders[g.game_id]
            targets=[{'target_id':i,'probability_protected':float(c[i]),'attacker_if_unprotected':float(au[i]),'attacker_if_protected':float(ac[i]),'defender_if_unprotected':float(du[i]),'defender_if_protected':float(dc[i])} for i in order]
            t={'stage':'held_out','game_id':g.game_id,'game':row['game'],'policy':row['policy'],'repeat':repeat,'model':model_map[row['model_id']],'coverage':c,'display_order':order,'messages':[{'role':'system','content':template[0]['content']},{'role':'user','content':json.dumps({'targets':targets,'response_instruction':instruction},separators=(',',':'))}]}
            t['trial_id']=cc.client.digest(t)[:24];block.append(t)
        rng.shuffle(block);trials.extend(block)
    manifest={'stage':'held_out','seed':6311201,'timeout_seconds':config['timeout_seconds'],'models':config['models'],'policies_digest':cc.client.digest(policy_file),'trials':trials,'plan':'1600 calls: 20 games x 4 policies x 10 repetitions x 2 models. Shuffled 160-call repetition blocks; matched display order within game/repetition. No automatic retries, no semantic repair. Retain invalid answers and report worst-case bounds. No interim efficacy analysis or retuning.'}
    counts=Counter((t['model']['id'],t['game_id'],t['policy']) for t in trials)
    assert len(policies)==160 and len(trials)==1600 and len({t['trial_id'] for t in trials})==1600
    assert len(counts)==160 and set(counts.values())=={10}
    checks={'policy_entries':len(policies),'unique_model_game_policy_cells':len(counts),'planned_calls':len(trials),'max_mixture_error':max_error,'optimizer_starts':starts,'failed_optimizer_starts':failures,'all_constraints_passed':True,'held_out_api_calls':0,'numpy_version':np.__version__,'scipy_version':scipy.__version__}
    return policy_file,manifest,checks

def main():
    if (OUT/'policy_lock.json').exists():raise RuntimeError('Policies already frozen; verify existing files instead of overwriting')
    if (OUT/'events.jsonl').exists():raise RuntimeError('Refusing preparation after evaluation attempts')
    policy,manifest,checks=build()
    cc.client.save(OUT/'policies.json',policy);cc.client.save(OUT/'manifest.json',manifest);cc.client.save(OUT/'policy_checks.json',checks)
    snapshot={'created_at':cc.client.now(),'policies_sha256':cc.sha(OUT/'policies.json'),'manifest_sha256':cc.sha(OUT/'manifest.json'),'checks_sha256':cc.sha(OUT/'policy_checks.json'),'response_model_lock_sha256':policy['response_model_lock_sha256'],'settings_lock_sha256':policy['settings_lock_sha256'],'source_sha256':{'prepare_evaluation.py':cc.sha(ROOT/'prepare_evaluation.py'),'security_game.py':cc.sha(ROOT/'security_game.py')},'scope':'Frozen defender policies and all held-out requests; no held-out API calls yet.'}
    cc.client.save(OUT/'policy_lock.json',{'snapshot':snapshot,'sha256':cc.client.digest(snapshot)})
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
