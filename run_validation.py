"""Offline development validation and frozen split creation. No held-out policy evaluation."""
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import unittest
import numpy as np
import scipy
from security_game import *

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)

def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    protocol=json.loads((ROOT/'protocol_v1.json').read_text())
    # Immutable local snapshot. Fail rather than silently rewrite a locked plan.
    lock=ROOT/'protocol_lock.json'
    digest=sha(ROOT/'protocol_v1.json')
    if lock.exists() and json.loads(lock.read_text())['sha256']!=digest:
        raise RuntimeError('Protocol changed after lock. Create a versioned amendment.')
    if not lock.exists():save_json(lock,{'file':'protocol_v1.json','sha256':digest,
                                        'stage':'Before any project LLM collection','date':'2026-10-30'})
    data=ROOT/'data';data.mkdir(exist_ok=True)
    all_games=generate_games(protocol['splits']['seed'],40,'study')
    indices=np.random.default_rng(63104).permutation(40)
    manifest={}
    for split,ids in [('calibration',indices[:20]),('held_out',indices[20:])]:
        path=data/(split+'.json')
        content=[all_games[i].to_dict() for i in ids]
        if path.exists():
            if json.loads(path.read_text())!=content:raise RuntimeError('Frozen game set differs')
        else:save_json(path,content)
        manifest[split]={'file':path.name,'sha256':sha(path),'games':len(ids)}
    save_json(data/'manifest.json',manifest)
    suite=unittest.defaultTestLoader.discover(str(ROOT),pattern='test_security_game.py')
    with (OUT/'tests.txt').open('w',encoding='utf-8') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    if not result.wasSuccessful():raise RuntimeError('Validation tests failed; see results/tests.txt')
    games=generate_games(9031,30,'development')
    rows=[];failed=0;max_feas=0.;max_mixture=0.;max_br=0.
    # Deliberately known scripted lambda; these are unit/development findings, not LLM findings.
    for index,g in enumerate(games):
        sr=sse(g);qr=fitted_defense(g,4,seed=index)
        failed+=qr['failed_starts']
        coverages={'uniform':uniform(g),'loss_weighted':loss_weighted(g),
                   'sse':sr['coverage'],'fitted_response':qr['coverage']}
        for policy,c in coverages.items():
            S,p=coverage_mixture(g,c)
            max_feas=max(max_feas,abs(c.sum()-2),max(0.,-c.min()),max(0.,c.max()-1))
            max_mixture=max(max_mixture,float(np.max(np.abs(p@S-c))))
            d,a=g.utilities(c)
            rows.append({'game_id':g.game_id,'policy':policy,'lambda':4,
                         'quantal_defender_value':float(quantal(g,c,4)@d),
                         'strong_br_defender_value':float(d[best_response(g,c,'strong')]),
                         'adverse_br_defender_value':float(d[best_response(g,c,'adverse')])})
        a=g.utilities(sr['coverage'])[1]
        max_br=max(max_br,float(a.max()-a[sr['target']]))
    with (OUT/'development_policies.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    recovery=[]
    for true_lam in [0.,1.,4.,10.]:
        records=[];rng=np.random.default_rng(100+int(true_lam))
        for g in games[:10]:
            for c in [uniform(g),loss_weighted(g),random_coverage(g,rng)]:
                counts=rng.multinomial(2000,quantal(g,c,true_lam))
                records.append((g,c,counts))
        fit=fit_lambda(records)
        recovery.append({'true_lambda':true_lam,'estimated_lambda':fit['lambda'],
                         'choices':fit['valid_choices'],'upper_boundary':fit['upper_boundary']})
    # A small-sample precision check at the planned 300 valid calibration choices/model.
    sparse_estimates=[]
    for replicate in range(30):
        rng=np.random.default_rng(8000+replicate);records=[]
        for g in games[:20]:
            for c in [uniform(g),loss_weighted(g),random_coverage(g,rng)]:
                records.append((g,c,rng.multinomial(5,quantal(g,c,4))))
        sparse_estimates.append(fit_lambda(records)['lambda'])
    summary={
        'date':'2026-10-30','kind':'Scripted offline validation ONLY; no LLM experiment results',
        'tests_run':result.testsRun,'tests_passed':result.wasSuccessful(),
        'development_games':len(games),'policy_evaluations':len(rows),
        'max_coverage_feasibility_error':max_feas,'max_mixture_reconstruction_error':max_mixture,
        'max_sse_best_response_violation':max_br,'failed_qr_starts':failed,'total_qr_starts':30*15,
        'mean_development_values_at_known_lambda_4':{
            policy:float(np.mean([r['quantal_defender_value'] for r in rows if r['policy']==policy]))
            for policy in coverages},
        'parameter_recovery':recovery,
        'planned_size_recovery':{'true_lambda':4,'replicates':30,'choices_per_replicate':300,
            'mean_estimate':float(np.mean(sparse_estimates)),
            'min_estimate':float(min(sparse_estimates)),'max_estimate':float(max(sparse_estimates)),
            'estimates':sparse_estimates,'note':'Monte Carlo development diagnostic, not a confidence interval or an LLM result'},
        'held_out_policy_evaluations':0,'project_llm_calls':0,'api_spend_usd':0,
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},
        'protocol_sha256':digest,
        'source_sha256':{p.name:sha(p) for p in [ROOT/'security_game.py',ROOT/'test_security_game.py',ROOT/'run_validation.py']}}
    save_json(OUT/'validation_summary.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
