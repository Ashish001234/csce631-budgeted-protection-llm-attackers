"""Audit complete calibration and lock fitted response parameters before evaluation."""
import json
from collections import Counter
import numpy as np
from scipy.special import softmax,logsumexp
import calibration_client as cc
from security_game import Game,parse_target

m=cc.prepare();events,rs,lookup=cc.records(m)
assert len(rs)==600 and len(cc.client.completed_ids(events))==600, 'Calibration incomplete'
fit=json.loads((cc.DIRECTORY/'response_models.json').read_text())
assert fit['complete'] and fit['events_sha256']==cc.sha(cc.DIRECTORY/'events.jsonl')
assert fit['manifest_sha256']==cc.sha(cc.DIRECTORY/'manifest.json')
out={}
for model in m['config']['models']:
    all_rows=[r for r in rs if lookup[r['trial_id']]['model']['id']==model['id']]
    assert len(all_rows)==300
    cells=Counter((lookup[r['trial_id']]['game_id'],lookup[r['trial_id']]['policy']) for r in all_rows)
    assert len(cells)==60 and set(cells.values())=={5}
    for r in all_rows:
        t=parse_target(cc.client.final_answer(r['raw_response'])) if r['status']=='ok' else None
        assert t==r['target_id'] and (t is not None)==r['valid']
    rows=[r for r in all_rows if r['valid']];result=fit['models'][model['id']];lam=result['lambda']
    nll=0.;derivative=0.;best=0;gaps=[]
    for r in rows:
        t=lookup[r['trial_id']];a=Game(**t['game']).utilities(t['coverage'])[1];chosen=r['target_id']
        nll+=float(logsumexp(lam*a)-lam*a[chosen]);derivative+=float(softmax(lam*a)@a-a[chosen])
        gap=float(a.max()-a[chosen]);gaps.append(gap);best+=int(gap<=1e-8)
    assert np.isclose(nll,result['negative_log_likelihood'])
    if lam==50:assert derivative<=1e-6
    elif lam==0:assert derivative>=-1e-6
    else:assert abs(derivative)<1e-4
    out[model['id']]={'completed':len(all_rows),'valid':len(rows),'invalid':300-len(rows),'lambda':lam,'negative_log_likelihood':nll,'nll_derivative_at_fitted_lambda':derivative,'best_response_choices':best,'mean_attacker_payoff_gap':float(np.mean(gaps)),'upper_boundary':result['upper_boundary']}
summary=json.loads((cc.DIRECTORY/'summary.json').read_text())
assert summary['unfinished_attempts']==0 and summary['unknown_usage_reservations']==0
assert summary['rolling_project_estimated_or_reserved_usd']+summary['rolling_other_local_usd']<=10
cc.client.save(cc.DIRECTORY/'final_fit_diagnostics.json',{'scope':'Complete calibration only; no held-out evidence','models':out,'all_checks_passed':True})
snapshot={'created_at':cc.client.now(),'response_models_sha256':cc.sha(cc.DIRECTORY/'response_models.json'),'manifest_sha256':fit['manifest_sha256'],'events_sha256':fit['events_sha256'],'settings_lock_sha256':fit['settings_lock_sha256'],'fit_implementation_sha256':cc.sha(cc.ROOT/'security_game.py'),'models':fit['models'],'scope':'Final calibration response models only. Defender policy files and held-out evaluation are not yet produced.'}
path=cc.DIRECTORY/'response_models_lock.json'
if path.exists():raise RuntimeError('Existing final model lock preserved')
cc.client.save(path,{'snapshot':snapshot,'sha256':cc.client.digest(snapshot)})
print(json.dumps(out,indent=2))
print('Final model lock saved; all calibration balance, parsing, likelihood, and budget checks passed.')
