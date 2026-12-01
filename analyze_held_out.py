"""Pre-specified offline held-out analysis, after full collection lock."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import evaluation_client as ev
from security_game import Game,response_summary,paired_analysis,interpret

OUT=ev.ROOT/'analysis'
POLICIES=['uniform','loss_weighted','sse','fitted_response']

def primary(fitted,sse):
    result=paired_analysis(fitted,sse,seed=631,draws=10000)
    envelope=[result['pessimistic_ci'][0],result['optimistic_ci'][1]]
    result['conservative_interval_envelope']=envelope
    result['interpretation']=interpret(envelope,.05)
    # Equal game weights; complete-case display is secondary and not used for claims.
    if all(f['valid_only'] is not None and s['valid_only'] is not None for f,s in zip(fitted,sse)):
        delta=np.array([f['valid_only']-s['valid_only'] for f,s in zip(fitted,sse)])
        ix=np.random.default_rng(631).integers(0,len(delta),(10000,len(delta)))
        result['valid_only_mean']=float(delta.mean());result['valid_only_ci']=np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist()
    else:result['valid_only_mean']=None;result['valid_only_ci']=None
    return result

def main():
    m=ev.load_manifest();lock=json.loads((ev.OUT/'collection_lock.json').read_text());snap=lock['snapshot']
    assert ev.cc.client.digest(snap)==lock['sha256']
    for file,key in [('events.jsonl','events_sha256'),('manifest.json','manifest_sha256'),('policy_lock.json','policy_lock_sha256'),('budget.json','budget_sha256'),('completion_audit.json','audit_sha256')]:assert ev.cc.sha(ev.OUT/file)==snap[key]
    events,rs=ev.records(m);lookup={t['trial_id']:t for t in m['trials']}
    assert len(rs)==len(ev.cc.client.completed_ids(events))==1600
    grouped={};response_lookup={r['trial_id']:r for r in rs}
    for t in m['trials']:grouped.setdefault((t['model']['id'],t['game_id'],t['policy']),[]).append((t,response_lookup[t['trial_id']]))
    assert len(grouped)==160 and all(len(v)==10 for v in grouped.values())
    per_game=[]
    for (model,gid,policy),pairs in grouped.items():
        t=pairs[0][0];g=Game(**t['game']);c=t['coverage'];targets=[r['target_id'] if r['valid'] else None for _,r in pairs]
        score=response_summary(g,c,targets)
        # Independent direct reconstruction of the lower/upper payoff bounds.
        d,a=g.utilities(c)
        assert np.isclose(score['lower'],sum(d.min() if v is None else d[v] for v in targets)/10)
        assert np.isclose(score['upper'],sum(d.max() if v is None else d[v] for v in targets)/10)
        valid=[v for v in targets if v is not None]
        per_game.append({'model':model,'game_id':gid,'policy':policy,**score,'valid_count':len(valid),'best_responses':sum(a.max()-a[v]<=1e-8 for v in valid).item() if valid else 0})
    models={}
    for model in [x['id'] for x in m['models']]:
        rows=[r for r in per_game if r['model']==model];ids=sorted({r['game_id'] for r in rows});assert len(ids)==20
        get=lambda policy:[next(r for r in rows if r['policy']==policy and r['game_id']==gid) for gid in ids]
        policy_summary={}
        for policy in POLICIES:
            values=get(policy)
            policy_summary[policy]={'valid_only_mean':float(np.mean([r['valid_only'] for r in values])) if all(r['valid_only'] is not None for r in values) else None,'lower_mean':float(np.mean([r['lower'] for r in values])),'upper_mean':float(np.mean([r['upper'] for r in values])),'invalid':sum(r['invalid_count'] for r in values),'valid':sum(r['valid_count'] for r in values),'best_responses':sum(r['best_responses'] for r in values)}
        models[model]={'policies':policy_summary,'fitted_minus_sse':primary(get('fitted_response'),get('sse'))}
    result={'analyzed_at':ev.cc.client.now(),'collection_lock_sha256':lock['sha256'],'protocol_sha256':ev.cc.sha(ev.ROOT/'protocol_v1.json'),'bootstrap_seed':631,'bootstrap_draws':10000,'analysis_unit':'20 equally weighted paired held-out games per model; repetitions nested within games. Per-model intervals, no pooling or multiplicity adjustment.','scoring':'Expected normalized defender utility conditional on target choice; protection randomness integrated exactly. Invalid choices use min/max target payoff under their policy.','models':models,'no_new_api_calls':True,'implementation_sha256':ev.cc.sha(Path(__file__))}
    ev.cc.client.save(OUT/'held_out_results.json',result);ev.cc.client.save(OUT/'per_game_results.json',per_game)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
