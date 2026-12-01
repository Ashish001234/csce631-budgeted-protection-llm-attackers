"""Follow-up (2026-11-21): pre-specified analysis of the margin-SSE experiment.

Runs only after margin_client.py --mode lock has frozen a complete collection.
Writes analysis/followup_margin_results.json. No API calls.
"""
import json
import numpy as np
import margin_client as mc
from security_game import Game, response_summary, paired_analysis, interpret

OUT = mc.ROOT / 'analysis'
ARMS = ['sse_concurrent', 'eps_0.01', 'eps_0.03', 'eps_0.06']
EPS_ARMS = ARMS[1:]
SEED = 632


def valid_only_ci(a, b):
    if any(x['valid_only'] is None or y['valid_only'] is None for x, y in zip(a, b)):
        return None, None
    delta = np.array([x['valid_only'] - y['valid_only'] for x, y in zip(a, b)])
    ix = np.random.default_rng(SEED).integers(0, len(delta), (10000, len(delta)))
    return float(delta.mean()), np.quantile(delta[ix].mean(axis=1), [.025, .975]).tolist()


def contrast(a, b):
    r = paired_analysis(a, b, seed=SEED, draws=10000)
    r['interpretation_pessimistic'] = interpret(r['pessimistic_ci'], .05)
    r['valid_only_mean'], r['valid_only_ci'] = valid_only_ci(a, b)
    return r


def b_rule(ci):
    return 'eps_better' if ci[0] > 0 else 'fitted_better' if ci[1] < 0 else 'no_detectable_difference'


def main():
    m = mc.load_manifest()
    lock = json.loads((mc.OUT / 'collection_lock.json').read_text()); snap = lock['snapshot']
    assert mc.cc.client.digest(snap) == lock['sha256'] and snap['checks']['all_checks_passed']
    for f, k in [('events.jsonl', 'events_sha256'), ('manifest.json', 'manifest_sha256'), ('policy_lock.json', 'policy_lock_sha256'),
                 ('budget.json', 'budget_sha256'), ('completion_audit.json', 'audit_sha256')]:
        assert mc.cc.sha(mc.OUT / f) == snap[k], f
    _, rs = mc.records(m); resp = {r['trial_id']: r for r in rs}
    policies = {(p['game_id'], p['policy']): p for p in json.loads((mc.OUT / 'policies.json').read_text())['policies']}
    grouped = {}
    for t in m['trials']:
        grouped.setdefault((t['model']['id'], t['game_id'], t['policy']), []).append((t, resp[t['trial_id']]))
    assert len(grouped) == 160 and all(len(v) == 4 for v in grouped.values())
    per_game = {}
    for (model, gid, arm), pairs in grouped.items():
        t = pairs[0][0]; g = Game(**t['game']); targets = [r['target_id'] if r['valid'] else None for _, r in pairs]
        s = response_summary(g, t['coverage'], targets)
        designated = policies[(gid, arm)]['designated_target']
        s.update(model=model, game_id=gid, policy=arm, designated=sum(v == designated for v in targets if v is not None),
                 valid_count=sum(v is not None for v in targets), rational_value=policies[(gid, arm)]['rational_value'])
        per_game[(model, gid, arm)] = s
    primary_pg = json.loads((OUT / 'per_game_results.json').read_text())
    main_pg = {(r['model'], r['game_id'], r['policy']): r for r in primary_pg}
    models = sorted({k[0] for k in per_game}); games = sorted({k[1] for k in per_game})
    results = {'created_at': mc.cc.client.now(), 'collection_lock_sha256': lock['sha256'], 'bootstrap_seed': SEED, 'bootstrap_draws': 10000,
               'scope': 'Dated follow-up experiment (protocol_amendment_2026-11-21_margin_followup.json); separate from the primary pre-specified test.',
               'models': {}}
    for model in models:
        rows = lambda arm: [per_game[(model, g, arm)] for g in games]
        mainrows = lambda pol: [main_pg[(model, g, pol)] for g in games]
        summary = {}
        for arm in ARMS:
            r = rows(arm)
            vo = [x['valid_only'] for x in r if x['valid_only'] is not None]
            summary[arm] = {'valid_only_mean': float(np.mean(vo)), 'games_with_no_valid_answer': len(r) - len(vo),
                            'lower_mean': float(np.mean([x['lower'] for x in r])), 'upper_mean': float(np.mean([x['upper'] for x in r])),
                            'rational_value_mean': float(np.mean([x['rational_value'] for x in r])),
                            'valid': int(sum(x['valid_count'] for x in r)), 'designated_target_choices': int(sum(x['designated'] for x in r))}
        out = {'arms': summary, 'contrast_A_vs_sse_concurrent': {}, 'contrast_B_vs_primary_fitted': {}, 'recovery_fraction': {}}
        for arm in EPS_ARMS:
            out['contrast_A_vs_sse_concurrent'][arm] = contrast(rows(arm), rows('sse_concurrent'))
            b = contrast(rows(arm), mainrows('fitted_response')); b['decision'] = b_rule(b['pessimistic_ci'])
            out['contrast_B_vs_primary_fitted'][arm] = b
            obs, base, ideal = summary[arm]['valid_only_mean'], summary['sse_concurrent']['valid_only_mean'], summary[arm]['rational_value_mean']
            out['recovery_fraction'][arm] = (obs - base) / (ideal - base) if ideal != base else None
        out['contrast_C_drift_sse_concurrent_vs_primary_sse'] = contrast(rows('sse_concurrent'), mainrows('sse'))
        results['models'][model] = out
    OUT.mkdir(exist_ok=True)
    mc.cc.client.save(OUT / 'followup_margin_results.json', results)
    mc.cc.client.save(OUT / 'followup_margin_per_game.json', list(per_game.values()))
    print(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
