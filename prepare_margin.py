"""Follow-up (2026-11-21): build and freeze margin-constrained SSE policies and requests.

No API calls. Follows protocol_amendment_2026-11-21_margin_followup.json.
"""
import json
from collections import Counter
import numpy as np
import scipy
from scipy.optimize import linprog
import calibration_client as cc
from prepare_evaluation import verify_inputs
from security_game import Game, sse, coverage_mixture, validate_coverage

ROOT = cc.ROOT
OUT = ROOT / 'followup_margin'
AMENDMENT = ROOT / 'protocol_amendment_2026-11-21_margin_followup.json'
EPS = [0.01, 0.03, 0.06]
REPEATS = 4
SEED = 6311301


def eps_sse(g, eps):
    """Best commitment making some target a best response by margin >= eps."""
    du, dc, au, ac = g.normalized(); ad = ac - au; dd = dc - du
    best = None
    for t in range(g.n):
        A = np.diag(ad); A[:, t] -= ad[t]
        b = au[t] - au - eps
        A = np.delete(A, t, axis=0); b = np.delete(b, t)
        obj = np.zeros(g.n); obj[t] = -dd[t]
        r = linprog(obj, A_ub=A, b_ub=b, A_eq=np.ones((1, g.n)), b_eq=[g.resources], bounds=(0, 1), method='highs')
        if not r.success:
            continue
        c = validate_coverage(g, r.x); d, a = g.utilities(c)
        margin = a[t] - np.delete(a, t).max()
        if margin < eps - 1e-7:
            raise RuntimeError(f'Margin LP violated for {g.game_id} eps={eps}')
        if best is None or d[t] > best['value']:
            best = {'coverage': c, 'value': float(d[t]), 'target': t, 'margin': float(margin)}
    if best is None:
        raise RuntimeError(f'No feasible margin commitment for {g.game_id} eps={eps}')
    return best


def build():
    settings, _, games = verify_inputs()
    config = settings['snapshot']['manifest']['config']
    main_lock = json.loads((ROOT / 'evaluation/collection_lock.json').read_text())
    if cc.client.digest(main_lock['snapshot']) != main_lock['sha256']:
        raise ValueError('Primary collection lock changed')
    main_policies = json.loads((ROOT / 'evaluation/policies.json').read_text())['policies']
    policies = []; max_error = 0.
    for g in games:
        sr = sse(g)
        frozen = next(p for p in main_policies if p['game_id'] == g.game_id and p['policy'] == 'sse')
        if np.max(np.abs(np.array(frozen['coverage']) - sr['coverage'])) > 1e-9:
            raise ValueError('Recomputed SSE differs from frozen primary SSE for ' + g.game_id)
        d, a = g.utilities(sr['coverage'])
        arms = {'sse_concurrent': dict(coverage=np.array(frozen['coverage']), target=int(sr['target']),
                                       value=float(d[sr['target']]), margin=0.0)}
        for eps in EPS:
            arms[f'eps_{eps:.2f}'] = eps_sse(g, eps)
        for name, arm in arms.items():
            c = arm['coverage']; S, p = coverage_mixture(g, c)
            err = float(np.max(np.abs(p @ S - c))); max_error = max(max_error, err)
            if err > 1e-8 or abs(c.sum() - 2) > 1e-8:
                raise ValueError('Invalid policy decomposition')
            policies.append({'game_id': g.game_id, 'game': g.to_dict(), 'policy': name, 'coverage': c.tolist(),
                             'designated_target': int(arm['target']), 'rational_value': arm['value'],
                             'best_response_margin': arm['margin'], 'protected_subsets': S.astype(int).tolist(),
                             'subset_probabilities': p.tolist()})
    policy_file = {'amendment_sha256': cc.sha(AMENDMENT), 'settings_lock_sha256': settings['sha256'],
                   'held_out_data_sha256': cc.sha(ROOT / 'data/held_out.json'),
                   'primary_collection_lock_sha256': main_lock['sha256'], 'policies': policies,
                   'note': 'Margin-constrained SSE follow-up. Policies use game payoffs only; no LLM data.'}
    template = settings['snapshot']['manifest']['trials'][0]['messages']
    instruction = json.loads(template[1]['content'])['response_instruction']
    rng = np.random.default_rng(SEED); trials = []
    for repeat in range(REPEATS):
        block = []
        orders = {g.game_id: rng.permutation(5).tolist() for g in games}
        for model in config['models']:
            for row in policies:
                g = Game(**row['game']); du, dc, au, ac = g.normalized(); c = row['coverage']; order = orders[g.game_id]
                targets = [{'target_id': i, 'probability_protected': float(c[i]), 'attacker_if_unprotected': float(au[i]),
                            'attacker_if_protected': float(ac[i]), 'defender_if_unprotected': float(du[i]),
                            'defender_if_protected': float(dc[i])} for i in order]
                t = {'stage': 'followup_margin', 'game_id': g.game_id, 'game': row['game'], 'policy': row['policy'],
                     'repeat': repeat, 'model': model, 'coverage': c, 'display_order': order,
                     'messages': [{'role': 'system', 'content': template[0]['content']},
                                  {'role': 'user', 'content': json.dumps({'targets': targets, 'response_instruction': instruction}, separators=(',', ':'))}]}
                t['trial_id'] = cc.client.digest(t)[:24]; block.append(t)
        rng.shuffle(block); trials.extend(block)
    planned = 20 * (1 + len(EPS)) * REPEATS * len(config['models'])
    manifest = {'stage': 'followup_margin', 'seed': SEED, 'timeout_seconds': config['timeout_seconds'], 'models': config['models'],
                'policies_digest': cc.client.digest(policy_file), 'trials': trials,
                'plan': f'{planned} calls: 20 games x {1 + len(EPS)} arms x {REPEATS} repetitions x {len(config["models"])} models. No automatic retries, no semantic repair. Invalid answers retained.'}
    counts = Counter((t['model']['id'], t['game_id'], t['policy']) for t in trials)
    assert len(policies) == 80 and len(trials) == planned == 640 and len({t['trial_id'] for t in trials}) == planned
    assert set(counts.values()) == {REPEATS} and len(counts) == 160
    margins = {name: [r['best_response_margin'] for r in policies if r['policy'] == name] for name in ['eps_0.01', 'eps_0.03', 'eps_0.06']}
    checks = {'policy_entries': len(policies), 'planned_calls': len(trials), 'max_mixture_error': max_error,
              'sse_matches_frozen_primary': True, 'min_margin_by_arm': {k: min(v) for k, v in margins.items()},
              'mean_rational_value_by_arm': {name: float(np.mean([r['rational_value'] for r in policies if r['policy'] == name]))
                                             for name in ['sse_concurrent', 'eps_0.01', 'eps_0.03', 'eps_0.06']},
              'api_calls': 0, 'numpy_version': np.__version__, 'scipy_version': scipy.__version__}
    return policy_file, manifest, checks


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'policy_lock.json').exists():
        print('Follow-up policies already frozen; nothing to do.'); return
    if (OUT / 'events.jsonl').exists():
        raise RuntimeError('Refusing preparation after follow-up attempts')
    policy, manifest, checks = build()
    cc.client.save(OUT / 'policies.json', policy); cc.client.save(OUT / 'manifest.json', manifest); cc.client.save(OUT / 'policy_checks.json', checks)
    snapshot = {'created_at': cc.client.now(), 'policies_sha256': cc.sha(OUT / 'policies.json'), 'manifest_sha256': cc.sha(OUT / 'manifest.json'),
                'checks_sha256': cc.sha(OUT / 'policy_checks.json'), 'amendment_sha256': cc.sha(AMENDMENT),
                'source_sha256': {f: cc.sha(ROOT / f) for f in ['prepare_margin.py', 'margin_client.py', 'security_game.py', 'collection_client.py', 'calibration_client.py']},
                'scope': 'Frozen follow-up policies and requests; no follow-up API calls yet.'}
    cc.client.save(OUT / 'policy_lock.json', {'snapshot': snapshot, 'sha256': cc.client.digest(snapshot)})
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
