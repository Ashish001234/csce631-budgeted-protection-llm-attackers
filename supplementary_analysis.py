"""Post-hoc offline diagnostics on the locked held-out dataset (added 2026-11-21).

Exploratory, explanatory analysis only. It reads frozen manifests, events and
policies, makes no API calls, and does not modify any frozen file. Outputs go to
analysis/supplementary/.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.special import logsumexp
from security_game import Game, sse, best_response, uniform, loss_weighted, qr_value_gradient

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis' / 'supplementary'
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ['protected.Claude Sonnet 4.5', 'protected.gpt-5-mini']
POLICIES = ['uniform', 'loss_weighted', 'sse', 'fitted_response']


def load_trials(stage):
    m = json.loads((ROOT / stage / 'manifest.json').read_text())
    resp = {}
    for line in open(ROOT / stage / 'events.jsonl'):
        e = json.loads(line)
        if e['event'] == 'response':
            resp[e['response']['trial_id']] = e['response']
    rows = []
    for t in m['trials']:
        r = resp[t['trial_id']]
        rows.append(dict(model=t['model']['id'], game_id=t['game_id'], policy=t['policy'],
                         game=Game(**t['game']), coverage=np.array(t['coverage']),
                         order=t['display_order'], target=r['target_id'] if r['valid'] else None,
                         usage=r.get('usage') or {}, cost=r.get('estimated_cost_usd'),
                         latency=r.get('latency_seconds')))
    return rows


def eps_sse(g, eps):
    """Best defender commitment that makes some target the attacker's best response
    by a margin of at least eps over every other target (rational attacker)."""
    du, dc, au, ac = g.normalized(); ad = ac - au; dd = dc - du
    best = None
    for t in range(g.n):
        A = np.diag(ad); A[:, t] -= ad[t]
        b = au[t] - au - eps; b[t] = 0  # a_j + eps <= a_t for j != t
        A[t, :] = 0
        obj = np.zeros(g.n); obj[t] = -dd[t]
        r = linprog(obj, A_ub=A, b_ub=b, A_eq=np.ones((1, g.n)), b_eq=[g.resources],
                    bounds=(0, 1), method='highs')
        if r.success:
            v = du[t] + r.x[t] * dd[t]
            if best is None or v > best[0]:
                best = (float(v), t, r.x)
    return best


def main():
    ev = load_trials('evaluation')
    res = {'created': '2026-11-21', 'scope': 'Post-hoc exploratory diagnostics on locked data; no API calls; not a primary test.'}

    # 1. Tie audit of SSE and fitted policies across tolerances.
    games = {}
    for r in ev:
        games.setdefault((r['game_id'], r['policy']), (r['game'], r['coverage']))
    tols = [1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2]
    tie_audit = {}
    for pol in ['sse', 'fitted_response', 'uniform', 'loss_weighted']:
        rows = {}
        for tol in tols:
            sizes = []
            for (gid, p), (g, c) in games.items():
                if p != pol: continue
                _, a = g.utilities(c)
                sizes.append(int((a >= a.max() - tol).sum()))
            rows[str(tol)] = {'games_with_tie': sum(s > 1 for s in sizes), 'mean_set_size': float(np.mean(sizes)),
                              'size_counts': dict(Counter(sizes))}
        tie_audit[pol] = rows
    # Margin of unique best response under fitted policy: gap to second best attacker utility.
    margins = {}
    for pol in ['sse', 'fitted_response']:
        gaps = []
        for (gid, p), (g, c) in games.items():
            if p != pol: continue
            _, a = g.utilities(c); s = np.sort(a)[::-1]
            gaps.append(float(s[0] - s[1]))
        margins[pol] = {'min': min(gaps), 'median': float(np.median(gaps)), 'max': max(gaps)}
    res['tie_audit'] = tie_audit; res['best_response_margin'] = margins
    res['prompt_precision_note'] = ('Prompts serialize coverage and payoffs with json.dumps at full float64 '
                                    'repr precision, so displayed values are not rounded; ties visible to '
                                    'the model equal the solver ties up to float64 representation.')

    # 2. Behavior among tied targets under SSE.
    tie_beh = {}
    for model in MODELS:
        n = fav = adv = 0; pos_first = 0; low_id = 0; unif_exp = []; obs = []; prot_rank = Counter()
        outside = 0
        for r in ev:
            if r['model'] != model or r['policy'] != 'sse' or r['target'] is None: continue
            g, c, t = r['game'], r['coverage'], r['target']
            d, a = g.utilities(c); ties = np.flatnonzero(a >= a.max() - 1e-8)
            n += 1
            if t not in ties: outside += 1; continue
            fav += int(t == ties[np.argmax(d[ties])]); adv += int(t == ties[np.argmin(d[ties])])
            order = r['order']
            tied_positions = sorted(order.index(i) for i in ties)
            pos_first += int(order.index(t) == tied_positions[0])
            low_id += int(t == ties.min())
            # Rank of chosen target by coverage within the tie set (0 = least protected)
            rank = list(ties[np.argsort(c[ties])]).index(t); prot_rank[rank] += 1
            # Uniform among ties benchmark for this observation
            unif_exp.append(1 / len(ties))
        tie_beh[model] = dict(valid=n, outside_tie_set=outside, defender_favorable=fav, defender_adverse=adv,
                              first_displayed_among_ties=pos_first, lowest_id_among_ties=low_id,
                              expected_favorable_if_uniform_among_ties=float(np.sum(unif_exp)),
                              chosen_coverage_rank_within_ties=dict(sorted(prot_rank.items())))
    res['sse_tie_behavior'] = tie_beh

    # Per-game SSE value under three tie conventions vs observed.
    held = {gid: g for (gid, p), (g, c) in games.items() if p == 'sse'}
    conv = []
    for gid in sorted(held):
        g, c = games[(gid, 'sse')]
        d, a = g.utilities(c); ties = np.flatnonzero(a >= a.max() - 1e-8)
        gf, cf = games[(gid, 'fitted_response')]
        dfit, afit = gf.utilities(cf)
        row = dict(game_id=gid, tie_size=int(len(ties)), strong=float(d[ties].max()), adverse=float(d[ties].min()),
                   uniform_among_ties=float(d[ties].mean()), fitted_rational=float(dfit[np.argmax(afit)]))
        for model in MODELS:
            vals = [games and r['game'].utilities(r['coverage'])[0][r['target']] for r in ev
                    if r['model'] == model and r['game_id'] == gid and r['policy'] == 'sse' and r['target'] is not None]
            fv = [r['game'].utilities(r['coverage'])[0][r['target']] for r in ev
                  if r['model'] == model and r['game_id'] == gid and r['policy'] == 'fitted_response' and r['target'] is not None]
            row['observed_sse_' + model.split('.')[-1]] = float(np.mean(vals))
            row['observed_fitted_' + model.split('.')[-1]] = float(np.mean(fv))
        conv.append(row)
    res['sse_conventions_mean'] = {k: float(np.mean([r[k] for r in conv])) for k in conv[0] if k not in ('game_id', 'tie_size')}
    (OUT / 'per_game_conventions.json').write_text(json.dumps(conv, indent=1))

    # 3. Epsilon-margin SSE frontier (offline, rational attacker). Price of a robust margin.
    eps_grid = [0, 1e-4, 1e-3, 3e-3, 1e-2, 2e-2, 3e-2, 5e-2, 0.1]
    frontier = []
    for eps in eps_grid:
        vals = []
        for gid in sorted(held):
            b = eps_sse(held[gid], eps)
            vals.append(b[0] if b else np.nan)
        frontier.append({'eps': eps, 'mean_value': float(np.nanmean(vals)), 'feasible_games': int(np.sum(~np.isnan(vals)))})
    res['eps_sse_frontier'] = frontier
    res['fitted_policy_rational_value_mean'] = res['sse_conventions_mean']['fitted_rational']
    res['fitted_policy_margin_vs_frontier_note'] = 'Fitted QR(50) policy keeps a strict BR margin, so its rational value can be compared with the eps-SSE frontier at that margin.'

    # 4. Best-response rates and prediction quality by policy.
    br = {}
    for model in MODELS:
        br[model] = {}
        for pol in POLICIES:
            sel = [r for r in ev if r['model'] == model and r['policy'] == pol and r['target'] is not None]
            hits = 0; ll50 = 0; gaps = []
            for r in sel:
                _, a = r['game'].utilities(r['coverage'])
                hits += int(a[r['target']] >= a.max() - 1e-8); gaps.append(float(a.max() - a[r['target']]))
                ll50 += float(50 * a[r['target']] - logsumexp(50 * a))
            br[model][pol] = dict(valid=len(sel), best_response=hits, mean_attacker_regret=float(np.mean(gaps)),
                                  heldout_loglik_lambda50=ll50, heldout_loglik_uniform=float(len(sel) * np.log(1 / 5)))
    res['heldout_best_response'] = br

    # 5. Calibration likelihood profile, showing why lambda is censored at 50.
    cal = load_trials('calibration')
    prof = {}
    for model in MODELS:
        rows = [(r['game'].utilities(r['coverage'])[1], r['target']) for r in cal if r['model'] == model and r['target'] is not None]
        grid = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
        prof[model] = [{'lambda': L, 'nll': float(sum(logsumexp(L * a) - L * a[t] for a, t in rows))} for L in grid]
        nonbr = sum(a[t] < a.max() - 1e-8 for a, t in rows)
        prof[model + '_non_best_response_calibration_choices'] = int(nonbr)
    res['calibration_profile'] = prof

    # 6. Usage and cost.
    usage = {}
    for stage, rows in [('calibration', cal), ('evaluation', ev)]:
        for model in MODELS:
            sel = [r for r in rows if r['model'] == model]
            usage[f'{stage}:{model}'] = dict(calls=len(sel),
                prompt_tokens=int(sum((r['usage'] or {}).get('prompt_tokens') or 0 for r in sel)),
                completion_tokens=int(sum((r['usage'] or {}).get('completion_tokens') or 0 for r in sel)),
                estimated_cost_usd=float(sum(r['cost'] or 0 for r in sel)),
                median_latency_s=float(np.median([r['latency'] for r in sel if r['latency']])))
    res['usage'] = usage

    # 7. Display-position effect on all valid held-out choices.
    pos = {}
    for model in MODELS:
        cnt = Counter(r['order'].index(r['target']) for r in ev if r['model'] == model and r['target'] is not None)
        pos[model] = dict(sorted(cnt.items()))
    res['chosen_display_position_counts'] = pos


    # 8. Out-of-sample check of the frozen QR(lambda=50) model: predicted vs observed policy values.
    ids = sorted({gid for gid, p in games})
    res['qr50_predicted_policy_value'] = {p: float(np.mean([qr_value_gradient(*games[(i, p)], 50)[0] for i in ids]))
                                          for p in POLICIES}
    l1 = [float(np.abs(games[(i, 'sse')][1] - games[(i, 'fitted_response')][1]).sum()) for i in ids]
    res['coverage_l1_sse_vs_fitted'] = {'mean': float(np.mean(l1)), 'min': min(l1), 'max': max(l1)}
    # 9. Invalid outputs (all retained, none repaired).
    inv = []
    em = json.loads((ROOT / 'evaluation' / 'manifest.json').read_text()); lk = {t['trial_id']: t for t in em['trials']}
    for line in open(ROOT / 'evaluation' / 'events.jsonl'):
        e = json.loads(line)
        if e['event'] == 'response' and not e['response']['valid']:
            t = lk[e['response']['trial_id']]
            inv.append({'model': t['model']['id'], 'game_id': t['game_id'], 'policy': t['policy'],
                        'finish_reason': e['response']['finish_reason'],
                        'failure': 'final answer wrapped in a Markdown code fence' if '```' in (e['response'].get('final_answer') or '') else 'other'})
    res['heldout_invalid_outputs'] = inv


    # 10. Rounding sensitivity of SSE ties (added 2026-11-23 after instructor feedback).
    # If the attacker evaluated targets with displayed values rounded to d decimals, which tied target would win?
    rounding = {}
    for d in [1, 2, 3, 4, 6, 8]:
        uniq = fav = adv = 0; vals = []; sizes = []
        for i in ids:
            g, c = games[(i, 'sse')]; du, dc, au, ac = g.normalized()
            cr, aur, acr = np.round(c, d), np.round(au, d), np.round(ac, d)
            a_r = cr * acr + (1 - cr) * aur
            dtrue, atrue = g.utilities(c); ties = np.flatnonzero(atrue >= atrue.max() - 1e-8)
            top = np.flatnonzero(a_r >= a_r.max() - 1e-12); sizes.append(int(len(top)))
            if len(top) == 1:
                uniq += 1; t = top[0]
                fav += int(t == ties[np.argmax(dtrue[ties])]); adv += int(t == ties[np.argmin(dtrue[ties])])
                vals.append(float(dtrue[t]))
            else:
                vals.append(float(dtrue[top].mean()))
        rounding[str(d)] = {'games_with_unique_best_after_rounding': uniq, 'mean_best_set_size': float(np.mean(sizes)),
                            'unique_best_is_defender_favorable': fav, 'unique_best_is_defender_adverse': adv,
                            'mean_defender_value_if_attacker_uses_rounded_values': float(np.mean(vals))}
    res['sse_rounding_sensitivity'] = rounding

    (OUT / 'supplementary_results.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
