"""Reproduce the report's main numbers from the shareable release (added 2026-12-01).

Reads the frozen manifests (games, coverages, prompts) and the sanitized response
tables in logs_sanitized/, recomputes the calibration fit, Table 1, the primary
fitted-minus-SSE intervals, the tie counts and the follow-up contrasts, and checks
each against the saved analysis files. No API calls, no credentials.

    python reproduce_from_release.py
Requires numpy, scipy (see requirements.txt). Exits with status 1 on any mismatch.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from security_game import Game, response_summary, paired_analysis, fit_lambda

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'logs_sanitized'
MODELS = ['protected.Claude Sonnet 4.5', 'protected.gpt-5-mini']
checks = []


def check(name, got, want, tol=1e-9):
    ok = got is None and want is None or abs(float(got) - float(want)) <= tol
    checks.append(ok); print(f"{'PASS' if ok else 'FAIL'}  {name}: {got} vs saved {want}")


def load(stage, folder):
    trials = {t['trial_id']: t for t in json.loads((ROOT / folder / 'manifest.json').read_text())['trials']}
    rows = list(csv.DictReader(open(LOGS / f'{stage}_responses.csv', encoding='utf-8')))
    assert len(rows) == len(trials), 'response table and manifest disagree'
    cells = defaultdict(list)
    for r in rows:
        t = trials[r['trial_id']]
        cells[(r['model'], r['game_id'], r['policy'])].append((t, int(r['target_id']) if r['valid'] == 'True' else None))
    return cells


def per_game(cells):
    out = {}
    for key, pairs in cells.items():
        t = pairs[0][0]; g = Game(**t['game']); targets = [v for _, v in pairs]
        s = response_summary(g, t['coverage'], targets)
        _, a = g.utilities(np.array(t['coverage']))
        s['best_responses'] = sum(a.max() - a[v] <= 1e-8 for v in targets if v is not None)
        s['valid_count'] = sum(v is not None for v in targets)
        out[key] = s
    return out


def valid_only_ci(a, b, seed):
    delta = np.array([x['valid_only'] - y['valid_only'] for x, y in zip(a, b)])
    ix = np.random.default_rng(seed).integers(0, len(delta), (10000, len(delta)))
    return float(delta.mean()), np.quantile(delta[ix].mean(axis=1), [.025, .975]).tolist()


def main():
    # Calibration fit (lambda censored at 50).
    saved = json.loads((ROOT / 'calibration/response_models.json').read_text())['models']
    for model in MODELS:
        groups = {}
        for (m, gid, pol), pairs in load('calibration', 'calibration').items():
            if m != model:
                continue
            for t, v in pairs:
                key = (gid, pol, json.dumps(t['coverage']))
                groups.setdefault(key, (Game(**t['game']), np.array(t['coverage']), np.zeros(5)))
                if v is not None:
                    groups[key][2][v] += 1
        fit = fit_lambda(list(groups.values()), upper=50)
        check(f'{model} calibration lambda', fit['lambda'], saved[model]['lambda'], 1e-6)
        check(f'{model} calibration NLL', fit['negative_log_likelihood'], saved[model]['negative_log_likelihood'], 1e-6)

    # Held-out: Table 1 and the primary comparison.
    saved = json.loads((ROOT / 'analysis/held_out_results.json').read_text())['models']
    pg = per_game(load('held_out', 'evaluation'))
    for model in MODELS:
        games = sorted({k[1] for k in pg if k[0] == model})
        rows = lambda pol: [pg[(model, g, pol)] for g in games]
        for pol in ['uniform', 'loss_weighted', 'sse', 'fitted_response']:
            r = rows(pol)
            check(f'{model} {pol} valid-only mean', np.mean([x['valid_only'] for x in r]), saved[model]['policies'][pol]['valid_only_mean'])
            check(f'{model} {pol} best responses', sum(x['best_responses'] for x in r), saved[model]['policies'][pol]['best_responses'])
        res = paired_analysis(rows('fitted_response'), rows('sse'), seed=631, draws=10000)
        s = saved[model]['fitted_minus_sse']
        check(f'{model} pessimistic gain', res['pessimistic_mean'], s['pessimistic_mean'])
        check(f'{model} pessimistic CI low', res['pessimistic_ci'][0], s['pessimistic_ci'][0])
        check(f'{model} pessimistic CI high', res['pessimistic_ci'][1], s['pessimistic_ci'][1])
        vm, vci = valid_only_ci(rows('fitted_response'), rows('sse'), 631)
        check(f'{model} valid-only gain', vm, s['valid_only_mean'])

    # Ties under SSE: defender-favorable choices among tied best responses.
    saved_ties = json.loads((ROOT / 'analysis/tie_diagnostics.json').read_text())['models']
    for model in MODELS:
        fav = 0
        for (m, gid, pol), pairs in load('held_out', 'evaluation').items():
            if m != model or pol != 'sse':
                continue
            for t, v in pairs:
                if v is None:
                    continue
                d, a = Game(**t['game']).utilities(np.array(t['coverage'])); ties = np.flatnonzero(a >= a.max() - 1e-8)
                fav += int(v == ties[np.argmax(d[ties])])
        check(f'{model} defender-favorable SSE choices', fav, saved_ties[model]['observed_sse_defender_favorable'])

    # Follow-up: epsilon-SSE minus same-session SSE.
    saved = json.loads((ROOT / 'analysis/followup_margin_results.json').read_text())['models']
    fg = per_game(load('followup_margin', 'followup_margin'))
    for model in MODELS:
        games = sorted({k[1] for k in fg if k[0] == model})
        rows = lambda pol: [fg[(model, g, pol)] for g in games]
        for arm in ['eps_0.01', 'eps_0.03', 'eps_0.06']:
            res = paired_analysis(rows(arm), rows('sse_concurrent'), seed=632, draws=10000)
            s = saved[model]['contrast_A_vs_sse_concurrent'][arm]
            check(f'{model} follow-up {arm} gain', res['pessimistic_mean'], s['pessimistic_mean'])
            check(f'{model} follow-up {arm} CI low', res['pessimistic_ci'][0], s['pessimistic_ci'][0])

    print(f'\n{sum(checks)}/{len(checks)} checks passed')
    sys.exit(0 if all(checks) else 1)


if __name__ == '__main__':
    main()
