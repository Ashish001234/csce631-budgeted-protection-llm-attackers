"""Figures for the presentation and final report (added 2026-11-21).
Reads analysis/*.json and analysis/supplementary/*.json; no API calls."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from security_game import Game

ROOT = Path(__file__).resolve().parent
import os
A = ROOT / 'analysis'
SLIDE = os.environ.get('SLIDES') == '1'
FIG = ROOT / 'figures' / ('slides' if SLIDE else ''); FIG.mkdir(parents=True, exist_ok=True)
_subplots = plt.subplots
def _scaled(*a, **k):
    if SLIDE and 'figsize' in k:
        k['figsize'] = (k['figsize'][0] * 0.72, k['figsize'][1] * 0.72)
    return _subplots(*a, **k)
plt.subplots = _scaled
MODELS = ['protected.Claude Sonnet 4.5', 'protected.gpt-5-mini']
LABEL = {MODELS[0]: 'Claude Sonnet 4.5', MODELS[1]: 'GPT-5-mini'}
BLUE, ORANGE, AQUA, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#6250d6'
G1, G2 = '#b9b8b2', '#7d7c76'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
                     'savefig.dpi': 220, 'savefig.bbox': 'tight', 'legend.frameon': False})

R = json.loads((A / 'held_out_results.json').read_text())
S = json.loads((A / 'supplementary' / 'supplementary_results.json').read_text())
PG = json.loads((A / 'per_game_results.json').read_text())
CONV = json.loads((A / 'supplementary' / 'per_game_conventions.json').read_text())


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'{name}.{ext}')
    plt.close(fig)


# 1. Primary gain with 95% CIs and the +0.05 threshold.
fig, ax = plt.subplots(figsize=(8, 3.6))
rows = [('Pessimistic (primary)', 'pessimistic'), ('Valid-only', 'valid_only'), ('Optimistic', 'optimistic')]
y = 0
ticks = []
for model, col in zip(MODELS, [BLUE, ORANGE]):
    f = R['models'][model]['fitted_minus_sse']
    for i, (lab, key) in enumerate(rows):
        mean = f[f'{key}_mean']; lo, hi = f[f'{key}_ci']
        ax.plot([lo, hi], [y, y], color=col, lw=2.2, solid_capstyle='round')
        ax.plot(mean, y, 'o', ms=9 if i == 0 else 7, color=col, mec='white', mew=1.5,
                alpha=1 if i == 0 else 0.75)
        if i == 0:
            ax.text(hi + 0.006, y, f'+{mean:.3f}  [{lo:+.3f}, {hi:+.3f}]', va='center', fontsize=10.5, color=INK)
        ticks.append((y, f'{LABEL[model]}: {lab}'))
        y -= 1
    y -= 0.6
ax.axvline(0, color=INK2, lw=1)
ax.axvline(0.05, color=INK, lw=1.2, ls='--')
ax.text(0.052, 0.55, 'pre-specified +0.05\npractical threshold', fontsize=9.5, color=INK, va='bottom')
ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=10.5)
ax.set_xlim(-0.01, 0.33); ax.set_ylim(y + 0.3, 1.6)
ax.set_xlabel('Fitted-response minus SSE, normalized defender payoff (95% bootstrap CI)')
ax.grid(axis='y', visible=False)
save(fig, 'fig1_primary_gain')

# 2. Four-policy comparison with theoretical SSE reference lines.
POL = [('uniform', 'Uniform', G1), ('loss_weighted', 'Loss-weighted', G2), ('sse', 'SSE (executed)', ORANGE),
       ('fitted_response', 'Fitted-response', BLUE)]
fig, ax = plt.subplots(figsize=(8, 4.2))
w = 0.19
for j, model in enumerate(MODELS):
    for i, (k, lab, col) in enumerate(POL):
        p = R['models'][model]['policies'][k]
        x = j + (i - 1.5) * (w + 0.015)
        v = p['valid_only_mean']
        ax.bar(x, v, w, color=col, label=lab if j == 0 else None, zorder=2)
        ax.text(x, v + 0.012, f'{v:.3f}', ha='center', fontsize=9.5, color=INK)
ideal = S['sse_conventions_mean']['strong']; adv = S['sse_conventions_mean']['adverse']
ax.axhline(ideal, color=INK, ls='--', lw=1.2, label=f'Ideal strong SSE ({ideal:.3f})')
ax.axhline(adv, color=INK2, ls=':', lw=1.4, label=f'Adverse-tie SSE ({adv:.3f})')
ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL[m] for m in MODELS])
ax.set_ylabel('Mean defender payoff'); ax.set_ylim(0, 0.8); ax.set_xlim(-0.55, 1.55)
ax.grid(axis='x', visible=False)
ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=10, handlelength=1.6, columnspacing=1.2)
save(fig, 'fig2_policy_comparison')

# 3. Per-game gains (valid-only), sorted by GPT gain.
def gains(model):
    out = {}
    for gid in {r['game_id'] for r in PG}:
        f = next(r for r in PG if r['model'] == model and r['game_id'] == gid and r['policy'] == 'fitted_response')
        s = next(r for r in PG if r['model'] == model and r['game_id'] == gid and r['policy'] == 'sse')
        out[gid] = (f['valid_only'] - s['valid_only'], f['lower'] - s['upper'])
    return out
gs = {m: gains(m) for m in MODELS}
order = sorted(gs[MODELS[1]], key=lambda g: gs[MODELS[1]][g][0])
fig, ax = plt.subplots(figsize=(8, 4.6))
yy = np.arange(len(order))
for m, col, off in zip(MODELS, [BLUE, ORANGE], [0.15, -0.15]):
    ax.scatter([gs[m][g][0] for g in order], yy + off, s=46, color=col, edgecolor='white', lw=1.2, label=LABEL[m], zorder=3)
ax.axvline(0, color=INK2, lw=1); ax.axvline(0.05, color=INK, lw=1.1, ls='--')
ax.set_yticks(yy); ax.set_yticklabels([g.replace('study-', 'game ') for g in order], fontsize=8.5)
ax.set_xlabel('Per-game gain, fitted minus executed SSE (valid-only)')
ax.legend(loc='lower right', fontsize=10)
ax.grid(axis='y', visible=False)
save(fig, 'fig3_per_game_gain')
pos = {LABEL[m]: dict(valid_only_positive=sum(v[0] > 0 for v in gs[m].values()),
                      pessimistic_positive=sum(v[1] > 0 for v in gs[m].values()),
                      above_threshold=sum(v[0] > 0.05 for v in gs[m].values())) for m in MODELS}

# 4. Tie-breaking mechanism: SSE value under tie conventions vs observed.
sc = S['sse_conventions_mean']
items = [('SSE, adverse tie-breaking (theory)', sc['adverse'], G2, 'o'),
         ('SSE, uniform over tied targets (theory)', sc['uniform_among_ties'], G2, 'o'),
         ('SSE observed, GPT-5-mini', sc['observed_sse_gpt-5-mini'], ORANGE, 's'),
         ('SSE observed, Claude Sonnet 4.5', sc['observed_sse_5'], BLUE, 's'),
         ('Fitted policy, rational attacker (theory)', sc['fitted_rational'], G2, 'o'),
         ('Fitted policy observed, Claude Sonnet 4.5', R['models'][MODELS[0]]['policies']['fitted_response']['valid_only_mean'], BLUE, 'D'),
         ('Fitted policy observed, GPT-5-mini', R['models'][MODELS[1]]['policies']['fitted_response']['valid_only_mean'], ORANGE, 'D'),
         ('SSE, defender-favorable ties (theory)', sc['strong'], INK, 'o')]
fig, ax = plt.subplots(figsize=(8, 3.9))
for i, (lab, v, col, mk) in enumerate(items):
    yv = len(items) - 1 - i
    ax.plot([0.15, v], [yv, yv], color=GRID, lw=1.5, zorder=1)
    ax.plot(v, yv, mk, ms=9, color=col, mec='white', mew=1.3, zorder=3)
    ax.text(v + 0.012, yv, f'{v:.3f}', va='center', fontsize=10)
ax.set_yticks(range(len(items))); ax.set_yticklabels([it[0] for it in items][::-1], fontsize=10)
ax.set_xlim(0.15, 0.74); ax.set_xlabel('Mean normalized defender payoff, 20 held-out games')
ax.grid(axis='y', visible=False)
save(fig, 'fig4_tie_mechanism')

# 5. Epsilon-margin SSE frontier (offline, rational attacker).
fr = S['eps_sse_frontier']
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.plot([r['eps'] for r in fr], [r['mean_value'] for r in fr], color=VIOLET, lw=2, marker='o', ms=6, label='Best commitment with BR margin ≥ ε (theory)')
med = S['best_response_margin']['fitted_response']['median']
ax.plot(med, sc['fitted_rational'], 'D', ms=9, color=BLUE, mec='white', label=f'Fitted QR(λ=50) policy (median margin {med:.3f})')
ax.axhline(sc['uniform_among_ties'], color=ORANGE, ls=':', lw=1.3, label='Executed SSE, uniform over ties')
ax.set_xlabel('Required attacker best-response margin ε (normalized payoff)')
ax.set_ylabel('Mean defender payoff'); ax.set_ylim(0.4, 0.7)
ax.legend(fontsize=9.5, loc='lower left')
save(fig, 'fig5_eps_frontier')

# 6. Calibration likelihood profile (censoring at lambda=50).
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for m, col in zip(MODELS, [BLUE, ORANGE]):
    pr = [p for p in S['calibration_profile'][m] if p['lambda'] > 0]
    ax.plot([p['lambda'] for p in pr], [p['nll'] for p in pr], color=col, lw=2, marker='o', ms=5, label=LABEL[m])
ax.axvspan(50, 1000, color=GRID, alpha=0.6, zorder=0)
ax.axvline(50, color=INK, ls='--', lw=1.2); ax.text(55, 380, 'outside pre-specified\nbound [0, 50]', fontsize=9.5)
ax.set_xscale('log'); ax.set_xlabel('Quantal-response sensitivity λ (log scale)')
ax.set_ylabel('Calibration negative log-likelihood'); ax.legend(fontsize=10)
save(fig, 'fig6_lambda_profile')

# 7. Worked example: study-039 attacker and defender utilities under both policies.
man = json.loads((ROOT / 'evaluation' / 'manifest.json').read_text())
ex = {}
for t in man['trials']:
    if t['game_id'] == 'study-039' and t['policy'] in ('sse', 'fitted_response'):
        ex[t['policy']] = (Game(**t['game']), np.array(t['coverage']))
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
for ax, (k, title, col) in zip(axes, [('sse', 'SSE commitment', ORANGE), ('fitted_response', 'Fitted-response commitment', BLUE)]):
    g, c = ex[k]; d, a = g.utilities(c); x = np.arange(5)
    ax.bar(x - 0.2, a, 0.38, color=col, label='Attacker expected payoff', zorder=2)
    ax.bar(x + 0.2, d, 0.38, color=G1, label='Defender payoff if attacked', zorder=2)
    for i in x:
        ax.text(i, -0.12, f'{c[i]:.2f}', ha='center', fontsize=10, color=INK2)
    ax.set_title(title, fontsize=12); ax.set_xticks(x); ax.set_xticklabels([f'T{i}' for i in x])
    ax.set_ylim(-0.17, 0.92); ax.grid(axis='x', visible=False); ax.axhline(0, color=INK2, lw=0.8)
axes[0].text(2, 0.85, 'all five targets tie for the attacker', ha='center', fontsize=9.5)
axes[1].text(2, 0.85, 'T2 is the unique best response', ha='center', fontsize=9.5)
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
fig.legend([(Patch(color=ORANGE), Patch(color=BLUE)), Patch(color=G1)], ['Attacker expected payoff', 'Defender payoff if attacked'],
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)}, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.12), fontsize=10, handlelength=2.6)
fig.text(0.5, -0.07, 'Numbers under the bars: protection probability c of each target.  Held-out game study-039.', ha='center', fontsize=9.5, color=INK2)
save(fig, 'fig7_worked_example')

(FIG / 'figure_stats.json').write_text(json.dumps({'per_game_counts': pos}, indent=1))
print(json.dumps(pos, indent=1))

# 8. Follow-up (2026-11-21): margin-constrained SSE, same-session control.
FM = A / 'followup_margin_results.json'
if FM.exists():
    F = json.loads(FM.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), sharey=True)
    arms = [('sse_concurrent', 'SSE', ORANGE), ('eps_0.01', '0.01', VIOLET),
            ('eps_0.03', '0.03', VIOLET), ('eps_0.06', '0.06', VIOLET)]
    for ax, model in zip(axes, MODELS):
        v = F['models'][model]['arms']; x = np.arange(len(arms) + 1)
        for i, (k, lab, col) in enumerate(arms):
            val = v[k]['valid_only_mean']
            ax.bar(i, val, 0.62, color=col, zorder=2)
            ax.plot([i - 0.31, i + 0.31], [v[k]['rational_value_mean']] * 2, color=INK, lw=1.6, zorder=3)
        fv = R['models'][model]['policies']['fitted_response']['valid_only_mean']
        ax.bar(len(arms), fv, 0.62, color=BLUE, zorder=2); pass
        ax.set_xticks(x); ax.set_xticklabels([a[1] for a in arms] + ['Fitted'], fontsize=10)
        ax.set_title(LABEL[model], fontsize=12); ax.set_ylim(0, 0.8); ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Mean defender payoff')
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], color=INK, lw=1.6)], ['Value against a rational attacker'], loc='upper center',
               bbox_to_anchor=(0.5, 1.07), fontsize=10)
    fig.text(0.5, -0.03, 'Purple: SSE with margin ε. SSE and ε arms: follow-up. Fitted: primary study.', ha='center', fontsize=9.5, color=INK2)
    save(fig, 'fig8_margin_followup')
