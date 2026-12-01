# Budgeted Protection Against LLM Attackers

Code, frozen study files and sanitized response logs for the CSCE 631 (Fall 2026) course project
by Ashish Molakalapalli, Texas A&M University. The final report (submitted separately on Canvas) is the
main description of the study; this file explains how to reproduce it.

**Question.** In five-target, two-resource Stackelberg security games, does a defender policy fitted
to an LLM attacker's choices (Claude Sonnet 4.5, GPT-5-mini) beat a strong Stackelberg equilibrium
(SSE) policy on held-out games?

**Answer in one line.** Yes, by about +0.15 normalized defender payoff for both models, because SSE
leaves the attacker exactly indifferent among 4 or 5 targets and the LLMs break those ties at random.
A follow-up shows a 0.01 best-response margin recovers 99% of SSE's ideal value.

## Quick reproduction (offline, about 1 minute, no API access)

```bash
python -m pip install -r requirements.txt     # numpy, scipy, matplotlib
python reproduce_from_release.py              # recomputes the main numbers; expect "42/42 checks passed"
python make_figures.py                        # regenerates figures/ from analysis/
python -m unittest test_security_game         # solver, scoring and statistics tests
```

`reproduce_from_release.py` rebuilds, from the frozen manifests and `logs_sanitized/`, the calibration
fit (lambda censored at 50), Table 1, the primary fitted-minus-SSE gains and 95% intervals, the SSE
tie counts, and the follow-up contrasts, and checks each against the saved files in `analysis/`.

The pipeline scripts and their tests (`test_margin.py`, `analyze_*.py`, `prepare_*.py`) verify SHA-256 locks
that include the original event logs, so they need those logs (see below).

`supplementary_analysis.py` (tie audit, rounding check, epsilon-SSE frontier, calibration likelihood
profile, QR predictions) reads the original event logs, which are not included (see below). Its
outputs are included in `analysis/supplementary/`.

## Version used for the reported results

The reported results correspond to this release. It is identified in the report's Appendix A by its
repository commit. Study environment (recorded in
`environment_versions.json`): CPython 3.11.9 on Windows (build 10.0.26200), NumPy 2.4.3, SciPy 1.16.3,
openai 3.14.0, httpx 0.28.1, httpx2 2.13.1, Matplotlib 3.10.8. The offline reproduction also passes with
Python 3.13, NumPy 2.5.3 and SciPy 1.18.1.

## What is in this release

| Path | Contents |
|---|---|
| `security_game.py` | Game model, SSE (multiple LPs), quantal response, fitted defense, scoring, bootstrap |
| `protocol_v1.json`, `protocol_lock.json`, `protocol_amendment_*.json` | Pre-specified protocol, hash lock, dated amendments |
| `collection_settings_lock.json` | Frozen prompts and request settings |
| `data/` | Generated calibration and held-out games (seed 6312026) |
| `calibration/`, `evaluation/`, `followup_margin/` | Manifests (every prompt sent), frozen policies, locks, audits, budget ledgers, fitted response models |
| `logs_sanitized/` | One row per API call: model, game, policy, repeat, parsed target, validity, finish reason, tokens, cost, timestamps |
| `analysis/` | Saved analysis outputs used in the report |
| `figures/` | All report figures (PNG and PDF; `figures/slides/` has larger-text versions) |
| `*_client.py`, `prepare_*.py`, `Start-*.ps1` | Collection pipeline (needs TAMU gateway credentials) |
| `pilot/` | Development pilot manifests and summaries |
| `docs/DEVELOPMENT_LOG.md` | Chronological project notes (older status lines describe earlier checkpoints) |

## Study settings at a glance

- Games: 5 targets, 2 resources, integer rewards/losses 1 to 10, payoffs normalized to [0, 1] per player per game.
- Splits: 20 calibration games, 20 disjoint held-out games, separate pilot games.
- Models: `protected.Claude Sonnet 4.5` and `protected.gpt-5-mini` on the TAMU AI gateway; temperature 1; JSON-object mode;
  output caps 16,384 (Sonnet) and 8,192 (GPT-5-mini, low reasoning effort); fresh single-turn context per call.
- Calls: 75 pilot, 600 calibration, 1,600 held-out (Oct 30 to Nov 2, 2026), 640 follow-up (Nov 21, 2026).
- Invalid outputs: strict JSON parse of one integer `target_id`; no repair or retry; scored pessimistically.
- Statistics: 20 games equally weighted; 10,000 game-level bootstrap resamples (seed 631; follow-up 632).
- Seeds: games 6312026; calibration manifest 6311101; held-out manifest 6311201; optimizer 6311200 + game index; follow-up order 6311301.

## Re-collecting responses (optional, needs credentials)

The PowerShell launchers run on Windows with Python 3.11 and the course's PA2 package folder on `PYTHONPATH`.
Each stage freezes its inputs with SHA-256 locks and refuses to run if a locked file changed. Collection is
resumable from the logs and never repeats a completed call. The follow-up uses
`Start-MarginFollowup.ps1 -Mode Prepare|Run|Lock|Analyze`; `margin_api_host.py` sends requests to
`https://chat-api.tamu.ai/api` with a personal API key, because the browser host stopped accepting scripted
requests in mid-November 2026.

## Reproducibility limits

- Everything offline (solvers, policies, scoring, statistics, figures) is deterministic given the seeds.
- New API calls will not reproduce the logged responses exactly: models were sampled at temperature 1, and the
  hosted model routes can change over time. The logged responses can always be re-scored exactly.
- Excluded on purpose: credentials, and the original event logs, whose raw responses include the gateway's
  embedded model reasoning for many Sonnet calls. `logs_sanitized/SANITIZED_LOGS.json` records the SHA-256 of
  each original log; the originals are available from the author on request.
- Costs are local estimates at configured per-token rates, not gateway invoices.
