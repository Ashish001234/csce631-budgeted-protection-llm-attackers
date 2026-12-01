# Budgeted Protection Against LLM Attackers

CSCE 631-D course project, Ashish Molakalapalli. Status: simulator and baselines validated; a 24-call development LLM pilot is complete. No calibration or held-out evaluation yet.

## Reproduce the current checkpoint

Use Python 3.11+ with NumPy and SciPy (`requirements.txt`). From this directory:

```powershell
python run_validation.py
```

This locks the local protocol hash, creates deterministic calibration/held-out files, runs the meaningful solver/simulator tests, and evaluates four policies against scripted attackers on a **separate development set only**. Results are in `results/validation_summary.json`, `results/development_policies.csv`, and `results/tests.txt`. Rerunning is deterministic. It never makes an API call. The local hash snapshot is an audit aid, not an independently timestamped public preregistration.

## Design

Five targets, exactly two protected per round, one attacker choice. The defender publishes coverage probabilities; the attacker chooses without seeing the sampled protected subset. The simulator then samples an exact-size subset. Payoffs depend only on the attacked target and its protection status. Marginals satisfy 0 <= c_i <= 1 and sum(c)=2. We explicitly decompose coverage into a feasible mixture over the ten protected subsets.

`security_game.py` provides the game generator, separate player normalization, exact SSE via best-response LP enumeration, uniform and loss-weighted policies, approximate fitted-response defense, bounded maximum-likelihood fitting, strict output parsing, invalid-response utility bounds, paired game bootstrap, and interpretation rules.

The fitted-defense optimizer is nonconvex; multistart search is **not a global optimality certificate**. SSE is always included as a candidate under the fitted objective. This guarantees only that the approximate candidate is no worse under that fitted model, not against the actual LLM or a misspecified opponent. Strong SSE uses favorable ties. The adverse-tie comparison exposes sensitivity to that convention.

## Professor feedback / locked expectations

`protocol_v1.json` specifies the hypothesis, +0.05 normalized payoff threshold, null/harmful result handling, split, data generation, fitting and optimization, invalid-response rules and budget. `protocol_lock.json` records its SHA-256 before any project LLM collection. Do not silently change it; add a versioned amendment with a date, rationale, and disclosure of which data have already been seen.

The hypothesis is evaluated **per model** with 95% intervals, not as a familywise 95% claim across models. An interval spanning zero is inconclusive, not proof of no effect. A meaningful-benefit claim requires the pessimistic invalid-response analysis to clear +0.05. Normalization uses possible game outcomes, never observed minima/maxima or policy-specific scaling.

## Remaining work and blockers

1. Confirm two gateway model identifiers and supported settings, current pricing, access and shared daily quota. Existing PA settings are not automatically assumed valid for this project.
2. The development-only API client is implemented and tested. Gateway access and both pilot model routes were verified on October 30. Full calibration/held-out collection is deliberately not enabled yet.
3. Pilot on development games. Lock prompts, models and settings before calibration; distinguish transport failures from invalid model output.
4. Collect 600 calibration calls. Fit one lambda per model and lock resulting policy files before accessing held-out responses.
5. Collect 1600 held-out calls, report per-game paired results and failure bounds, and preserve negative findings. No held-out policy evaluation has occurred in this checkpoint.
6. Finish the progress report by November 6, recorded 12–15 minute presentation and slide PDF by November 30, final report by December 3 (all 11:59 p.m. CST).

The progress-report draft describes only verified work. The two questions for the instructor concern the practical threshold and whether adverse tie-breaking should be a sensitivity check or a second primary comparison.

## Development pilot

The launcher reuses PA2's installed packages and Windows-encrypted credentials. No credentials are copied into project artifacts. Refresh an expired cookie locally, never in chat:

```powershell
& './project/Start-Pilot.ps1' -RefreshCookie -SaveCredentialsOnly
& './project/Start-Pilot.ps1' -Mode Health
& './project/Start-Pilot.ps1' -Mode Run -ContinueInvalid -RemainingBudget 2.00
```

Run these commands from the course-material directory. Preparation without credentials: `-Mode Prepare`. The configuration prepares 24 calls (two development games, three coverage policies, two repeats, two model families). It uses the PA2 Sonnet route and a second GPT route, subject to gateway availability. The final version-4 prompts and requested model settings are frozen in `collection_settings_lock.json` after a passing 24-call confirmation. Earlier pilot versions remain development records.

The **$2.00 maximum daily local allowance** (launcher default $0.75) is shared across this project's pilot configurations. It is not a live gateway balance; reduce it if the shared course quota is lower. Rates are explicitly estimated. Cost reservations include the maximum configured output and remain reserved when usage is missing. In particular, Sonnet's 16,384-token cap is required by the PA2 thinking-mode setup. A missing usage field may stop collection after only a few calls. No automatic retries, no semantic repair, and no silent replay after a crash are performed. Stop reasons, raw gateway content and separately parsed final answers, backend model IDs, usage, timing, and validity are recorded.

`pilot/latest.json` locates the current run. Each run has `manifest.json`, `health.json`, and `summary.json`; paid attempts add `events.jsonl`. `pilot/budget.json` is the shared local ledger. A single collection lock prevents concurrent runs. Do not remove a lock until confirming the process is no longer active. A corrupt event log fails closed.

Client tests: `python -m unittest discover -s project -p test_collection_client.py -v` from the course-material directory (use the PA2 package directory on `PYTHONPATH`). Eight tests cover deterministic development-only requests, cost reservation/resumption, unknown usage, partial logs, stream parsing, and explicit gateway-envelope handling. The complete suite has 24 tests.

### Pilot transport amendment

The first three requests are retained under `pilot/15c52e80f470`. The Sonnet gateway placed a complete `<think>...</think>` block before final JSON in the content field. The strict raw parser rejected it. `protocol_amendment_2026-10-30_transport.json` documents separating that single explicit envelope before strict final-answer parsing. Raw responses and raw-parser validity remain stored. Do not display or summarize embedded reasoning in result reports; use final-answer diagnostics. Malformed envelopes, Markdown fences and other extra text remain invalid. The amended pilot has a separate manifest and shares the original cost ledger. `-ContinueInvalid` permits finishing the planned development sample while retaining invalid responses, without repairing or replaying them; transport failures still stop collection.

Run `python project/analyze_pilot.py` from the workspace to regenerate descriptive diagnostics. These are development observations, not calibration estimates or held-out hypothesis tests.

## References

Conitzer and Sandholm (EC 2006), *Computing the Optimal Strategy to Commit To*.
Yang et al. (IJCAI 2011), *Improving Resource Allocation Strategy Against Human Adversaries in Security Games*.

## October 30 pilot outcome

The amended pilot `542ccf926ad3` completed 24 calls: GPT-5-mini 10/12 valid (2 output-token-limit failures), Sonnet 4.5 5/12 valid (7 Markdown fences after envelope separation). All 15 valid answers were best responses on two development games; do not generalize from this validity-conditioned sample. The prior 3 diagnostic calls remain in `15c52e80f470`. Total configured-rate cost estimate: $0.430923 across 27 calls, not a gateway invoice. Next: a separately documented development-only check of output formatting and token limits before calibration. Main-study settings remain unlocked.

## Confirmation pilot plan

`confirmation_plan.json` records the gate before confirmation responses were collected: 24/24 complete, valid answers, known usage, and no transport failures. Configuration version 3 uses fresh development seed 6311031, requests JSON-object mode for both models, strengthens the final-answer format instruction, and raises GPT-5-mini to 8192 output tokens. Sonnet remains at 16384. Parsing, no-retry rules, scientific hypothesis, and study splits are unchanged. Settings are not frozen unless the gate passes. A passing pilot is operational evidence, not a guarantee of future validity or payoff gains.

## Confirmation status

The first confirmation completed 24 calls with 22 valid answers (11/12 each model): one GPT length failure at 8192 tokens and one Sonnet extra-text failure. It did not pass the freeze gate. Version 4 adds a format reminder alongside the game data and requests low reasoning effort for GPT. Its separate manifest `pilot/0682ebc0e47c` initially paused at 13/24 valid responses under the $1.50 cap. After the user authorized $2, the same manifest resumed without repeating requests and finished 24/24 valid (12/12 per model). All token usage is known, with no unfinished attempts or transport failures. Final confirmation cost estimate: $0.254172; total across all 75 development calls: $1.351557. The collection settings are now frozen in `collection_settings_lock.json`. The original manifest retains its historical $1.50 config value; `pilot/budget_amendment_2usd.json` records the separate runtime-cap amendment. `assess_confirmation.py` checks completion, validity, usage, and configuration consistency before writing a collection-settings lock. PA2 used a separate $10 rolling 24-hour local allowance, not a verified live account balance.

## Frozen collection settings (October 30)

Both routes request JSON-object responses at temperature 1, using the same strict JSON parser after single complete leading thinking-envelope separation. Sonnet 4.5 uses a 16384-token output cap. GPT-5-mini uses an 8192-token cap and requested low reasoning effort. The exact system prompt and user-message construction are retained in the locked manifest and source hashes. Every freeze check passed. The confirmation covers two fresh development games, three policies, and two repeats per model; it is not evidence of guaranteed future validity or of fitted-defense efficacy. No calibration or held-out calls have been made. Prices remain configured estimates. Next: implement calibration collection using the frozen requests, verify budget feasibility, fit response models on calibration only, then freeze fitted policies before held-out evaluation.

## Calibration collection

`calibration_client.py` verifies the frozen source hashes and calibration-data hash, then prepares 600 requests using the locked message format. Calibration uses uniform, loss-weighted, and one seeded-random coverage per game, shared across models and repeats. Repetition blocks are shuffled; up to four independent requests run concurrently. Frozen request parameters and parsing remain unchanged. `calibration/runtime.json` records implementation hashes and operational decisions.

Run from the course-material folder: `& ./project/Start-Calibration.ps1 -Mode Run -RemainingBudget 10`. Preparation and fitting without API access use `-Mode Prepare` and `-Mode Fit`. The user-authorized project cap is $10 over a trailing 24 hours, including pilot spending; the $10 shared local check also includes the PA2 ledger. The launcher retains a conservative $5 default unless explicitly passed `-RemainingBudget 10`. The budget-only amendment is recorded in `calibration/budget_amendment_10usd.json`. This is conservative local accounting at estimated rates, not a query of the account balance. The original pilot code is retained under its frozen hash. The calibration launcher uses the new rolling guard.

Each paid attempt is logged before dispatch. Unknown costs retain their maximum reservation, and incomplete attempts are not replayed. Invalid model answers are retained without repair or retry. Transport failure stops new dispatch and lets already-running calls finish. Budget stops preserve the manifest for resumption. Held-out data is not read by the calibration client.

`calibration/response_models_provisional.json` contains partial-data fits when the 600-call collection is incomplete; it must not be treated as a final model lock. Once complete, fitting writes `calibration/response_models.json`. Lambda is bounded to [0,50], using valid choices only, with invalid counts reported separately. A fit at 50 is flagged as censored. The 28-test suite includes calibration balance, split isolation, shared/project caps, and conservative treatment of ambiguous usage.

### October 30 calibration checkpoint

Collection stopped on the rolling budget guard at 300/600 planned calls. Sonnet: 153 completed, 152 valid, 1 Markdown-format failure. GPT-5-mini: 147 completed, all valid. All 60 game/coverage cells per model are represented. There are no unfinished requests, transport failures, or unknown usage reservations. Estimated calibration cost is $3.421689; project total including all pilots is $4.773246. The remaining 300 requests are preserved for a later budget window. Resume with the same command and manifest; do not shrink the planned sample to match the partial data.

Both provisional lambda fits reach the pre-specified upper bound 50 and are flagged as censored. Independent likelihood/gradient checks are saved in `calibration/fit_diagnostics.json`. These calibration observations do not establish a fitted-defense payoff gain. Final response models and fitted policies have not been locked. Held-out collection remains unstarted.

### Final calibration completed October 30

After the user-authorized budget amendment, all remaining 300 calls completed. The final dataset contains 600 unique paid attempts, with exactly five repetitions in each of 60 game/coverage cells per model. Sonnet: 299/300 valid, one retained Markdown-format failure; GPT-5-mini: 300/300 valid. No transport failures, unfinished requests, or unknown usage reservations remain. Estimated calibration cost: $6.658500; total including pilots: $8.010057, within the $10 cap. These are configured-rate estimates, not a gateway invoice.

Final response models are saved in `calibration/response_models.json` and hash-locked in `calibration/response_models_lock.json`. Both fitted lambdas reach the pre-specified upper bound 50; they are censored estimates, not precise evidence that the true parameter equals 50. Independent balance, parsing, likelihood, gradient, and budget checks passed (`validate_calibration_fit.py`, `calibration/final_fit_diagnostics.json`). GPT selected a best response in all 300 valid choices; Sonnet did so in 297/299 valid choices. These are calibration-only observations and do not establish a fitted-defense payoff gain. Previous provisional files are preserved as historical checkpoints.

Next: compute and freeze the defender policy files using the locked response models, then conduct the separately budgeted held-out evaluation. No held-out queries have been made.

## Defender policies frozen; held-out evaluation ready

`evaluation/policies.json` contains 160 model/game/policy entries: 20 held-out games, two models, and uniform, loss-weighted, SSE, and fitted-response policies. Both models have the same calibrated lambda, so a common optimizer seed per game produces the same fitted coverage for both models. Each policy includes a verified lottery over exact-size two-target subsets. All 600 optimizer starts succeeded; maximum mixture reconstruction error is 1.11e-15. Approximate fitted optimization still has no global optimality guarantee. SSE strong/adverse tie diagnostics are analytic, not empirical evaluation results.

`evaluation/policy_lock.json` freezes the policies and 1600-request manifest, linked to the completed calibration and settings locks. There are ten requests per model/game/policy cell. Target display order is matched across policies and models within each game/repetition; each request has a fresh context. The full manifest was shuffled in 160-call repetition blocks before any evaluation responses were collected. No held-out API calls have been made. Reading known game payoffs to compute committed policies does not use held-out LLM choices.

Offline readiness: `& ./project/Start-Evaluation.ps1 -Mode Prepare`. To explicitly start/resume collection: `& ./project/Start-Evaluation.ps1 -Mode Run -RemainingBudget 10`. The runner verifies policy and input locks, uses the frozen transport, retains invalid answers, performs no selective retries, and checkpoints at transport/budget stops. It reports completion/validity/cost status without interim payoff analysis. Usage reservations include maximum output tokens and remain reserved if usage is unknown. Evaluation accounting includes pilot, calibration, evaluation, and other PA2 ledger spending over the preceding 24 hours; the window does not reset at midnight.

At preparation, total estimated project spending is $8.010057 with $1.989943 headroom. Calibration-based planning projects $17.756 for all 1600 held-out calls; output lengths can change by policy, so this is not a billing quote. Keep the planned sample intact and collect across rolling-budget windows. Source hashes and the 33-test validation record are in `evaluation/runtime.json`. The existing +0.05 threshold, game-level paired bootstrap, conservative invalid-response bounds, and null/harmful reporting rules remain unchanged.

### Held-out batch 1 checkpoint (October 30, America/Chicago)

The first held-out batch stopped at the budget guard after 132/1600 calls (66 per model). GPT: 66/66 valid; Sonnet: 65/66 valid, one invalid answer retained. No transport failures, unfinished attempts, duplicate trial IDs, or unknown usage remain. Evaluation cost estimate: $1.738785; rolling project total: $9.748842, below $10. The next request cannot fit its full maximum-cost reservation in the remaining $0.251158. No interim payoff analysis was performed.

`evaluation/resume_checkpoint.json` records hashes, the 1468 remaining calls, and the resume command. Resume the same manifest with `& ./project/Start-Evaluation.ps1 -Mode Run -RemainingBudget 10` when rolling-budget headroom becomes available. The collector skips all previously attempted IDs; do not delete event logs or budget files. The checkpoint estimates the earliest time for the next request from local records only, not a gateway quota reset.

### Held-out batch 2 checkpoint (October 31, America/Chicago)

After local cookie refresh, collection resumed without repeating the previous 132 attempts and added 769 calls. The budget guard stopped at 901/1600 total responses: GPT 448/448 valid; Sonnet 449/453 valid, with four invalid responses retained across both batches. There are no duplicate response IDs, unfinished attempts, or unknown usage reservations. Rolling project estimated spend is $9.775161, within the $10 cap. Lifetime evaluation cost across both budget windows is $11.513946; it is not a single-day charge. No interim payoff analysis was performed.

The updated `evaluation/resume_checkpoint.json` records 699 remaining requests and verified event/manifest/policy hashes. `checkpoint_evaluation.py` can regenerate this operational checkpoint after future batches without analyzing payoffs. Local accounting estimates headroom for the next request around November 1 at 9:12 p.m. CT (after the daylight-saving transition), assuming no additional spending. More capacity becomes available gradually; the next request time does not mean the full remaining run can fit immediately. Credentials may require another local refresh.

### Held-out collection complete (November 1, America/Chicago)

The refreshed-cookie run added the final 699 calls, completing all 1600 planned requests. Every model/game/policy cell contains exactly 10 responses, with 800 responses per model. GPT: 800/800 valid. Sonnet: 795/800 valid; five invalid responses are retained without semantic repair or selective retries. All 1600 responses ended normally at the transport layer. There are no duplicate attempts, unfinished requests, or unknown usage reservations.

Final rolling estimated spending is $8.800209, below the $10 cap. Lifetime held-out collection cost across budget windows is $20.314155. The completed dataset is hash-locked in `evaluation/collection_lock.json`, with verification results in `evaluation/completion_audit.json` and a zero-remaining checkpoint in `evaluation/resume_checkpoint.json`. No payoff results or hypothesis tests have been computed yet. Next: apply the pre-specified per-model paired game bootstrap, conservative invalid-response bounds, and +0.05 practical-gain threshold. Do not modify frozen policies or parameters after examining outcomes.

## November 2 analysis and progress-report update

The pre-specified held-out analysis is now complete (`analyze_held_out.py`). It verifies the completed collection lock, weights 20 games equally per model, uses 10000 paired game-bootstrap resamples with seed 631, and retains invalid-response payoff bounds. Results and per-game summaries are in `analysis/held_out_results.json` and `analysis/per_game_results.json`. Pessimistic fitted-minus-SSE gain: Sonnet +0.1461, 95% interval [0.0909, 0.2058]; GPT +0.1678, [0.1179, 0.2242]. Both lower bounds clear the pre-specified +0.05 threshold. Three new analysis tests passed in addition to the 33 prior tests.

Interpretation is crucial: the comparator is the SSE commitment executed against the observed LLM, not the ideal defender-favorable tie-breaking payoff. The analytic ideal strong-SSE mean is 0.6691, above observed fitted-defense means. Explanatory tie diagnostics in `analysis/tie_diagnostics.json` show ties for all 20 SSE policies and unique best responses for all 20 fitted policies. These support a tie-breaking interpretation, not a causal proof or a universal claim about bounded rationality. No tuning or new paid calls occurred.

The November 6 progress-report PDF is `output/pdf/csce631_progress_report.pdf`, with editable LaTeX in `project/progress_report/main.tex`. It is two pages, visually checked, free of em dashes, and covers every supplied progress-report rubric category. `project/progress_report/review_checklist.json` records artifact hashes and verification.
