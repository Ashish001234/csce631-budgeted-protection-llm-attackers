"""Follow-up (2026-11-21): resumable margin-SSE collection. No interim payoff analysis.

Modes: prepare (offline readiness), run (API calls), lock (freeze the completed collection).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
import calibration_client as cc
from prepare_evaluation import verify_inputs

ROOT = cc.ROOT
OUT = ROOT / 'followup_margin'
PLANNED = 640


def load_manifest():
    verify_inputs()
    lock = json.loads((OUT / 'policy_lock.json').read_text()); s = lock['snapshot']
    if cc.client.digest(s) != lock['sha256']:
        raise ValueError('Follow-up policy lock changed')
    for file, key in [('policies.json', 'policies_sha256'), ('manifest.json', 'manifest_sha256'), ('policy_checks.json', 'checks_sha256')]:
        if cc.sha(OUT / file) != s[key]:
            raise ValueError('Frozen follow-up file changed: ' + file)
    if cc.sha(ROOT / 'protocol_amendment_2026-11-21_margin_followup.json') != s['amendment_sha256']:
        raise ValueError('Follow-up amendment changed after freezing')
    for file, value in s['source_sha256'].items():
        if cc.sha(ROOT / file) != value:
            raise ValueError('Frozen follow-up source changed: ' + file)
    m = json.loads((OUT / 'manifest.json').read_text())
    if len(m['trials']) != PLANNED:
        raise ValueError('Unexpected trial count')
    return m


class MarginBudget(cc.RollingBudget):
    """Same 10 USD trailing-24h rule; counts pilot, calibration, evaluation and follow-up spending."""
    def __init__(self, cap=10):
        super().__init__(cap); self.path = OUT / 'budget.json'
        self.rows = json.loads(self.path.read_text()) if self.path.exists() else []

    def totals(self):
        project, other = cc.RollingBudget(self.cap).totals()
        evaluation = ROOT / 'evaluation/budget.json'
        rows = json.loads(evaluation.read_text()) if evaluation.exists() else []
        project += sum(r['reserved_or_estimated_usd'] for r in rows + self.rows if cc.recent(r, 'started_at'))
        return project, other


def records(manifest):
    es = cc.client.read_events(OUT / 'events.jsonl')
    rs = [e['response'] for e in es if e['event'] == 'response']
    ids = [r['trial_id'] for r in rs]; starts = [e['trial_id'] for e in es if e['event'] == 'attempt_started']
    expected = {t['trial_id'] for t in manifest['trials']}
    if len(ids) != len(set(ids)) or len(starts) != len(set(starts)) or not set(ids) <= set(starts) <= expected:
        raise ValueError('Duplicate or unknown follow-up records')
    return es, rs


def status(manifest, reason=None):
    es, rs = records(manifest); lookup = {t['trial_id']: t for t in manifest['trials']}; models = {}
    for r in rs:
        model = lookup[r['trial_id']]['model']['id']
        v = models.setdefault(model, {'completed': 0, 'valid': 0, 'invalid': 0})
        v['completed'] += 1; v['valid'] += int(r['valid']); v['invalid'] += int(not r['valid'])
    b = MarginBudget(); project, other = b.totals()
    result = {'updated_at': cc.client.now(), 'planned': PLANNED, 'completed': len(rs),
              'unfinished_attempts': len(cc.client.completed_ids(es)) - len(rs), 'models': models,
              'followup_lifetime_estimated_or_reserved_usd': sum(r['reserved_or_estimated_usd'] for r in b.rows),
              'rolling_project_estimated_or_reserved_usd': project, 'rolling_other_local_usd': other,
              'available_before_next_reservation_usd': max(0, 10 - project - other),
              'unknown_usage_reservations': sum(not r['usage_known'] for r in b.rows),
              'stop_reason': reason, 'no_interim_payoff_analysis': True}
    cc.client.save(OUT / 'collection_status.json', result); return result


def readiness(manifest):
    result = status(manifest, 'prepared_not_started' if not (OUT / 'events.jsonl').exists() else None)
    ev = json.loads((ROOT / 'evaluation/manifest.json').read_text()); lookup = {t['trial_id']: t for t in ev['trials']}
    rs = [e['response'] for e in cc.client.read_events(ROOT / 'evaluation/events.jsonl') if e['event'] == 'response']
    projection = {}
    for m in manifest['models']:
        sel = [r['estimated_cost_usd'] for r in rs if lookup[r['trial_id']]['model']['id'] == m['id']]
        projection[m['id']] = sum(sel) / len(sel) * PLANNED / len(manifest['models'])
    result.update(projected_full_followup_usd=sum(projection.values()), projection_by_model_usd=projection,
                  projection_note='Planning estimate from the primary held-out mean cost per call at configured rates; not a billing quote.',
                  next_step='Run when ready. A budget stop checkpoints safely; rerun later to resume without repeating completed calls.')
    cc.client.save(OUT / 'readiness.json', result); return result


def run(manifest, cap):
    h = cc.client.health({'models': manifest['models']}); cc.client.save(OUT / 'health.json', h)
    if h['status'] != 'ok':
        return status(manifest, 'health_failure')
    lock = ROOT / 'pilot/collection.lock'; fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    reason = 'completed'
    try:
        b = MarginBudget(cap); es, _ = records(manifest); done = cc.client.completed_ids(es)
        todo = iter(t for t in manifest['trials'] if t['trial_id'] not in done); t = next(todo, None); pending = {}; halt = False
        with ThreadPoolExecutor(max_workers=4) as pool:
            while t is not None or pending:
                while not halt and t is not None and len(pending) < 4:
                    try:
                        i = b.reserve(t)
                    except cc.client.BudgetStop:
                        if not pending:
                            halt = True; reason = 'budget_stop'
                        break
                    cc.client.append(OUT / 'events.jsonl', {'event': 'attempt_started', 'trial_id': t['trial_id'], 'time': cc.client.now()})
                    pending[pool.submit(cc.client.call, t, manifest['timeout_seconds'])] = (t, i); t = next(todo, None)
                if not pending:
                    break
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    trial, i = pending.pop(future); r = future.result()
                    r['estimated_cost_usd'] = b.settle(i, r, trial['model'])
                    cc.client.append(OUT / 'events.jsonl', {'event': 'response', 'trial_id': trial['trial_id'], 'response': r})
                    s = status(manifest)
                    if s['completed'] % 20 == 0 or not r['valid']:
                        print(json.dumps({k: s[k] for k in ['completed', 'planned', 'models', 'rolling_project_estimated_or_reserved_usd']}), flush=True)
                    if not (r['status'] == 'ok' or r['finish_reason'] == 'length'):
                        halt = True; reason = 'transport_stop'
                if halt and not pending:
                    break
    finally:
        lock.unlink(missing_ok=True)
    return status(manifest, reason)


def freeze(manifest):
    es, rs = records(manifest); done = cc.client.completed_ids(es)
    b = MarginBudget()
    audit = {'completed': len(rs), 'unique_attempts': len(done), 'planned': PLANNED,
             'valid': sum(r['valid'] for r in rs), 'invalid': sum(not r['valid'] for r in rs),
             'transport_failures': sum(r['status'] != 'ok' and r.get('finish_reason') != 'length' for r in rs),
             'unfinished_attempts': len(done) - len(rs), 'unknown_usage_reservations': sum(not r['usage_known'] for r in b.rows),
             'no_payoff_analysis_performed': True}
    audit['all_checks_passed'] = (len(rs) == PLANNED and audit['unfinished_attempts'] == 0 and audit['transport_failures'] == 0
                                  and audit['unknown_usage_reservations'] == 0 and not (ROOT / 'pilot/collection.lock').exists())
    cc.client.save(OUT / 'completion_audit.json', audit)
    if not audit['all_checks_passed']:
        return audit
    snapshot = {'created_at': cc.client.now(), 'events_sha256': cc.sha(OUT / 'events.jsonl'), 'manifest_sha256': cc.sha(OUT / 'manifest.json'),
                'policy_lock_sha256': cc.sha(OUT / 'policy_lock.json'), 'budget_sha256': cc.sha(OUT / 'budget.json'),
                'audit_sha256': cc.sha(OUT / 'completion_audit.json'), 'checks': audit,
                'scope': 'Completed follow-up dataset frozen before outcome analysis.'}
    cc.client.save(OUT / 'collection_lock.json', {'snapshot': snapshot, 'sha256': cc.client.digest(snapshot)})
    return audit


def main():
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['prepare', 'run', 'lock'], default='prepare')
    p.add_argument('--allowance', type=float, default=10); a = p.parse_args()
    m = load_manifest()
    result = run(m, a.allowance) if a.mode == 'run' else freeze(m) if a.mode == 'lock' else readiness(m)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
