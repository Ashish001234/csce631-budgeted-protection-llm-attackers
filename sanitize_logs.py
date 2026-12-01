"""Write shareable trial-level response tables (added 2026-12-01). No API calls.

The original event logs keep each raw model response, and 1,420 of them contain the
gateway's embedded reasoning text. These CSVs keep everything needed for analysis
(trial id, model, game, policy, repeat, parsed target, validity, finish reason,
token usage, estimated cost, timestamps) and drop raw_response. The SHA-256 of each
original log is recorded so the CSVs can be traced to the locked files.
Uses only the Python standard library.
"""
import ast
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = [('calibration', 'calibration'), ('evaluation', 'held_out'), ('followup_margin', 'followup_margin')]
FIELDS = ['trial_id', 'stage', 'model', 'game_id', 'policy', 'repeat', 'valid', 'target_id', 'finish_reason', 'status',
          'thinking_envelope_removed', 'prompt_tokens', 'completion_tokens', 'estimated_cost_usd', 'latency_seconds',
          'started_at', 'finished_at']


def usage(value):
    if isinstance(value, dict):
        return value
    try:
        return ast.literal_eval(value) if value else {}
    except (ValueError, SyntaxError):
        return {}


def main(out_dir=None):
    out = Path(out_dir) if out_dir else ROOT / 'logs_sanitized'
    out.mkdir(parents=True, exist_ok=True)
    record = {}
    for folder, stage in STAGES:
        manifest = json.loads((ROOT / folder / 'manifest.json').read_text())
        trials = {t['trial_id']: t for t in manifest['trials']}
        rows = []
        for line in open(ROOT / folder / 'events.jsonl', encoding='utf-8'):
            e = json.loads(line)
            if e['event'] != 'response':
                continue
            r = e['response']; t = trials[r['trial_id']]; u = usage(r.get('usage'))
            rows.append({'trial_id': r['trial_id'], 'stage': stage, 'model': t['model']['id'], 'game_id': t['game_id'],
                         'policy': t['policy'], 'repeat': t.get('repeat', ''), 'valid': bool(r['valid']),
                         'target_id': r['target_id'] if r['valid'] else '', 'finish_reason': r.get('finish_reason'),
                         'status': r.get('status'), 'thinking_envelope_removed': r.get('thinking_envelope_removed'),
                         'prompt_tokens': u.get('prompt_tokens', ''), 'completion_tokens': u.get('completion_tokens', ''),
                         'estimated_cost_usd': r.get('estimated_cost_usd'), 'latency_seconds': r.get('latency_seconds'),
                         'started_at': r.get('started_at'), 'finished_at': r.get('finished_at')})
        path = out / f'{stage}_responses.csv'
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
        record[path.name] = {'rows': len(rows), 'source_events_sha256': hashlib.sha256((ROOT / folder / 'events.jsonl').read_bytes()).hexdigest(),
                             'csv_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    record['note'] = 'raw_response removed (it contains embedded model reasoning for many Sonnet calls). Original event logs are locked locally and available on request.'
    (out / 'SANITIZED_LOGS.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
