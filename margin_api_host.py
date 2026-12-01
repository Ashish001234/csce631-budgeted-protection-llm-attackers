"""Transport wrapper for the margin follow-up (2026-11-21). Hash-locked files are unchanged.

TAMU's browser site (chat.tamu.ai) no longer accepts scripted requests behind its
Cloudflare login. This wrapper sends the same requests to TAMU's API host for
scripts, https://chat-api.tamu.ai/api, authenticated with the personal API key
only (no cookies). Same account, same model routes, same request bodies and
settings; only the host and credential header differ. Then it runs margin_client.
"""
import os
import sys
import collection_client as client

API_HOST = 'https://chat-api.tamu.ai/api'


def clean_key():
    key = os.environ.get('TAMU_API_KEY', '').strip().strip('"').strip("'").strip()
    if not key or any(ch in key for ch in ' \r\n;'):
        raise ValueError('Missing or malformed API key; re-enter it with -ResetApiKey')
    return key


def auth():
    return clean_key(), ''


def health(config):
    import httpx2
    r = {'checked_at': client.now(), 'inference_calls': 0, 'transport': 'api_host', 'host': API_HOST}
    try:
        with httpx2.Client(follow_redirects=False, timeout=30) as session:
            response = session.get(API_HOST + '/models', headers={'Authorization': 'Bearer ' + clean_key()})
            r['http_status'] = response.status_code
            if response.status_code != 200 or 'json' not in response.headers.get('content-type', ''):
                r['status'] = 'authentication_or_gateway_failure'; return r
            advertised = {m.get('id') for m in response.json().get('data', []) if isinstance(m, dict)}
            r['requested_routes'] = {m['id']: m['id'] in advertised for m in config['models']}
            r['status'] = 'ok' if all(r['requested_routes'].values()) else 'missing_model_route'
    except Exception as e:
        r['status'] = 'health_check_error'; r['error_type'] = type(e).__name__
    return r


def install():
    import openai
    original = openai.OpenAI

    class KeyOnlyOpenAI(original):
        def __init__(self, *args, default_headers=None, **kwargs):
            headers = {k: v for k, v in (default_headers or {}).items() if k.lower() != 'cookie'}
            super().__init__(*args, default_headers=headers or None, **kwargs)

    openai.OpenAI = KeyOnlyOpenAI
    client.GATEWAY = API_HOST
    client.auth = auth
    client.health = health


if __name__ == '__main__':
    install()
    import margin_client
    margin_client.main()
