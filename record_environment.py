"""Record the exact software versions of the environment used for the study (added 2026-12-01).

Run with the same Python and PYTHONPATH as the launchers. Writes environment_versions.json.
"""
import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path

packages = {}
for name in ['numpy', 'scipy', 'openai', 'httpx', 'httpx2', 'matplotlib']:
    try:
        packages[name] = md.version(name)
    except md.PackageNotFoundError:
        packages[name] = None
result = {'python': sys.version.split()[0], 'implementation': platform.python_implementation(),
          'platform': platform.platform(), 'packages': packages}
Path(__file__).with_name('environment_versions.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
