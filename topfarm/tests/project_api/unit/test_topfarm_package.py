"""The lazy loader in topfarm/__init__.py, checked in a fresh interpreter: it only matters on first access."""

import os
import subprocess
import sys
from pathlib import Path

CHECKS = """
import sys, topfarm
assert 'openmdao' not in sys.modules, 'import topfarm loaded openmdao'
namespace = {}
exec('from topfarm import *', namespace)
assert set(topfarm.__all__) <= set(namespace)
assert set(topfarm.__all__) <= set(dir(topfarm))  # the names stay bound after first use
for name in ('Problem', 'np', 'copy', 'main'):  # names imported inside topfarm's modules do not leak out
    assert not hasattr(topfarm, name), name
"""


def test_import_topfarm_is_light_and_gives_the_api_on_first_use():
    env = {k: v for k, v in os.environ.items() if not k.startswith(('COV_', 'COVERAGE_'))}
    done = subprocess.run([sys.executable, "-c", CHECKS], cwd=Path(__file__).resolve().parents[4],
                          capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr
