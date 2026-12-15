import re
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist


def test_readme_quick_start(tmp_path, monkeypatch):
    readme = Path(__file__).resolve().parents[2] / "README.md"
    text = readme.read_text(encoding="utf-8")
    block = re.search(
        r"^### Quick Start\s+```python\n(.*?)^```$", text, re.MULTILINE | re.DOTALL
    )
    assert block is not None, "Missing Python example under README Quick Start"

    monkeypatch.chdir(tmp_path)
    namespace = {}
    padding = "\n" * text.count("\n", 0, block.start(1))
    exec(compile(padding + block[1], str(readme), "exec"), namespace)  # noqa: S102

    result = namespace["problem"].driver.result
    assert result.success, str(result)

    cost = namespace["cost"]
    initial_cost = np.asarray(namespace["recorder"]["final_cost"][0]).item()
    assert cost < initial_cost
    assert cost == pytest.approx(-3_920_000, abs=1)

    state = namespace["state"]
    positions = np.column_stack((state["x"], state["y"]))
    tolerance = 1e-4
    assert np.all(positions >= -tolerance)
    assert np.all(positions <= 1000 + tolerance)
    assert np.min(pdist(positions)) >= 200 - tolerance
