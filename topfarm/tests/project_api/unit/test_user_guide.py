"""Every ```python block of docs/project_api/user_guide.md runs, in order and in one namespace, as a reader pasting
the guide top to bottom runs them. Shell lines are fenced as ```python (no-run) and skipped."""

import re
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[4] / "docs" / "project_api" / "user_guide.md"


def test_user_guide_python_blocks_execute_in_order(tmp_path, monkeypatch):
    text = GUIDE.read_text(encoding="utf-8")
    blocks = list(re.finditer(r"^```python\n(.*?)^```$", text, re.S | re.M))
    assert len(blocks) >= 15, "user_guide.md lost most of its runnable examples"
    monkeypatch.chdir(tmp_path)
    namespace = {}
    for block in blocks:
        padding = "\n" * text.count("\n", 0, block.start(1))  # so a traceback shows the guide's line numbers
        exec(compile(padding + block[1], GUIDE.name, "exec"), namespace)
    assert [issue.path for issue in namespace["issues"]] == ["model.wind_turbin"]  # section 3's typo
    assert namespace["result"].cancelled is False  # section 8 ran to completion
    assert namespace["bounded"].result.constraint_violation <= 1e-6  # section 6's epsilon bound holds
