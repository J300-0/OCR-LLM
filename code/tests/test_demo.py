"""The demo opens on the saved results, and every model and group can be shown."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

GROUPS = ["Wrong before, correct now", "Wrong before, declined now", "Correct before, lost now", "Still wrong", "All questions"]


@pytest.mark.skipif(not Path("runs/phase3/claims.csv").exists(), reason="no saved results")
def test_demo_runs():
    at = AppTest.from_file("../demo.py", default_timeout=120).run()
    for model in ("qwen3.5-9b", "llama3.1-8b", "qwen2-7b"):
        at.sidebar.selectbox[0].set_value(model).run()
        for group in GROUPS:
            at.sidebar.radio[0].set_value(group).run()
            assert not at.exception and at.subheader
