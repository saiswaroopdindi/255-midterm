import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


spec = importlib.util.spec_from_file_location(
    "adult_income", Path(__file__).resolve().parents[1] / "scripts" / "adult_income.py"
)
adult = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adult)


def test_locked_score_excludes_profile_overlap_and_claims_once(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    raw = pd.DataFrame({
        **{name: rng.integers(1, 200, 120) for name in adult.NUM},
        **{name: rng.choice(["a", "b"], 120) for name in adult.CAT},
    })
    y = raw["age"].gt(100).astype(int)
    test = raw.iloc[[0, 1, 2]].reset_index(drop=True).copy()
    test.loc[1:, "age"] = [250, 251]
    test_y = pd.Series([1, 0, 1])
    output, model = tmp_path / "evidence", tmp_path / "model.joblib"
    opens = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"synthetic test"

    def fetch(url, timeout):
        assert json.loads((output / "attempt.json").read_text())["state"] == "claimed"
        assert (output / "plan.json").is_file()
        opens.append(url)
        return FakeResponse()

    monkeypatch.setattr(adult, "development_data", lambda path: (raw, y))
    monkeypatch.setattr(adult, "read_adult", lambda *args, **kwargs: (test, test_y))
    monkeypatch.setattr(adult, "urlopen", fetch)

    adult.prepare(tmp_path / "unused", output, model)
    assert opens == []
    adult.score(tmp_path / "unused", output, model)
    result = json.loads((output / "test.json").read_text())
    assert result["official_test_rows"] == 3
    assert result["excluded_profile_overlap_rows"] == 1
    assert result["evaluated_rows"] == 2
    assert result["remaining_development_profile_overlap"] == 0
    assert json.loads((output / "attempt.json").read_text())["state"] == "completed"
    with pytest.raises(RuntimeError, match="Existing test result"):
        adult.score(tmp_path / "unused", output, model)
    (output / "test.json").unlink()
    with pytest.raises(FileExistsError):
        adult.score(tmp_path / "unused", output, model)
    assert len(opens) == 1
