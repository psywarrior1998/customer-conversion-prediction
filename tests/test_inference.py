import ast
import pandas as pd
import numpy as np
from pathlib import Path


def _load_build_features():
    source = Path("app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_features")
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns = {"pd": pd, "np": np}
    exec(compile(mod, "app.py", "exec"), ns)
    return ns["build_features"]


def test_build_features_handles_whale_and_extreme_values():
    build_features = _load_build_features()
    df = pd.DataFrame(
        [
            {"Age": 52, "Income": 180000, "TimeOnSite": 5.0, "PagesPerVisit": 4.0, "WebsiteVisits": 0, "AdSpend": 100.0},
            {"Age": 85, "Income": 0, "TimeOnSite": 1.0, "PagesPerVisit": 2.0, "WebsiteVisits": 5, "AdSpend": 50.0},
        ]
    )
    out = build_features(df)
    assert out["AgeGroup"].isna().sum() == 0
    assert out["IncomeTier"].isna().sum() == 0
    assert list(out["AgeGroup"]) == ["Senior", "Senior"]
    assert list(out["IncomeTier"]) == ["High", "Low"]
    assert list(out["EngagementScore"]) == [20.0, 2.0]
    assert list(out["CostPerVisit"]) == [100.0, 10.0]
