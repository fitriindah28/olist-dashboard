"""Smoke tests. Need the raw data in data/raw (run scripts/download_data.py)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from olist.data import check_raw_files, FACT_PATH, load_fact  # noqa: E402

pytestmark = pytest.mark.skipif(bool(check_raw_files()) and not FACT_PATH.exists(),
                                reason="raw data not downloaded")


@pytest.fixture(scope="module")
def ctx():
    from olist.agent import DataContext
    return DataContext(load_fact())


def test_fact_window(ctx):
    f = ctx.fact
    assert f["month"].min().strftime("%Y-%m") == "2017-01"
    assert f["month"].max().strftime("%Y-%m") == "2018-08"
    assert f["order_id"].nunique() > 90_000


def test_forecast_and_scenario(ctx):
    from olist import forecast as fc
    base = fc.forecast_next_month(ctx.panel, ctx.best_model)
    assert base["forecast"].sum() > 0
    cheaper = fc.apply_scenario(base, ctx.elasticity, freight_ratio_delta_pp=-2)
    assert ctx.elasticity.coef["freight_ratio"] < 0
    assert cheaper["scenario"].sum() > base["forecast"].sum()


def test_backtest_beats_or_matches_naive(ctx):
    s = ctx.scores
    assert s.iloc[0]["WAPE kategori"] <= s.loc["naive", "WAPE kategori"]


def test_rule_based_agent(ctx):
    from olist.agent import rule_based_recommendations
    res = rule_based_recommendations(ctx)
    assert "Keputusan" in res.text and len(res.trace) >= 5


def test_agent_tool_loop_with_fake_client(ctx):
    """The tool-use loop runs tools requested by the model and returns its final text."""
    from olist.agent import run_agent

    class FakeMessages:
        def __init__(self):
            self.calls = 0

        def create(self, **kw):
            self.calls += 1
            if self.calls == 1:
                block = SimpleNamespace(type="tool_use", id="t1", name="simulate_scenario",
                                        input={"freight_ratio_delta_pp": -2})
                return SimpleNamespace(stop_reason="tool_use", content=[block])
            last = kw["messages"][-1]["content"][0]
            assert last["type"] == "tool_result" and "scenario_next_month" in last["content"]
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="OK")])

    res = run_agent(ctx, "test", client=SimpleNamespace(messages=FakeMessages()))
    assert res.text == "OK" and res.trace[0]["tool"] == "simulate_scenario"


def test_numpy_stats_match_statsmodels():
    """Our numpy OLS/ridge give the same numbers as statsmodels / scikit-learn."""
    import numpy as np
    import pandas as pd
    from olist.stats import RidgeReg, ols
    sm = pytest.importorskip("statsmodels.api")
    lm = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    y = X @ [1.0, -2.0, 0.5] + rng.normal(size=300)
    w = rng.uniform(0.5, 2, 300)
    g = rng.integers(0, 12, 300)
    ref = sm.WLS(y, X, weights=w).fit(cov_type="cluster", cov_kwds={"groups": g})
    ours = ols(y, X, weights=w, cov="cluster", groups=g)
    assert np.allclose(ref.params, ours.params) and np.allclose(ref.bse, ours.bse)
    ref = sm.OLS(y, X).fit(cov_type="HC1")
    assert np.allclose(ref.bse, ols(y, X, cov="HC1").bse)
    r1 = lm.Ridge(alpha=10).fit(X, y, sample_weight=w)
    r2 = RidgeReg(alpha=10).fit(X, y, sample_weight=w)
    assert np.allclose(r1.coef_, r2.coef_) and np.isclose(r1.intercept_, r2.intercept_)
