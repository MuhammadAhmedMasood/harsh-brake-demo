"""Checks on the simulated portfolio's frequency model (illustrative data only)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risk import (HARSH_COLS, TRUE_HARSH_RELATIVITY, evaluate,  # noqa: E402
                  fit_frequency_model, simulate_portfolio)

HARSH_TERM = "harsh brakes (per +1 / 100 km)"


@pytest.fixture(scope="module")
def results():
    """Simulate once and fit both pipelines; shared by all tests in this file.

    scope="module" means pytest builds this once, not once per test.
    """
    df = simulate_portfolio(seed=0)
    out = {}
    for name, col in HARSH_COLS.items():
        fit = fit_frequency_model(df, col, seed=0)
        out[name] = {"fit": fit, "eval": evaluate(fit["model"], fit["test"], col)}
    return out


def test_calibrated_relativity_close_to_truth(results):
    rel = results["calibrated"]["fit"]["relativities"].loc[HARSH_TERM, "relativity"]
    assert rel == pytest.approx(TRUE_HARSH_RELATIVITY, rel=0.10)


def test_naive_gini_below_calibrated(results):
    assert results["naive"]["eval"]["gini"] < results["calibrated"]["eval"]["gini"]


@pytest.mark.parametrize("pipeline", ["calibrated", "naive"])
def test_ginis_between_0_and_1(results, pipeline):
    ev = results[pipeline]["eval"]
    assert 0 < ev["gini"] < 1
    assert 0 < ev["oracle_gini"] < 1
