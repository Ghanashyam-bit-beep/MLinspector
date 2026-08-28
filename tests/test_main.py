import numpy as np
import pandas as pd

from mlinspector import MLinspector


def _classification_df():
    np.random.seed(0)
    return pd.DataFrame({
        "a": np.random.rand(50),
        "b": np.random.rand(50),
        "target": np.random.choice(["yes", "no"], 50),
    })


def test_evaluate_single_model():
    scout = MLinspector()
    result = scout.evaluate(_classification_df(), "target", model_type="logistic_regression")
    assert "logistic_regression" in result
    assert "accuracy" in result["logistic_regression"]["metrics"]


def test_zoo_names_work_in_evaluate():
    scout = MLinspector()
    names = scout.zoo("classification")
    df = _classification_df()
    for name in names:
        result = scout.evaluate(df, "target", model_type=name)
        assert name in result


def test_recommend_returns_best_model():
    scout = MLinspector()
    result = scout.recommend(_classification_df(), "target")
    assert "best_model" in result
    assert "best_score" in result