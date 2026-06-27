from __future__ import annotations

import pytest

from gen_hyper.exceptions import ConfigurationError, InvalidSearchSpaceError
from gen_hyper.xgb_adapter import (
    build_estimator,
    infer_objective,
    normalize_search_space,
    sanitize_params,
    score_predictions,
)


def test_search_space_validation_errors():
    with pytest.raises(InvalidSearchSpaceError):
        normalize_search_space({"bad": {"type": "unknown"}})
    with pytest.raises(InvalidSearchSpaceError):
        normalize_search_space({"bad": {"type": "categorical"}})
    with pytest.raises(InvalidSearchSpaceError):
        normalize_search_space({"bad": {"type": "int"}})
    with pytest.raises(InvalidSearchSpaceError):
        normalize_search_space({"bad": {"type": "float", "min": 1, "max": 0}})
    with pytest.raises(InvalidSearchSpaceError):
        normalize_search_space({"bad": {"type": "float", "min": 0, "max": 1, "scale": "log"}})


def test_score_and_sanitize_paths():
    with pytest.raises(ConfigurationError):
        score_predictions("auc", "classification", [0, 1], [0, 1])
    with pytest.raises(ConfigurationError):
        score_predictions("logloss", "classification", [0, 1], [0, 1])
    with pytest.raises(ConfigurationError):
        score_predictions("bogus", "regression", [1.0], [1.0])

    sanitized = sanitize_params(
        {
            "tree_method": "exact",
            "grow_policy": "lossguide",
            "max_leaves": 64,
            "sampling_method": "gradient_based",
            "max_bin": 256,
            "max_cached_hist_node": 1024,
            "colsample_bynode": 0.7,
            "device": "cuda",
        },
        device="cpu",
        use_gpu=False,
    )
    assert sanitized["device"] == "cpu"
    assert sanitized["grow_policy"] == "depthwise"
    assert "colsample_bynode" not in sanitized
    assert "sampling_method" not in sanitized


def test_objective_override_and_estimator_build():
    assert infer_objective("classification", "multi:softprob") == "multi:softprob"
    assert infer_objective("regression", None) == "reg:squarederror"
    clf = build_estimator(
        task="classification",
        params={"n_estimators": 1, "tree_method": "hist"},
        objective=None,
        n_jobs=1,
        device="cpu",
        verbosity=0,
        validate_parameters=True,
        random_state=0,
        use_gpu=False,
        gpu_id=None,
    )
    assert clf.get_params()["objective"] == "binary:logistic"
