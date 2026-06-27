from __future__ import annotations

from gen_hyper.xgb_adapter import (
    DEFAULT_XGB_SEARCH_SPACE,
    evaluate_candidate,
    metric_direction,
    normalize_search_space,
    score_predictions,
)


def test_search_space_normalization_includes_expected_keys():
    specs = normalize_search_space(DEFAULT_XGB_SEARCH_SPACE)
    names = {spec.name for spec in specs}
    assert "learning_rate" in names
    assert "max_depth" in names
    assert "feature_mask" not in names


def test_metric_direction_and_scoring():
    assert metric_direction("auc") == "maximize"
    assert metric_direction("rmse") == "minimize"

    score = score_predictions("accuracy", "classification", [0, 1], [0, 1])
    assert score == 1.0


def test_evaluate_candidate_trains_on_train_and_scores_on_test(classification_split, feature_names):
    X_train, X_test, y_train, y_test = classification_split
    genome = {
        "n_estimators": 10,
        "learning_rate": 0.1,
        "max_depth": 3,
        "min_child_weight": 1.0,
        "gamma": 0.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "colsample_bylevel": 1.0,
        "colsample_bynode": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "max_delta_step": 0,
        "tree_method": "hist",
        "grow_policy": "depthwise",
        "max_leaves": 16,
        "max_bin": 256,
        "sampling_method": "uniform",
        "device": "cpu",
        "scale_pos_weight": 1.0,
        "max_cat_to_onehot": 2,
        "max_cat_threshold": 2,
        "num_parallel_tree": 1,
        "max_cached_hist_node": 1024,
        "feature_mask": [True] * len(feature_names),
    }
    result = evaluate_candidate(
        genome,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        task="classification",
        metric="accuracy",
        objective=None,
        n_jobs=1,
        device="cpu",
        verbosity=0,
        validate_parameters=True,
        random_state=42,
        use_gpu=False,
        gpu_id=None,
        feature_names=feature_names,
    )
    assert 0.0 <= result.score <= 1.0
    assert result.fitness == result.score
    assert result.error is None

