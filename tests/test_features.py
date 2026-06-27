from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest

from gen_hyper.exceptions import ConfigurationError
from gen_hyper.features import (
    apply_feature_mask,
    crossover_feature_mask,
    ensure_feature_mask,
    mutate_feature_mask,
    sample_feature_mask,
    selected_feature_names,
)


def test_feature_mask_helpers_work_with_arrays_and_frames():
    rng = random.Random(0)
    mask = sample_feature_mask(5, rng, 0.0)
    assert any(mask)

    repaired = ensure_feature_mask([False, False, False], min_active=1)
    assert any(repaired)

    mutated = mutate_feature_mask([True, False, False], rng, 1.0)
    assert any(mutated)

    left = [True, False, True]
    right = [False, True, False]
    child = crossover_feature_mask(left, right, rng, dominance=1.0)
    assert child == left

    array = np.arange(15).reshape(3, 5)
    subset = apply_feature_mask(array, [True, False, True, False, True])
    assert subset.shape == (3, 3)

    frame = pd.DataFrame(array, columns=["a", "b", "c", "d", "e"])
    frame_subset = apply_feature_mask(
        frame,
        [False, True, False, True, False],
        ["a", "b", "c", "d", "e"],
    )
    assert list(frame_subset.columns) == ["b", "d"]

    assert selected_feature_names([True, False, True], ["x", "y", "z"]) == ["x", "z"]


def test_feature_mask_error_paths():
    with pytest.raises(ConfigurationError):
        ensure_feature_mask([])

    with pytest.raises(ConfigurationError):
        apply_feature_mask(np.array([1, 2, 3]), [True, False, True])

    with pytest.raises(ConfigurationError):
        apply_feature_mask(np.array([[1, 2], [3, 4]]), [False, False])

    assert selected_feature_names([True, False], None) == ["0"]
