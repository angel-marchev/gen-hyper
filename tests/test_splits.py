from __future__ import annotations

import pytest

from gen_hyper.splits import normalize_split


def test_normalize_split_validates_lengths():
    with pytest.raises(ValueError):
        normalize_split([1, 2], [1], [1], [1])
    with pytest.raises(ValueError):
        normalize_split([1], [1], [1, 2], [1])
