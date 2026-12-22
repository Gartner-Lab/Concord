"""Desired behavior. A strict XPASS requires removing the marker with the fix."""

import numpy as np
import pytest

from .synthetic import cells, small_model


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Default verbose mode replays historical sampling"
)
def test_verbose_preserves_seeded_fit():
    a, b = cells(), cells()
    small_model(a).fit_transform(save_model=False)
    small_model(b, verbose=True).fit_transform(save_model=False)
    np.testing.assert_array_equal(a.obsm["Concord"], b.obsm["Concord"])
