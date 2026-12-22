"""Check the plotting entry points used alongside feature selection."""
import warnings

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from concord import pl, ul


@pytest.fixture
def cells():
    rng = np.random.default_rng(15)
    a = ad.AnnData(rng.poisson(rng.uniform(0.2, 8, 256), (256, 256)).astype("float32"))
    a.obs["batch"] = ["one"] + ["rest"] * 255
    a.obs["cluster"] = pd.Categorical(np.arange(256) % 3)
    a.obsm["coords"] = rng.normal(size=(256, 3))
    yield a
    plt.close("all")


def test_embedding_keeps_fallback_warning_visible(cells):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pl.plot_embedding(cells, basis="coords", color_by=["batch"], show=False)
        genes = ul.select_features(cells, 80, batch_key="batch")
    assert sum("Retrying once" in str(w.message) for w in caught) == 1
    assert genes == ul.select_features(cells, 80)


def test_single_key_and_integer_categories(cells):
    original = cells.obs["cluster"].copy()
    pl.plot_embedding(cells, "coords", color_by="cluster", show=False)
    assert len(plt.gcf().axes) == 1
    pd.testing.assert_series_equal(cells.obs["cluster"], original)


def test_matplotlib_3d_uses_public_size_and_defaults(cells, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    fig, ax = pl.plot_embedding_3d(cells, "coords", "batch", engine="matplotlib")
    assert fig.canvas.get_width_height() == (800, 600)
    assert ax.figure is fig
    np.testing.assert_allclose(ax.get_xlim(), np.percentile(cells.obsm["coords"][:, 0], [0, 100]))


def test_plotly_camera_radius_defaults_when_angles_supplied(cells, monkeypatch):
    import plotly.graph_objects as go

    monkeypatch.setattr(go.Figure, "show", lambda self: None)
    fig, = pl.plot_embedding_3d(cells, "coords", "batch", view_azim=0, view_elev=0)
    assert fig.layout.scene.camera.eye.x == pytest.approx(1.25)
