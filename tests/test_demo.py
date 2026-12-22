"""Exercise the packaged example without downloading data."""
import json

import anndata as ad
import numpy as np
import pytest

import concord
from concord.demo import run_demo


def test_generated_example(tmp_path):
    out = tmp_path / "demo"
    report = run_demo(out)
    assert report == json.loads((out / "summary.json").read_text())
    assert report["concord_version"] == concord.__version__
    assert (report["reference_cells"], report["query_cells"]) == (512, 64)
    assert report["embedding_shape"] == [576, 100]
    assert np.isfinite(report["max_reload_error"])
    cells = ad.read_h5ad(out / "cells.h5ad")
    embedding = cells.obsm["Concord"]
    assert embedding.shape == (576, 100) and np.isfinite(embedding).all()
    assert (out / "embedding.png").read_bytes().startswith(b"\x89PNG")
    restored = concord.Concord.load(out / "model", device="cpu", checkpoint_id=report["checkpoint_id"])
    query = cells[cells.obs["split"] == "query"].copy()
    restored.predict_adata(query, output_key="reprojected")
    np.testing.assert_allclose(query.obsm["reprojected"], embedding[512:], rtol=1e-5, atol=1e-6)


def test_does_not_overwrite_results(tmp_path):
    old = tmp_path / "summary.json"
    old.write_text("previous result")
    with pytest.raises(FileExistsError):
        run_demo(tmp_path)
    assert old.read_text() == "previous result"
