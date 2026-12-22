"""Shared input for the portable tests and the release comparison."""

import anndata as ad
import numpy as np
import pandas as pd

from concord import Concord


def cells():
    x = np.random.default_rng(73).random((64, 20), dtype=np.float32)
    x[x < 0.6] = 0
    return ad.AnnData(
        x,
        obs=pd.DataFrame(
            {
                "batch": pd.Categorical(["a", "b"] * 32),
                "label": pd.Categorical(["X", "X", "Y", "Y"] * 16),
            },
            index=[f"cell{i}" for i in range(64)],
        ),
        var=pd.DataFrame(index=[f"gene{i}" for i in range(20)]),
    )


def small_model(adata, **options):
    settings = dict(
        device="cpu",
        seed=42,
        domain_key="batch",
        batch_size=8,
        n_epochs=2,
        encoder_dims=[16],
        latent_dim=5,
        preload_dense=True,
        save_dir=None,
    )
    settings.update(options)
    return Concord(adata, **settings)
