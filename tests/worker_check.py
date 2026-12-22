"""Integration checks for hosts that permit PyTorch worker shared memory."""

import pytest
import torch
from scipy import sparse

from .synthetic import cells, small_model


@pytest.mark.parametrize("preload", [False, True])
def test_one_worker_reproduces_in_process_fit(preload):
    def run(workers):
        a = cells()
        if not preload:
            a.X = sparse.csr_matrix(a.X)
        model = small_model(a, num_workers=workers, preload_dense=preload, n_epochs=1)
        model.fit_transform(save_model=False)
        assert model.loader[0][0].num_workers == workers
        return model.model.state_dict(), a.obsm["Concord"], torch.get_rng_state()

    torch.testing.assert_close(run(1), run(0), rtol=0, atol=0)
