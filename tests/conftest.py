import random

import numpy as np
import pytest
import torch

import concord


@pytest.fixture(scope="session", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def isolate_process_state():
    # Concord seeds global generators and changes the shared logger on construction.
    logger = concord.logger
    level = logger.level
    handlers = {handler: handler.level for handler in logger.handlers}
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cudnn = torch.backends.cudnn
    deterministic, benchmark = cudnn.deterministic, cudnn.benchmark
    with torch.random.fork_rng(devices=[]):
        yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    cudnn.deterministic, cudnn.benchmark = deterministic, benchmark
    logger.setLevel(level)
    for handler in logger.handlers.copy():
        if handler in handlers:
            handler.setLevel(handlers[handler])
        else:
            logger.removeHandler(handler)
            handler.close()
