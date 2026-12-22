"""Check both the complete API and the smaller dependency set of the learning modules."""

import subprocess
import sys

import pytest
import concord


def test_learning_modules_without_scanpy():
    snippet = """
import sys
from pathlib import Path
for name in ('scanpy', 'anndata', 'seaborn', 'plotly', 'faiss', 'gseapy'):
    sys.modules[name] = None

import concord as cc
assert Path(cc.__file__).resolve() == Path(sys.argv[1]).resolve()
assert 'concord.concord' not in sys.modules
assert 'Concord' in dir(cc) and 'ml' in dir(cc)
from concord.model.augment import MaskNonZerosAugment, FeatureDropAugment
from concord.model.model import ConcordModel
from concord.model.sampler import ConcordSampler
from concord.model.trainer import Trainer
from concord.model.compact import CompactBatch, CompactMask
from concord.ml import Trainer as ShortTrainer
assert cc.model.ConcordModel is cc.ml.ConcordModel is ConcordModel
assert cc.model.ConcordSampler is cc.ml.ConcordSampler is ConcordSampler
assert cc.model.Trainer is cc.ml.Trainer is ShortTrainer is Trainer
assert 'DataLoaderManager' in dir(cc.model)
assert 'concord.model.dataloader' not in sys.modules
assert 'concord.utils' not in sys.modules and 'concord.plotting' not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", snippet, concord.__file__], check=True, timeout=90)


@pytest.mark.parametrize(
    "short,long,member",
    [
        ("ml", "model", "ConcordModel"),
        ("ml", "model", "DataLoaderManager"),
        ("ml", "model", "ChunkLoader"),
        ("ml", "model", "AnnDataset"),
        ("ml", "model", "Neighborhood"),
        ("pl", "plotting", "plot_embedding"),
        ("ul", "utils", "list_adata_files"),
        ("sm", "simulation", "Simulation"),
        ("bm", "benchmarking", "MemoryProfiler"),
    ],
)
def test_short_and_long_names(short, long, member):
    short_module, module = getattr(concord, short), getattr(concord, long)
    assert member in dir(short_module) and member in dir(module)
    assert getattr(short_module, member) is getattr(module, member)


def test_public_exports_and_unknown_names():
    from concord.concord import Concord

    for module in (concord, concord.model, concord.ml):
        with pytest.raises(AttributeError, match="does_not_exist"):
            getattr(module, "does_not_exist")
        exported = {}
        exec(f"from {module.__name__} import *", exported)
        assert all(exported[name] is getattr(module, name) for name in module.__all__)
    assert concord.Concord is Concord
    assert concord.model.Trainer is concord.ml.Trainer
    assert concord.model.logger is concord.ml.logger is concord.logger
