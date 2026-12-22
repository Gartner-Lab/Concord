"""Compare preloaded CPU fits from two package roots, using the same Python stack.

Supply directories containing the concord/ package, e.g. a wheel installed
with pip --no-deps --target and the local src directory. Run on macOS or Linux.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def measure(root, seed):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    import torch
    import concord
    from concord import Concord

    if Path(concord.__file__).resolve().parent != root / "concord":
        raise RuntimeError("Unexpected concord import")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x = np.random.default_rng(99).random((4096, 2000), dtype=np.float32)
    x[x < 0.9362] = 0
    data = ad.AnnData(sparse.csc_matrix(x))
    del x
    data.obs["batch"] = pd.Categorical(np.arange(data.n_obs) % 4)
    with TemporaryDirectory() as out:
        start = perf_counter()
        model = Concord(
            data, input_feature=list(data.var_names), domain_key="batch", seed=seed,
            device="cpu", encoder_dims=[1000], latent_dim=300, batch_size=256,
            n_epochs=5, num_workers=0, preload_dense=True, save_dir=out,
        )
        model.fit_transform(output_key="fit", save_model=True)
        seconds = perf_counter() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = rss / (1024**2 if sys.platform == "darwin" else 1024)
        z = data.obsm["fit"]
        if z.shape != (4096, 300) or not np.isfinite(z).all() or model.data_manager.num_workers:
            raise RuntimeError("Unexpected embedding or worker count")
        restored = Concord.load(out, device="cpu")
        restored.predict_adata(data, domain_key="batch")
        np.testing.assert_array_equal(z, data.obsm["Concord_pred"])
        return dict(version=concord.__version__, torch=torch.__version__, seed=seed,
                    seconds=seconds, peak_mib=peak, embedding=sha256(z.tobytes()).hexdigest())


def compare(roots, output):
    pairs = []
    for index, seed in enumerate((0, 42, 73, 17, 96)):
        order = ("baseline", "candidate")
        if index % 2:
            order = order[::-1]
        pair = {}
        for name in order:
            root = roots[name]
            env = dict(os.environ, PYTHONPATH=str(root), PYTHONNOUSERSITE="1",
                       MPLBACKEND="Agg", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
            raw = subprocess.check_output(
                [sys.executable, "-B", __file__, "--worker", str(seed), str(root)],
                text=True, env=env,
            )
            pair[name] = json.loads(raw.strip().splitlines()[-1])
            print(seed, name, pair[name], flush=True)
        if pair["baseline"]["embedding"] != pair["candidate"]["embedding"]:
            raise RuntimeError(f"Embeddings differ at seed {seed}")
        pairs.append(pair)

    result = {"platform": platform.system(), "arch": platform.machine(),
              "python": platform.python_version(), "runs": pairs}
    for metric in ("seconds", "peak_mib"):
        result[metric] = {
            "baseline": median(p["baseline"][metric] for p in pairs),
            "candidate": median(p["candidate"][metric] for p in pairs),
            "reduction_pct": 100 * median(
                1 - p["candidate"][metric] / p["baseline"][metric] for p in pairs
            ),
        }
    result["speedup"] = median(p["baseline"]["seconds"] / p["candidate"]["seconds"] for p in pairs)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, default=Path("preload-results.json"))
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(measure(args.baseline.resolve(), args.worker)))
    elif args.candidate is None or args.output.exists():
        parser.error("Provide both package roots and a new output path.")
    else:
        compare({"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}, args.output)
