# CPU regression tests

Run from the repository root. All inputs are synthetic. The suite uses one PyTorch CPU thread and writes models and backed AnnData files to temporary directories.

## Run the tests

In a fresh Python 3.12 environment, install the PyTorch 2.5.1 wheel for your platform. The [workflow](../.github/workflows/tests.yml) uses the CPU wheel on Linux. Then run

```sh
python -m pip install -r tests/requirements.txt -e .
python -m pip check
python -m pytest -q -rx tests
python -m pytest -q tests/worker_check.py
python tests/check_dataset_skill.py
```

The requirements pin the numerical stack for regression testing. They do not change the package's runtime dependencies. With a working development environment you can also use `PYTHONPATH=src python -m pytest -q -rx tests` without reinstalling the package.

The standalone dataset check exercises the three command-line scripts with simulated counts. To validate an extracted skill ZIP, pass its `scripts/` directory to `tests/check_dataset_skill.py`. It tests batch-aware fallback, masks, full-library totals, compact training, staged fitting, reload with reordered features, and rejection of invalid or conflicting outputs.

- [Demo](test_demo.py) checks the generated example, saved results, checkpoint reuse and protection of previous outputs.
- [Feature selection](test_feature_selection.py) checks the published call order, successful batch-aware ranking, small-batch recovery, strict mode, malformed input and sample reuse across dense, sparse and backed counts.
- [Plotting](test_plotting_api.py) checks warning visibility after plotting, single annotation names, integer categories and 3D engine defaults.
- [Sampling](test_sampling.py) checks row order, deduplication, replacement, small domains, domain allocation and neighborhood selection.
- [Objective](test_objective.py) checks the two independent views, random draws, the gradient boundary on view two and the HCL loss and gradients against an explicit denominator.
- [HCL indexing](test_hcl_index.py) compares CPU loss and gradients with boolean masking for both views, including repeated and zero vectors.
- [Data](test_data.py) checks dense, CSR and CSC inputs, sparse duplicate entries, labels, feature order and preprocessing.
- [Embedding rows](test_embedding_rows.py) checks selected-row conversion, named embeddings, disk-backed indexing and safeguards against full matrix reads.
- [Preloading](test_preload.py) and [batch gathering](test_gather.py) check sparse conversion, repeated rows and ordinary single-row access. [Reuse](test_reuse.py) checks that full-fit prediction uses one snapshot and that later queries read fresh input.
- [Paired masking](test_mask_pair.py) compares both views and random state with two ordinary calls, including empty rows, signed zeros, feature dropout, hooks and custom augmentations.
- [Identity](test_identity.py) checks feature alignment after reload, legacy positional warnings, label codes across splits and chunks, and decoder outputs in query order.
- [Checkpoints](test_checkpoints.py) checks matched files, explicit fit selection, interrupted saves, changed weights, legacy files and partial transfer.
- [Validation](test_validation.py) checks singleton tails, empty batches, patience, gradients and unlabeled validation splits.
- [Training](test_training.py) checks defaults, repeated fits, learning rates, validation, kNN warm-up, optional heads, backed chunks and checkpoint reuse.
- [Compact masking](test_compact.py) checks sparse coordinate accumulation, independent CPU views, complete feature masks and supported inputs.
- [History](test_history.py) checks observed rows, batch means, learning rates and stopping decisions for ordinary, compact and chunked fits.
- [Imports](test_imports.py) checks the short aliases, public exports and direct learning imports in a fresh Python process without Scanpy.
- [Worker integration](worker_check.py) starts a real PyTorch worker for both preloaded and sparse data. Run it separately on a host that permits shared memory. CI runs it against both source and wheel.

[Known issues](test_known_issues.py) describes desired behavior with strict expected failures. A known failure turning into a pass fails the suite so that the marker can be removed with the fix. Run `python -m pytest --runxfail tests/test_known_issues.py` to see the original errors.

## Compare an install to the published encoder

The reference runs the published wheel on the same machine and with the same libraries as the candidate. This avoids hard-coding floating-point results from a particular CPU. The reference wheel is pinned by SHA-256 in [release.txt](release.txt). The commands below use a temporary directory and leave both installations separate.

```sh
work=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install --no-deps --only-binary=:all: --require-hashes \
  --target "$work/release" -r tests/release.txt
PYTHONPATH="$work/release" python -m tests.reference "$work/release" "$work/release.json" \
  --export-checkpoint "$work/checkpoint"
PYTHONPATH=src python -m tests.reference src "$work/source.json" \
  --check-checkpoint "$work/checkpoint"
diff -u "$work/release.json" "$work/source.json"
```

The first argument checks which package was imported. The comparison also tests prediction from a checkpoint written by the published wheel. Use only trusted checkpoints.

[The trace](reference.py) uses 64 cells, 20 fixed features, two domains and two epochs. It records batch indices, both views, first-layer outputs, losses, gradients, Adam buffers, parameters, learning rates, PyTorch RNG state and embeddings before and after reload. Tensor fingerprints include shape, dtype and bytes. Matching files give an empty diff.

Each of the five runs is compared to its own counterpart. Quiet and verbose logging reproduce their respective historical sampling sequences by default. Use `legacy_verbose_sampling=False` for the quiet sequence at either logging level. The validation run holds out a quarter of the cells. CSR and CSC use on-demand loading with zero workers enforced at the loader boundary because the released wrapper ignores the worker setting. Feature selection, multiprocessing and accelerator equivalence are outside this comparison.

When a comparison fails, check batch order and masks first, then projections, loss and parameter updates. Review any intentional change to historical behavior explicitly, including how to reproduce earlier runs.
