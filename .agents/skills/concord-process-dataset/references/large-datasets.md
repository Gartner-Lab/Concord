# Memory, compute and large datasets

## Budget the full workflow

`inspect_input.py` reads annotations and samples bounded blocks of HDF5 matrix values. It can miss rare invalid entries. Fitting and projection load the selected matrix into memory. The script checks all values before normalization. Use an unfiltered source for library totals when available.

Estimate the working set before training. A float32 dense matrix takes about `4 × cells × selected genes` bytes. For one million cells with 3,000 genes that is 12 GB in decimal units. The 100-dimensional float32 result alone takes 400 MB. Other costs include counts, CSR conversion, gene ranking, metadata, minibatch tensors, validation, optimizer state and plots. Account separately for GPU memory. The estimate is a lower bound.

- `--preload-dense auto` permits preloading on CPU when a free-memory estimate is available and the dense input fits within 40% of it. Host memory can exceed a scheduler or container limit. Choose `--preload-dense no` for a constrained job. Skipping dense preload still requires the count matrix in RAM.
- `--subsample-frac 0.2 --feature-seed 0` uses a subset for gene ranking only. Check rare groups and compare the selected genes before relying on a sample. It does not reduce the full input read.
- For very sparse preprocessed float32 CSR matrices on CPU, try `--concord-option compact_masks=true --preload-dense no`. Keep chunking, kNN sampling, covariates, auxiliary heads and importance masks off. Each view still needs a dense projection.
- For input that cannot fit in RAM, switch to the [Python backed-data workflow](https://qinzhu.github.io/Concord_documentation/api/main/#what-must-fit-in-memory). Prefer backed CSR for row access. Backed CSC may require full matrix reads. Plan feature selection and preprocessing separately. `chunked=True` restricts sampling to chunks and changes optimizer and scheduler steps. Passing it to this skill does not turn initial count loading into streaming.

## Separate preparation from fitting

Use when one machine can prepare the counts and another can hold the selected matrix. Confirm the destination has room for the prepared file, outputs and temporary work.

```sh
python scripts/run_concord.py --input cells.h5ad --counts counts \
  --batch-key sample --color-by cell_type --prepare-only --output prep

python scripts/run_concord.py --prepared prep/input.h5ad \
  --batch-key sample --color-by cell_type --device cuda --no-umap --output fit
```

Store the metadata columns needed later by specifying them during preparation. Repeat the batch argument deliberately at fitting time. Omitting it gives a pooled control. Read `prep/prepare.json` before reusing the input.

## Device and scheduler

The toolkit defaults to `--device auto`. It probes a small CUDA matrix multiplication and otherwise selects CPU, including on Apple silicon. `--device cuda` fails if the probe fails. This probe tests a basic operation only. It cannot guarantee sufficient memory, kernel availability for the entire fit or equivalent CPU and GPU results. No physical GPU or cluster run was validated for this skill preview.

Use `--threads` to respect a CPU allocation and set the numerical library thread limits consistently. Confirm job resources, output location, software and allowed submission with the user. Use a fresh directory per run. Keep data in approved storage. Report scheduler submission separately from successful completion. Read the job's actual exit status, `run.json` and `fit.log` before drawing conclusions.

For large jobs, consider `--no-umap`. Graph construction and layout can cost more than the fit. Visualize a reproducible subset afterwards, keeping the full embedding. Report how cells were selected. Do not extrapolate timing or memory from the small CPU example.
