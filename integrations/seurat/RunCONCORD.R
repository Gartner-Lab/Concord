# Source this file once. Requires R >= 4.0, SeuratObject 5, Matrix and jsonlite.
# Python runs separately. Set options(concord.python = "/path/to/env/bin/python")
# or CONCORD_PYTHON to choose an environment containing torch and concord-sc.
RunCONCORD <- function(
    object, assay = "RNA", features = NULL, batch = NULL,
    n.epochs = 15L, latent.dim = 100L, batch.size = 256L, seed = 0L,
    device = "cpu", reduction.name = "concord", reduction.key = "CONCORD_",
    python = getOption("concord.python", Sys.getenv("CONCORD_PYTHON", "python"))
) {
    fail <- function(...) stop(..., call. = FALSE)
    check_string <- function(x, name) {
        if (!is.character(x) || length(x) != 1L || is.na(x) || !nzchar(trimws(x)))
            fail(name, " must be one nonempty string.")
    }
    integer_arg <- function(x, name, min = 1L) {
        if (!is.numeric(x) || length(x) != 1L || !is.finite(x) ||
            x != floor(x) || x < min || x > .Machine$integer.max)
            fail(name, " must be an integer >= ", min, ".")
        as.integer(x)
    }
    if (!requireNamespace("SeuratObject", quietly = TRUE) ||
        utils::packageVersion("SeuratObject") < "5.0.0" ||
        !requireNamespace("jsonlite", quietly = TRUE))
        fail("Install SeuratObject 5 and jsonlite before running RunCONCORD().")
    if (!inherits(object, "Seurat")) fail("Expected a Seurat object.")
    check_string(assay, "assay")
    check_string(reduction.name, "reduction.name")
    check_string(reduction.key, "reduction.key")
    check_string(device, "device")
    if (!assay %in% SeuratObject::Assays(object)) fail("Assay not found: ", assay)
    if (reduction.name %in% c(names(object), colnames(object[[]])))
        fail("Name already in use. Choose a new reduction.name and reduction.key.")
    if (!grepl("^[A-Za-z][A-Za-z0-9]*_$", reduction.key) ||
        reduction.key %in% SeuratObject::Key(object))
        fail("Use an unused reduction.key such as 'CCD2_'.")
    training <- list(n_epochs = integer_arg(n.epochs, "n.epochs"),
                     latent_dim = integer_arg(latent.dim, "latent.dim"),
                     batch_size = integer_arg(batch.size, "batch.size", 4L),
                     seed = integer_arg(seed, "seed", 0L), device = device)
    a <- object[[assay]]
    cells <- colnames(object)
    if (length(cells) < 4L || anyNA(cells) || anyDuplicated(cells) || any(!nzchar(cells)))
        fail("Provide at least four cells with unique, nonempty barcodes.")
    groups <- NULL
    if (!is.null(batch)) {
        check_string(batch, "batch")
        metadata <- object[[]]
        if (!batch %in% colnames(metadata)) fail("Missing batch metadata column: ", batch)
        groups <- as.character(metadata[cells, batch, drop = TRUE])
        if (anyNA(groups) || any(!nzchar(trimws(groups))))
            fail("Missing or empty batch labels in ", batch, ".")
        if (any(table(groups) < 4L))
            fail("CONCORD samples within batches and needs at least four cells per group. ",
                 "Check the batch column or use batch = NULL for pooled training.")
    }
    # Use only normalized data. Subset each split layer before joining and
    # restore the object's original barcode order even for interleaved layers.
    layers <- SeuratObject::Layers(a, search = NA)
    layers <- grep("^data($|\\.)", layers, value = TRUE)
    if (!length(layers)) fail("No normalized data layer. Run NormalizeData() first.")
    if (is.null(features)) features <- SeuratObject::VariableFeatures(a)
    if (!length(features))
        fail("Run FindVariableFeatures() first or pass features explicitly.")
    if (!is.character(features) || anyNA(features) || anyDuplicated(features) ||
        any(!nzchar(features))) fail("Use unique, nonempty gene names for features.")
    features <- unname(features)
    blocks <- lapply(layers, function(layer) {
        x <- SeuratObject::LayerData(a, layer = layer)
        if (!inherits(x, "dgCMatrix") && !(is.matrix(x) && is.numeric(x)))
            fail("Use an in-memory dgCMatrix or numeric matrix for ", layer, ".")
        missing <- setdiff(features, rownames(x))
        if (length(missing))
            fail("Features missing from ", layer, ": ", paste(head(missing, 4L), collapse = ", "),
                 ". Select features shared across layers.")
        x[features, , drop = FALSE]
    })
    sparse <- vapply(blocks, inherits, logical(1), what = "dgCMatrix")
    if (any(sparse) && !all(sparse)) fail("Use consistent matrix types across layers.")
    x <- if (length(blocks) == 1L) blocks[[1L]] else do.call(cbind, blocks)
    if (anyDuplicated(colnames(x)) || !setequal(colnames(x), cells))
        fail("Normalized layers must cover every cell exactly once. Check the assay and layers.")
    if (!identical(colnames(x), cells)) x <- x[, cells, drop = FALSE]
    if (!identical(rownames(x), features)) fail("Unexpected feature order.")
    rm(blocks)
    check_string(python, "python")
    executable <- unname(Sys.which(path.expand(python)))
    if (!nzchar(executable))
        fail("Python not found. Set options(concord.python = '/path/to/env/bin/python').")

    # A genes-by-cells CSC matrix has exactly the layout needed for cells-by-genes CSR.
    # A dense column-major R matrix likewise becomes a row-major NumPy matrix.
    work <- tempfile("concord-")
    if (!dir.create(work, mode = "0700")) fail("Cannot create a private temporary directory.")
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    path <- function(name) file.path(work, name)
    config <- list(cells = I(unname(cells)), features = I(features),
                   batch = if (is.null(groups)) NULL else I(unname(groups)),
                   sparse = all(sparse), training = training)
    jsonlite::write_json(config, path("input.json"), auto_unbox = TRUE, null = "null")
    put <- function(v, file) writeBin(v, path(file), size = 4L, endian = "little")
    if (all(sparse)) {
        put(x@i, "indices.bin")
        put(x@p, "pointers.bin")
        put(x@x, "values.bin")
    } else {
        put(as.double(x), "values.bin")
    }
    rm(x, config)
    worker <- r"(
"""Run the Python implementation in its own process, away from R's OpenMP runtime."""
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    version("torch")
    version("concord-sc")
except PackageNotFoundError as exc:
    sys.exit(f"{exc}. Set options(concord.python = ...) to a Python environment "
             "with torch and concord-sc==1.1.0 installed.")

import anndata as ad
import concord
import numpy as np
from scipy import sparse

work = Path(__file__).parent
cfg = json.loads((work / "input.json").read_text(encoding="utf-8"))
cells, genes = cfg["cells"], cfg["features"]
shape = (len(cells), len(genes))
values = np.fromfile(work / "values.bin", dtype="<f4")
if cfg["sparse"]:
    indices = np.fromfile(work / "indices.bin", dtype="<i4")
    pointers = np.fromfile(work / "pointers.bin", dtype="<i4")
    X = sparse.csr_matrix((values, indices, pointers), shape=shape)
    X.check_format(full_check=True)
else:
    X = values.reshape(shape)
if not np.isfinite(values).all():
    raise ValueError("Expression values must be finite at float32 precision.")

adata = ad.AnnData(X=X)
adata.obs_names, adata.var_names = cells, genes
if cfg["batch"] is not None:
    adata.obs["batch"] = cfg["batch"]
model = concord.Concord(
    adata, domain_key=None if cfg["batch"] is None else "batch",
    save_dir=None, num_workers=0, preload_dense=False, **cfg["training"]
)
model.fit_transform(output_key="Concord", save_model=False)
z = adata.obsm["Concord"]
if list(adata.obs_names) != cells or z.shape != (len(cells), cfg["training"]["latent_dim"]):
    raise ValueError("Unexpected CONCORD cell order or embedding dimensions.")
if not np.isfinite(z).all():
    raise ValueError("CONCORD produced non-finite coordinates.")
np.asarray(z, dtype="<f4").tofile(work / "embedding.bin")
result = {"version": concord.__version__, "batches": [e["train_batches"] for e in model.history]}
(work / "result.json").write_text(json.dumps(result), encoding="utf-8")
)"
    writeLines(worker, path("fit.py"), useBytes = TRUE)
    status <- system2(executable, c("-I", shQuote(path("fit.py"))))
    if (status != 0L || !file.exists(path("result.json")))
        fail("CONCORD failed in ", executable, ". See the Python error above.")
    result <- jsonlite::read_json(path("result.json"), simplifyVector = TRUE)
    if (!length(result$batches) || !any(result$batches > 0))
        fail("No training batches were accepted. Check batch sizes.")
    n <- length(cells) * as.double(training$latent_dim)
    if (file.size(path("embedding.bin")) != 4 * n) fail("Incomplete embedding.")
    z <- readBin(path("embedding.bin"), "double", n = n, size = 4L, endian = "little")
    if (length(z) != n || any(!is.finite(z))) fail("Invalid embedding.")
    z <- matrix(z, nrow = length(cells), byrow = TRUE,
                dimnames = list(cells, paste0(reduction.key, seq_len(training$latent_dim))))
    object[[reduction.name]] <- SeuratObject::CreateDimReducObject(
        embeddings = z, key = reduction.key, assay = assay,
        misc = list(concord.version = result$version, features = features,
                    layers = layers, batch = batch, training = training,
                    batches.per.epoch = result$batches)
    )
    object
}
