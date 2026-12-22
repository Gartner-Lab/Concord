# Helpers for example.R only. For your own Seurat object, source RunCONCORD.R.
LoadPBMC3k <- function(python = getOption("concord.python", Sys.getenv("CONCORD_PYTHON", "python"))) {
    # Use Scanpy's public PBMC3k data and the Python tutorial's ordered feature lists.
    py <- Sys.which(path.expand(python))
    if (!nzchar(py)) stop("Set options(concord.python = ...) to your Python interpreter.")
    folder <- tempfile("pbmc3k-")
    dir.create(folder, mode = "0700")
    on.exit(unlink(folder, recursive = TRUE), add = TRUE)
    status <- system2(unname(py), c("-I", "prepare_pbmc3k.py", shQuote(folder)))
    if (status != 0L) stop("PBMC3k preparation failed. Check the Python message above.")
    path <- function(file) file.path(folder, file)
    meta <- read.csv(path("cells.csv"), row.names = "barcode", stringsAsFactors = FALSE)
    # Apply Seurat's gene-name convention to the matrix and feature lists together.
    read_genes <- function(file) chartr("_", "-", readLines(path(file), warn = FALSE))
    genes <- read_genes("genes.txt")
    stopifnot(!anyDuplicated(genes))
    read_sample <- function(name, fields) {
        counts <- as(Matrix::readMM(path(paste0(name, ".mtx"))), "CsparseMatrix")
        dimnames(counts) <- list(genes, rownames(meta))
        obj <- CreateSeuratObject(counts, meta.data = meta[, fields, drop = FALSE],
                                  project = "PBMC3k")
        obj <- NormalizeData(obj, scale.factor = 10000, verbose = FALSE)
        features <- read_genes(paste0(name, ".txt"))
        stopifnot(identical(colnames(obj), rownames(meta)), length(features) == 2000L,
                  all(features %in% rownames(obj)))
        VariableFeatures(obj) <- features
        obj
    }
    list(original = read_sample("original", "cell_type"),
         simulated = read_sample("simulated", c("cell_type", "sim_batch")))
}

# Use all dimensions of the specified reduction. Only the plot uses UMAP.
PBMCLayout <- function(obj, reduction, name, key) {
    RunUMAP(obj, reduction = reduction, dims = seq_len(ncol(Embeddings(obj, reduction))),
            metric = "cosine", n.neighbors = 30, min.dist = 0.1, seed.use = 0,
            reduction.name = name, reduction.key = key, verbose = FALSE)
}

PBMCPlot <- function(obj, reduction, field, title) {
    colors <- if (field == "sim_batch") c(A = "#3E53C5", B = "#EB7A2B") else c(
        "B cells" = "#2861BB", "CD4 T cells" = "#16845F", "CD8 T cells" = "#9F4AA7",
        "NK cells" = "#D39A12", "CD14+ Monocytes" = "#CF483D",
        "FCGR3A+ Monocytes" = "#EC8023", "Dendritic cells" = "#149DB7",
        "Megakaryocytes" = "#59433F"
    )
    DimPlot(obj, reduction = reduction, group.by = field, cols = colors,
            shuffle = TRUE, seed = 42, pt.size = 0.75) +
        NoAxes() + ggplot2::labs(title = title, colour = NULL) +
        ggplot2::guides(colour = ggplot2::guide_legend(
            ncol = 2, byrow = TRUE, override.aes = list(size = 3))) +
        ggplot2::theme(legend.position = "bottom",
                       legend.text = ggplot2::element_text(size = 11),
                       plot.title = ggplot2::element_text(face = "bold", size = 15))
}

# Exact cosine neighbors, excluding self. The square matrix is for PBMC3k only.
PBMCNeighbors <- function(obj, reduction) {
    z <- Embeddings(obj, reduction)
    stopifnot(identical(rownames(z), colnames(obj)), all(is.finite(z)))
    lengths <- sqrt(rowSums(z^2))
    stopifnot(all(lengths > 0), nrow(z) == 2638L)
    similarity <- tcrossprod(z / lengths)
    diag(similarity) <- -Inf
    index <- apply(similarity, 2, function(x) order(x, decreasing = TRUE)[1:30])
    same <- matrix(obj$cell_type[index], nrow = 30) == rep(obj$cell_type, each = 30)
    result <- c(same_cell_type = mean(same), same_batch_within_type = NA_real_)
    if ("sim_batch" %in% colnames(obj[[]])) {
        matched <- matrix(obj$sim_batch[index], nrow = 30) == rep(obj$sim_batch, each = 30)
        result[2] <- mean(matched[same])
    }
    result
}
