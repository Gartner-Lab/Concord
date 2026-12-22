# Run in the folder with RunCONCORD.R, smoke_test.R, and compare_python.py.
# Restrict CPU threads for the numerical comparison on small input.
Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
           VECLIB_MAXIMUM_THREADS = "1", MKL_NUM_THREADS = "1")
pdf(NULL)
source("smoke_test.R")
invisible(dev.off())
stopifnot(all(c("concord", "concord.umap") %in% Reductions(pbmc)),
          all(c("concord_nn","concord_snn") %in% Graphs(pbmc)),
          identical(pbmc[["RNA"]], pbmc_small[["RNA"]]),
          identical(pbmc[["pca"]], pbmc_small[["pca"]]),
          identical(pbmc[["tsne"]], pbmc_small[["tsne"]]),
          identical(Idents(pbmc), Idents(pbmc_small)),
          identical(Embeddings(unserialize(serialize(pbmc, NULL)), "concord"), z),
          identical(rownames(Embeddings(pbmc, "concord.umap")), rownames(z)),
          all(is.finite(Embeddings(pbmc, "concord.umap"))),
          pbmc[["concord"]]@misc$concord.version %in% c("1.1.0", "1.1.1"))
stopifnot(identical(pbmc[[]], pbmc_small[[]]),
          identical(Embeddings(annotated, "concord.umap"), Embeddings(pbmc, "concord.umap")),
          identical(unname(annotated$cell_type), labels[colnames(pbmc), "cell_type"]),
          length(unique(annotated$cell_type)) == 8L,
          all(table(annotated$groups, annotated$cell_type) > 0))
batch_points <- ggplot2::ggplot_build(pbmc_plot)$data[[1]]
type_points <- ggplot2::ggplot_build(cell_type_plot)$data[[1]]
stopifnot(nrow(batch_points) == 80L, nrow(type_points) == 80L,
          identical(batch_points[c("x", "y")], type_points[c("x", "y")]),
          length(unique(batch_points$colour)) == 2L,
          length(unique(type_points$colour)) == 8L)
cat("PASS: Seurat PBMC, unchanged metadata, serialization, neighbors and identical UMAP coordinates for two groups and eight cell types\n")

# Independent file format to check the in-memory R to Python orientation.
compare_python <- function() {
    d <- tempfile("compare pbmc ")
    dir.create(d, mode = "0700")
    on.exit(unlink(d, recursive = TRUE))
    genes <- VariableFeatures(pbmc_small)
    x <- LayerData(pbmc_small, assay = "RNA", layer = "data")[genes, colnames(pbmc_small)]
    Matrix::writeMM(x, file.path(d, "expression.mtx"))
    writeLines(rownames(x), file.path(d, "genes.txt"))
    writeLines(colnames(x), file.path(d, "cells.txt"))
    writeLines(as.character(pbmc_small$groups), file.path(d, "batch.txt"))
    writeBin(as.numeric(z), file.path(d, "r.bin"), size = 8, endian = "little")
    py <- getOption("concord.python", Sys.getenv("CONCORD_PYTHON", "python"))
    stopifnot(system2(path.expand(py), c("-I", "compare_python.py", shQuote(d))) == 0L)
}
compare_python()

counts <- LayerData(pbmc_small, layer = "counts")
v5 <- CreateSeuratObject(counts = CreateAssay5Object(counts = counts),
                         meta.data = pbmc_small[[]][, "groups", drop = FALSE])
expect_error <- function(expr, pattern) {
    msg <- tryCatch({force(expr); ""}, error = function(e) conditionMessage(e))
    if (!grepl(pattern, msg, fixed = TRUE)) stop(pattern, " expected but got: ", msg)
}
genes <- VariableFeatures(pbmc_small)
expect_error(RunCONCORD(v5, features = genes), "NormalizeData")
v5 <- NormalizeData(v5, verbose = FALSE)
expect_error(RunCONCORD(v5), "FindVariableFeatures")
expect_error(RunCONCORD(pbmc), "Name already in use")
expect_error(RunCONCORD(pbmc, reduction.name = "test"), "unused reduction.key")
expect_error(RunCONCORD(v5, features = c(genes, "NOGENE")), "Features missing")
expect_error(RunCONCORD(v5, features = rep(genes, 2)), "unique")
expect_error(RunCONCORD(v5, batch = "badcol"), "Missing batch metadata")
expect_error(RunCONCORD(v5, n.epochs = 0.5), "n.epochs")
expect_error(RunCONCORD(v5, features = genes, python = "nopython_xyz"), "Python not found")
v5$tiny <- c("b", rep("a", ncol(v5)-1L))
expect_error(RunCONCORD(v5, batch = "tiny"), "at least four cells per group")
v5$tiny <- c(NA_character_, rep("a", ncol(v5)-1L))
expect_error(RunCONCORD(v5, batch = "tiny"), "Missing or empty")
cat("PASS: 11 input error cases\n")

# Ensure the wrapper works for a true Assay5 and for normalized split layers.
VariableFeatures(v5) <- genes
v5[["RNA"]] <- split(v5[["RNA"]], f = v5$groups)
v5out <- RunCONCORD(v5, batch = "groups", n.epochs = 5, latent.dim = 16, batch.size = 32)
stopifnot(identical(v5out[["RNA"]], v5[["RNA"]]), identical(v5out[[]], v5[[]]),
          identical(rownames(Embeddings(v5out, "concord")), colnames(v5)))
joined <- JoinLayers(v5)
ref <- RunCONCORD(joined, batch = "groups", n.epochs = 5, latent.dim = 16, batch.size = 32)
stopifnot(isTRUE(all.equal(Embeddings(ref, "concord"), Embeddings(v5out, "concord"),
                           tolerance = 1e-6)))
cat("PASS: split and joined Assay5 layers match. Original split layers preserved.\n")
dense <- joined
LayerData(dense[["RNA"]], layer = "data") <- as.matrix(LayerData(joined, layer = "data"))
stopifnot(is.matrix(LayerData(dense, layer = "data")))
pooled <- RunCONCORD(dense, features = rev(genes), latent.dim = 8, n.epochs = 2,
                     reduction.name = "pooled", reduction.key = "POOL_")
stopifnot(identical(rownames(Embeddings(pooled, "pooled")), colnames(dense)),
          identical(colnames(Embeddings(pooled, "pooled")), paste0("POOL_", 1:8)),
          identical(pooled[["pooled"]]@misc$features, rev(genes)))
cat("PASS: dense input, explicit features, pooled training, custom name and key\n")
cat("R", as.character(getRversion()), "Seurat", as.character(packageVersion("Seurat")),
    "SeuratObject", as.character(packageVersion("SeuratObject")), "\n")
