# PBMC3k, two CONCORD fits. Run from the extracted example folder.
# The first run downloads public Scanpy datasets. For an offline check use smoke_test.R.
suppressPackageStartupMessages(library(Seurat))
source("RunCONCORD.R")
source("pbmc3k.R")
inputs <- LoadPBMC3k()

# 1. One sample. Leave the batch field unset.
pbmc <- RunCONCORD(inputs$original, n.epochs = 15, seed = 0)
pbmc <- PBMCLayout(pbmc, "concord", "concord.umap", "cUMAP_")
original_plot <- PBMCPlot(pbmc, "concord.umap", "cell_type", "Original PBMC3k")
print(original_plot)

# 2. Two artificial batches. Show the affected counts before fitting CONCORD.
sim <- inputs$simulated
print(table(sim$cell_type, sim$sim_batch))
sim <- ScaleData(sim, features = VariableFeatures(sim), do.scale = FALSE, verbose = FALSE)
sim <- RunPCA(sim, features = VariableFeatures(sim), npcs = 30, seed.use = 0, verbose = FALSE)
sim <- PBMCLayout(sim, "pca", "pca.umap", "pUMAP_")
sim <- RunCONCORD(sim, batch = "sim_batch", n.epochs = 15, seed = 0)
sim <- PBMCLayout(sim, "concord", "concord.umap", "cUMAP_")

before_batch <- PBMCPlot(sim, "pca.umap", "sim_batch", "PCA by batch")
after_batch <- PBMCPlot(sim, "concord.umap", "sim_batch", "CONCORD by batch")
before_type <- PBMCPlot(sim, "pca.umap", "cell_type", "PCA by cell type")
after_type <- PBMCPlot(sim, "concord.umap", "cell_type", "CONCORD by cell type")
comparison <- patchwork::wrap_plots(before_batch, after_batch, before_type, after_type, ncol = 2)
print(comparison)

for (obj in list(pbmc, sim)) {
    z <- Embeddings(obj, "concord")
    stopifnot(identical(dim(z), c(2638L, 100L)), identical(rownames(z), colnames(obj)),
              all(is.finite(z)), length(obj[["concord"]]@misc$batches.per.epoch) == 15L)
}
stopifnot(is.null(pbmc[["concord"]]@misc$batch),
          identical(sim[["concord"]]@misc$batch, "sim_batch"),
          identical(pbmc[[]], inputs$original[[]]), identical(sim[[]], inputs$simulated[[]]),
          identical(colnames(pbmc), colnames(sim)))
message("Two CONCORD fits, each with 2,638 cells, 100 dimensions and 15 epochs.")
scores <- rbind(original_concord = PBMCNeighbors(pbmc, "concord"),
                simulated_pca = PBMCNeighbors(sim, "pca"),
                simulated_concord = PBMCNeighbors(sim, "concord"))
print(round(100 * scores, 2))
