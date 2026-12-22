suppressPackageStartupMessages(library(Seurat))
source("RunCONCORD.R")
data("pbmc_small", package = "SeuratObject")

# Use the two built-in groups to demonstrate batch sampling.
pbmc <- RunCONCORD(pbmc_small, batch = "groups", n.epochs = 5,
                   latent.dim = 16, batch.size = 32, seed = 0)
z <- Embeddings(pbmc, "concord")
stopifnot(identical(dim(z), c(80L, 16L)), identical(rownames(z), colnames(pbmc_small)),
          all(is.finite(z)), identical(pbmc[[]], pbmc_small[[]]))
message("CONCORD ", pbmc[["concord"]]@misc$concord.version, " returned ",
        nrow(z), " cells by ", ncol(z), " dimensions in the original cell order.")
dims <- seq_len(ncol(z))
pbmc <- FindNeighbors(pbmc, reduction = "concord", dims = dims,
                      graph.name = c("concord_nn", "concord_snn"), verbose = FALSE)
pbmc <- RunUMAP(pbmc, reduction = "concord", dims = dims, n.neighbors = 15,
                reduction.name = "concord.umap", reduction.key = "cUMAP_",
                seed.use = 0, verbose = FALSE)
pbmc_plot <- DimPlot(pbmc, reduction = "concord.umap", group.by = "groups",
                     cols = c("#444ACB", "#008779"), pt.size = 3) +
    ggplot2::labs(title = NULL, x = "UMAP 1", y = "UMAP 2", colour = "Example group") +
    ggplot2::theme(legend.position = "top")
print(pbmc_plot)
