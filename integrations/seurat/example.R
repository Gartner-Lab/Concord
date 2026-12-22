suppressPackageStartupMessages(library(Seurat))
source("RunCONCORD.R")
data("pbmc_small", package = "SeuratObject")

# g1 and g2 demonstrate batch sampling in a single PBMC dataset.
# For real data use a technical batch column, or omit batch for one sample.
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

# Match the 80 Scanpy PBMC3k reference labels by barcode after training.
# Keep the metadata on pbmc intact and annotate a copy for plotting.
labels <- read.csv("pbmc_small_cell_types.csv", row.names = "barcode",
                   stringsAsFactors = FALSE)
stopifnot(setequal(rownames(labels), colnames(pbmc)),
          !anyNA(labels$cell_type), all(nzchar(labels$cell_type)))
annotated <- pbmc
annotated$cell_type <- labels[colnames(pbmc), "cell_type"]

plot_umap <- function(field, title, colors) {
    DimPlot(annotated, reduction = "concord.umap", group.by = field,
            cols = colors, pt.size = 3) +
        ggplot2::labs(title = title, x = "UMAP 1", y = "UMAP 2", colour = NULL) +
        ggplot2::guides(colour = ggplot2::guide_legend(ncol = 2, byrow = TRUE)) +
        ggplot2::theme(legend.position = "bottom",
                       legend.text = ggplot2::element_text(size = 11),
                       plot.title = ggplot2::element_text(face = "bold"))
}
pbmc_plot <- plot_umap("groups", "Example batch", c(g1 = "#444ACB", g2 = "#008779"))
cell_type_plot <- plot_umap("cell_type", "PBMC3k cell type", c(
    "B cells" = "#2861BB", "CD4 T cells" = "#16845F", "CD8 T cells" = "#9F4AA7",
    "NK cells" = "#D39A12", "CD14+ Monocytes" = "#CF483D",
    "FCGR3A+ Monocytes" = "#EC8023", "Dendritic cells" = "#149DB7",
    "Megakaryocytes" = "#59433F"
))
print(patchwork::wrap_plots(pbmc_plot, cell_type_plot, ncol = 2))
