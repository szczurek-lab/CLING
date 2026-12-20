#!/usr/bin/env Rscript
# Marker-based PBMC labels (no Azimuth/reference). Standard Seurat cluster +
# canonical-marker assignment. Writes barcode-keyed TSV joining to benchmark artifacts.
# INPUT: raw 10x MEX (Gene Expression rows). Complete join over all barcodes.
suppressPackageStartupMessages({ library(Matrix); library(Seurat) })
a <- commandArgs(trailingOnly=TRUE)
raw_dir <- a[1]; out <- a[2]
stopifnot(!is.na(raw_dir), !is.na(out))

message("[markers] reading 10x MEX: ", raw_dir)
mex <- Read10X(data.dir=raw_dir)
rna <- if (is.list(mex)) { gx<-grep("gene expression",names(mex),ignore.case=TRUE,value=TRUE); mex[[gx]] } else mex
message(sprintf("[markers] RNA: %d genes x %d cells", nrow(rna), ncol(rna)))
all_bc <- colnames(rna)

o <- CreateSeuratObject(counts=rna, project="pbmc_markers", min.cells=0, min.features=0)
o <- NormalizeData(o, verbose=FALSE)
o <- FindVariableFeatures(o, nfeatures=2000, verbose=FALSE)
o <- ScaleData(o, verbose=FALSE)
o <- RunPCA(o, npcs=30, seed.use=42, verbose=FALSE)
o <- FindNeighbors(o, dims=1:30, verbose=FALSE)
o <- FindClusters(o, resolution=1.2, algorithm=1, random.seed=0, verbose=FALSE)

# canonical PBMC markers -> coarse labels by per-cluster mean expression
mk <- list(
  "T"=c("CD3D","CD3E","IL7R","CD8A","CD8B","CCR7","GZMK"),
  "NK"=c("GNLY","NKG7","KLRD1","NCAM1"),  "B"=c("MS4A1","CD79A","CD79B","IGHM"),
  "Mono_CD14"=c("CD14","LYZ","S100A8","S100A9"), "Mono_CD16"=c("FCGR3A","MS4A7","LST1"),
  "DC"=c("FCER1A","CST3","CLEC10A"), "Platelet"=c("PPBP","PF4","ITGA2B"))
present <- lapply(mk, function(g) intersect(g, rownames(o)))
stopifnot(all(lengths(present) == lengths(mk)))
# The reference annotations used Seurat 4.0.1. Use the same normalized data
# slot in v4 and its layer equivalent in v5.
avg <- if (packageVersion("Seurat") >= "5.0.0") {
  AverageExpression(o, assays="RNA", layer="data", verbose=FALSE)$RNA
} else {
  AverageExpression(o, assays="RNA", slot="data", verbose=FALSE)$RNA
}
avg <- t(scale(t(as.matrix(avg))))   # z-score each gene across clusters
avg[is.na(avg)] <- 0
cl_ids <- colnames(avg)
score <- sapply(names(present), function(ct){
  g<-present[[ct]]; if(length(g)==0) return(rep(-Inf,ncol(avg))); colMeans(avg[g,,drop=FALSE]) })
# AverageExpression may prefix numeric cluster IDs with "g". Accept only
# complete one-to-one mappings, then name the labels by nucleus.
assign_markers <- function(ids, labels, clusters, nuclei) {
  stopifnot(length(ids) == length(labels), length(clusters) == length(nuclei),
            !anyNA(clusters), !anyDuplicated(nuclei))
  if (!setequal(ids, clusters)) {
    ids <- sub("^g(?=[0-9]+$)", "", ids, perl=TRUE)
  }
  stopifnot(!anyDuplicated(ids), setequal(ids, clusters))
  mapped <- setNames(labels, ids)[clusters]
  stopifnot(!anyNA(mapped))
  setNames(unname(mapped), nuclei)
}
o$celltype_marker <- assign_markers(
  cl_ids, colnames(score)[max.col(score, ties.method="first")],
  as.character(Idents(o)[colnames(o)]), colnames(o)
)

md <- o[[]]
pred <- data.frame(barcode=rownames(md),
                   seurat_cluster=as.integer(as.character(md$seurat_clusters)),
                   celltype_marker=md$celltype_marker, stringsAsFactors=FALSE)
res <- data.frame(barcode=all_bc, stringsAsFactors=FALSE)
res <- merge(res, pred, by="barcode", all.x=TRUE, sort=FALSE)
res <- res[match(all_bc, res$barcode),]
stopifnot(identical(res$barcode, all_bc), !anyNA(res$celltype_marker))
message(sprintf("[markers] labeled %d / %d barcodes", sum(!is.na(res$celltype_marker)), nrow(res)))
message("[markers] composition:"); print(sort(table(res$celltype_marker, useNA="ifany"), decreasing=TRUE))

dir.create(dirname(out), showWarnings=FALSE, recursive=TRUE)
gz<-gzfile(out,"w"); write.table(res, gz, sep="\t", quote=FALSE, row.names=FALSE); close(gz)
message("[markers] wrote ", out)
writeLines(c(paste0("generated_utc=",format(Sys.time(),tz="UTC",usetz=TRUE)),
  "label_source=Seurat unsupervised cluster + canonical marker assignment (no reference)",
  paste0("n_barcodes=",nrow(res)), paste0("Seurat=",as.character(packageVersion("Seurat"))),
  "caveat=coarse marker-based labels; resolution=1.2; for clustering-metric evaluation (ARI/NMI/ASW)"),
  file.path(dirname(out),"annotation_provenance.txt"))
