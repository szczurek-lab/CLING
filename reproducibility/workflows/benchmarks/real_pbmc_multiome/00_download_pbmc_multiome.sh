#!/usr/bin/env bash
# Download the official filtered 10x Multiome PBMC feature-barcode matrix.
#
# Dataset:
#   PBMC from a Healthy Donor - No Cell Sorting (10k)
#   Cell Ranger ARC 2.0.0; 12,012 paired nuclei; Gene Expression + Peaks.
#
# Run from reproducibility/workflows:
#   bash benchmarks/real_pbmc_multiome/00_download_pbmc_multiome.sh
#
# Optional first argument: destination directory.
# Set FORCE=1 to download and extract again.
set -euo pipefail

DEST="${1:-benchmarks/real_pbmc_multiome/data/raw}"
SAMPLE="pbmc_unsorted_10k"
ARCHIVE="${SAMPLE}_filtered_feature_bc_matrix.tar.gz"
URL="https://cf.10xgenomics.com/samples/cell-arc/2.0.0/${SAMPLE}/${ARCHIVE}"
DATASET_PAGE="https://www.10xgenomics.com/datasets/pbmc-from-a-healthy-donor-no-cell-sorting-10-k-1-standard-2-0-0"

mkdir -p "$DEST"

if [[ -s "$DEST/$ARCHIVE" && "${FORCE:-0}" != "1" ]]; then
  echo "[download] using existing $DEST/$ARCHIVE (set FORCE=1 to replace it)"
else
  echo "[download] $URL"
  curl -fL --retry 5 --retry-delay 5 --retry-all-errors \
    -o "$DEST/$ARCHIVE.part" "$URL"
  mv "$DEST/$ARCHIVE.part" "$DEST/$ARCHIVE"
fi

tar -tzf "$DEST/$ARCHIVE" >/dev/null

echo "[download] extracting into $DEST"
# Always re-extract the already verified archive. This repairs an interrupted
# prior extraction while still avoiding a network download on repeat runs.
# Do not restore numeric uid/gid: shared HPC and container filesystems commonly
# reject chown even though file extraction is allowed.
tar --no-same-owner -xzf "$DEST/$ARCHIVE" -C "$DEST"

MATRIX=$(find "$DEST" -type f \( -name matrix.mtx -o -name matrix.mtx.gz \) -print -quit)
FEATURES=$(find "$DEST" -type f \( -name features.tsv -o -name features.tsv.gz \) -print -quit)
BARCODES=$(find "$DEST" -type f \( -name barcodes.tsv -o -name barcodes.tsv.gz \) -print -quit)
for ITEM in "$MATRIX" "$FEATURES" "$BARCODES"; do
  if [[ -z "$ITEM" || ! -s "$ITEM" ]]; then
    echo "ERROR: extracted archive is missing matrix.mtx, features.tsv, or barcodes.tsv" >&2
    exit 1
  fi
done

if [[ "$MATRIX" == *.gz ]]; then gzip -t "$MATRIX"; fi
if [[ "$FEATURES" == *.gz ]]; then gzip -t "$FEATURES"; fi
if [[ "$BARCODES" == *.gz ]]; then gzip -t "$BARCODES"; fi

if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$DEST/$ARCHIVE" > "$DEST/MANIFEST.sha256"
else
  shasum -a 256 "$DEST/$ARCHIVE" > "$DEST/MANIFEST.sha256"
fi

{
  echo "dataset_page=$DATASET_PAGE"
  echo "download_url=$URL"
  echo "downloaded_at=$(date -u +%FT%TZ)"
} > "$DEST/PROVENANCE.txt"

echo "[download] matrix:   $MATRIX"
echo "[download] features: $FEATURES"
echo "[download] barcodes: $BARCODES"
echo "[download] complete"
