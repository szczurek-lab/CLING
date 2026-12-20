#!/usr/bin/env bash
# Download Evo-Devo inputs from the MEFISTO tutorial dataset. Run from reproducibility/workflows.
set -euo pipefail

DEST="${1:-benchmarks/real_evo_devo/data/raw}"
ARTICLE_ID="13233860"
API="https://api.figshare.com/v2/articles/${ARTICLE_ID}/files"
WANT="evodevo.csv"

mkdir -p "$DEST"
cd "$DEST"

echo "[$(date -u +%FT%TZ)] resolving ${WANT} in figshare article ${ARTICLE_ID} -> $(pwd)"

# Resolve the download URL for evodevo.csv from the article's file listing.
DL_URL=$(curl -fSL "$API" | python3 -c '
import json, sys
files = json.load(sys.stdin)
want = "evodevo.csv"
for f in files:
    if f.get("name") == want:
        print(f["download_url"]); break
else:
    sys.stderr.write("ERROR: %r not found in figshare article; files present: %s\n"
                     % (want, [f.get("name") for f in files]))
    sys.exit(1)
')

echo "  -> ${WANT}  ($DL_URL)"
curl -fSL -o "$WANT" "$DL_URL"

# guard: a real CSV, not an HTML error page
if head -c 16 "$WANT" | grep -qi "<!doctype\|<html"; then
  echo "ERROR: ${WANT} came back as HTML, not CSV (endpoint blocked / moved)." >&2
  echo "       Fallback: download evodevo.csv by hand from" >&2
  echo "       https://figshare.com/articles/dataset/MEFISTO_Data_for_tutorials/13233860 into $(pwd)/" >&2
  exit 1
fi
echo "     ok ($(stat -c%s "$WANT" 2>/dev/null || stat -f%z "$WANT") bytes)"

sha256sum "$WANT" > MANIFEST.sha256
date -u +%FT%TZ > downloaded_at.txt

echo
echo "done. files in $(pwd):"
ls -lh "$WANT" MANIFEST.sha256
