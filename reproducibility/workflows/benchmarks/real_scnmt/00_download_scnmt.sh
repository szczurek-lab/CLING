#!/usr/bin/env bash
# Download scNMT-seq inputs from the MEFISTO tutorial dataset. Run from reproducibility/workflows.
set -euo pipefail

DEST="${1:-benchmarks/real_scnmt/data/raw}"
ARTICLE_ID="13233860"
API="https://api.figshare.com/v2/articles/${ARTICLE_ID}/files"
WANT_FILES=("scnmt_data.txt.gz" "scnmt_sample_metadata.txt")

mkdir -p "$DEST"
cd "$DEST"

echo "[$(date -u +%FT%TZ)] resolving scNMT files in figshare article ${ARTICLE_ID} -> $(pwd)"

# One API call; resolve every wanted file's download_url in python (no jq).
LISTING=$(curl -fSL "$API")

resolve_url() {
  # $1 = filename; prints its download_url or exits non-zero
  printf '%s' "$LISTING" | WANT="$1" python3 -c '
import json, os, sys
files = json.load(sys.stdin)
want = os.environ["WANT"]
for f in files:
    if f.get("name") == want:
        print(f["download_url"]); break
else:
    sys.stderr.write("ERROR: %r not found in figshare article; files present: %s\n"
                     % (want, [f.get("name") for f in files]))
    sys.exit(1)
'
}

for WANT in "${WANT_FILES[@]}"; do
  DL_URL=$(resolve_url "$WANT")
  echo "  -> ${WANT}  ($DL_URL)"
  curl -fSL -o "$WANT" "$DL_URL"

  # guard: not an HTML error page
  if head -c 16 "$WANT" | grep -qi "<!doctype\|<html"; then
    echo "ERROR: ${WANT} came back as HTML, not data (endpoint blocked / moved)." >&2
    echo "       Fallback: download it by hand from" >&2
    echo "       https://figshare.com/articles/dataset/MEFISTO_Data_for_tutorials/13233860 into $(pwd)/" >&2
    exit 1
  fi
  # gzip files must start with the gzip magic (1f 8b); text files must not be empty
  case "$WANT" in
    *.gz)
      if [ "$(head -c 2 "$WANT" | od -An -tx1 | tr -d ' ')" != "1f8b" ]; then
        echo "ERROR: ${WANT} is not a gzip stream (bad magic bytes)." >&2; exit 1
      fi ;;
    *)
      if [ ! -s "$WANT" ]; then echo "ERROR: ${WANT} is empty." >&2; exit 1; fi ;;
  esac
  echo "     ok ($(stat -c%s "$WANT" 2>/dev/null || stat -f%z "$WANT") bytes)"
done

sha256sum "${WANT_FILES[@]}" > MANIFEST.sha256
date -u +%FT%TZ > downloaded_at.txt

echo
echo "done. files in $(pwd):"
ls -lh "${WANT_FILES[@]}" MANIFEST.sha256
