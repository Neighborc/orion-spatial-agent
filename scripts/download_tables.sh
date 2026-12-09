#!/usr/bin/env bash
# Download Orion-CRC single-cell tables (Lin et al., Nature Cancer 2023) from the
# public, anonymous S3 bucket. Tables only (~0.8 GB per slide); images are skipped.
#
# Usage: scripts/download_tables.sh [SLIDE ...]     e.g. scripts/download_tables.sh CRC01 CRC02 CRC03
#        (defaults to CRC01 CRC02 CRC03)
# Add --masks as the first argument to also fetch the cell segmentation masks (~0.26 GB each).
set -euo pipefail

BUCKET="s3://lin-2023-orion-crc/data"
OUT="$(cd "$(dirname "$0")/.." && pwd)/data/orion"
AWS_ARGS=(--no-sign-request --region us-east-1 --only-show-errors)

INCLUDE=(--exclude "*" --include "*-CRC*.csv" --include "markers.csv")
if [[ "${1:-}" == "--masks" ]]; then INCLUDE+=(--include "*-mask.ome.tif"); shift; fi
SLIDES=("$@"); [[ ${#SLIDES[@]} -eq 0 ]] && SLIDES=(CRC01 CRC02 CRC03)

command -v aws >/dev/null || { echo "aws CLI not found (needed for anonymous S3 download)"; exit 1; }
for s in "${SLIDES[@]}"; do
  echo "Fetching $s ..."
  aws s3 sync "$BUCKET/$s/" "$OUT/$s/" "${INCLUDE[@]}" "${AWS_ARGS[@]}"
done
echo "Done → $OUT"
