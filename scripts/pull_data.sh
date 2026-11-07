#!/usr/bin/env bash
# Download the processed parquet files of a data release into data/processed/.
#
# Usage:
#   make data                       # newest data-vN release
#   DATA_TAG=data-v1 make data      # a specific release
#
# Needs the GitHub CLI (`gh`) and read access to the repository's releases.
set -euo pipefail

DEST="${DEST:-data/processed}"

if ! command -v gh >/dev/null 2>&1; then
  echo "pull_data: the GitHub CLI (gh) is required: https://cli.github.com" >&2
  exit 1
fi

TAG="${DATA_TAG:-}"
if [ -z "$TAG" ]; then
  # Pick the highest data-vN tag (version sort, so data-v10 beats data-v9).
  TAG="$(gh release list --limit 200 --json tagName --jq '.[].tagName' \
    | grep -E '^data-v[0-9]+$' | sort -V | tail -n 1 || true)"
fi

if [ -z "$TAG" ]; then
  echo "pull_data: no data-vN release found; run the data-fetch workflow first" >&2
  exit 1
fi

mkdir -p "$DEST"
gh release download "$TAG" --pattern '*.parquet' --pattern 'SHA256SUMS' --dir "$DEST" --clobber

if [ -f "$DEST/SHA256SUMS" ]; then
  (cd "$DEST" && sha256sum -c SHA256SUMS)
else
  echo "pull_data: warning: $TAG has no SHA256SUMS, skipping checksum verification" >&2
fi

echo "pull_data: $TAG downloaded to $DEST"
