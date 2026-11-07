#!/usr/bin/env bash
# Run every source fetcher and write the processed parquet files into data/processed/.
#
# A fetcher is a module gridsight/data/fetch_<source>.py that accepts `--out DIR`
# and writes its parquet files there. Secrets are read from the environment only.
# Usage: make data FETCH=1
set -euo pipefail

PY="${PY:-.venv/bin/python}"
DEST="data/processed"

shopt -s nullglob
fetchers=(gridsight/data/fetch_*.py)
if [ ${#fetchers[@]} -eq 0 ]; then
  echo "fetch_all: no fetchers registered yet (gridsight/data/fetch_*.py); see docs/data-release.md" >&2
  exit 1
fi

mkdir -p "$DEST"
for f in "${fetchers[@]}"; do
  mod="$(basename "$f" .py)"
  echo "fetch_all: running gridsight.data.$mod"
  "$PY" -m "gridsight.data.$mod" --out "$DEST"
done

echo "fetch_all: done, output in $DEST"
