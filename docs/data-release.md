# Data releases

Raw and processed data never go into git. The processed parquet files are published as
versioned GitHub Release assets (`data-v1`, `data-v2`, ...). Everyone, human or agent, pulls
data from a release, so nobody needs the source API keys or open network access.

## Pull the data

```bash
make setup        # once: creates .venv and installs dev dependencies
make data         # downloads the newest data-vN release into data/processed/
DATA_TAG=data-v1 make data   # a specific release
```

Release assets are flat: a file in a subfolder is uploaded as `<folder>__<name>.parquet` (for example
`palo_alto__site_hourly.parquet`) and `make data` restores the folder. OPCOM prices are never released.

`make data` needs the GitHub CLI (`gh`) logged in to an account that can read the repository.
It verifies `SHA256SUMS` when the release has one. The downloaded files are git-ignored.

## Re-fetch from the sources

```bash
make data FETCH=1
```

This runs every fetcher (see below) and writes into `data/processed/`. It needs the source
secrets in the environment. Normally only the workflow does this.

## Publish a new release (manual)

1. Open **Actions → data-fetch → Run workflow**.
2. Enter a new version such as `data-v2`. The run stops early if that tag already exists,
   because releases are immutable.
3. The job validates the tag, runs `make setup`, then `make data FETCH=1` with the repository
   secrets, writes `SHA256SUMS`, and runs `gh release create` at the triggering commit.

The workflow never commits to git and CI (`ci.yml`) never runs it.

### Secrets

Set these as repository secrets (Settings → Secrets and variables → Actions). Names are fixed
by the workflow; a secret that is not set is passed as an empty string.

| Secret | Used by |
|---|---|
| `ACN_DATA_TOKEN` | Not passed by the release workflow (ACN-Data licence unstated, source blocked); local use only |
| `OPENCHARGEMAP_KEY` | OpenChargeMap station fetcher |
| `ENTSOE_API_TOKEN` | ENTSO-E price fallback (the name `gridsight/data/prices.py` reads) |

Secrets are read from the environment only. Never put a key in code, config or `.env` files
that are committed.

## Fetcher contract

Each source has one module `gridsight/data/fetch_<source>.py` that:

- accepts `--out DIR` and writes its parquet files there (the workflow passes `data/processed`);
- only uses a documented public source, recorded in `data/manifest.yaml` (URL, licence,
  retrieval date, row count, checksum);
- caches raw downloads outside git and is idempotent;
- validates its output with the contract validators in `gridsight/contracts/`.

`scripts/fetch_all.sh` runs every `gridsight/data/fetch_*.py` module. Until the first fetcher
lands it exits with an error, so `make data FETCH=1` and the workflow fail loudly rather than
publishing an empty release.

## Files

| Path | Role |
|---|---|
| `Makefile` (`data` target) | Single entry point: pull by default, `FETCH=1` to re-fetch |
| `scripts/pull_data.sh` | Downloads the newest (or `DATA_TAG`) `data-vN` release |
| `scripts/fetch_all.sh` | Runs all fetchers into `data/processed/` |
| `.github/workflows/data-fetch.yml` | Manual job that fetches and publishes the release |
