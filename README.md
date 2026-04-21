# Civitai Mirror Builder

Builds a deterministic JSON mirror for LoRA metadata under `site/data`.

## Local run

```bash
make build-data
```

Quick smoke test (single page):

```bash
make build-data SHARDS=4 MAX_PAGES=1 PAUSE=0
```

## Token resolution order

1. `--token`
2. `CIVITAI_TOKEN` environment variable
3. `--token-file` (default in `Makefile`: `_ref/cv.token`)

## Output

- `site/data/manifest.json`
- `site/data/shards/*.json`
- `site/data/all.json` (debug/inspection)

Shards are deterministic by `version_id % SHARDS`.

## GitHub Actions / Pages

Workflow: `.github/workflows/build-mirror.yml`

It runs every 6 hours and on manual dispatch. Add repository secret:

- `CIVITAI_TOKEN`

The workflow runs `make build-data` and publishes `site/` to GitHub Pages.
