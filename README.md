# NCIT drug matching

## Prepare NCIT

```bash
poetry install
poetry run ncit-drug-matching-build
```

The first build downloads the NCI Thesaurus OWL and FLAT archives and prepares
`Thesaurus.preprocessed.graph.jsonl.gz`. The cache retains the source files and
completed graph; temporary archives and build intermediates are removed.
Building can take substantial time and memory. Subsequent calls reuse the graph.

## Configure the cache

Print the expected cache directory without downloading or building anything:

```bash
poetry run ncit-drug-matching-build --print-cache-dir
```

The cache location is selected in this order:

1. The `cache_dir` Python argument or CLI `--cache-dir` option.
2. The `NCIT_DRUG_MATCHING_CACHEDIR` environment variable.
3. The platform default:
   - Linux: `$XDG_CACHE_HOME/ncit_drug_matching`, or `~/.cache/ncit_drug_matching`.
   - macOS: `~/Library/Caches/ncit_drug_matching`.
   - Windows: `%LOCALAPPDATA%/ncit_drug_matching`.

```bash
export NCIT_DRUG_MATCHING_CACHEDIR=/path/to/cache
poetry run ncit-drug-matching-build
```

```bash
python -m ncit_drug_matching.cache --cache-dir /path/to/cache --print-cache-dir
```

Paths support `~`. The package reuses existing files and does not check for new
NCIT releases automatically. Use a new cache directory to build another release.

## Python usage

```python
from ncit_drug_matching.cache import get_cache_dir, ensure_graph_file
from ncit_drug_matching.graph import NCItGraph

print(get_cache_dir())
graph_file = ensure_graph_file(cache_dir="/path/to/cache")
ncit = NCItGraph(cache_dir="/path/to/cache")
```

`NCItGraph()` prepares and loads the graph in the configured cache. An explicit
filename can also be supplied: `NCItGraph("/path/to/graph.jsonl.gz")`.

## Tests

Regular tests use a bundled small graph in an isolated temporary cache and require
no NCIT downloads:

```bash
poetry run pytest -m "not integration"
```

The `integration` marker selects tests against the full graph in the configured
cache. These tests skip when that file is absent; tests never download or build
full NCIT data automatically.

```bash
poetry run ncit-drug-matching-build
poetry run pytest -m integration
```

`poetry run pytest` runs regular tests and any available integration tests.
