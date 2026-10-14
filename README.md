# NCIT drug matching

## Prepare NCIT

```bash
poetry install
poetry run ncit-drug-matching-build
```

With no version specified, the build uses the newest recorded cached release
and logs a warning identifying it. If no recorded release is cached, it resolves
the latest NCIT release from NCI and downloads both version-specific archives. It prepares
`Thesaurus.preprocessed.graph.jsonl.gz`. Each release has its own cache
subdirectory containing the source files and completed graph; temporary archives and build intermediates are removed.
Building can take substantial time and memory. A graph already cached for the
selected release is reused.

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

Paths support `~`. The printed directory is the cache root. Each NCIT release
is stored beneath it, for example `<cache>/26.02d/`.

## Select an NCIT release

```bash
poetry run ncit-drug-matching-build --ncit-version 26.02d
```

Omitting `--ncit-version` uses the newest recorded cached release without network
access and logs a warning. If none is cached, it checks NCI for the latest release.
Use `--ncit-version latest` explicitly to check NCI for updates even when a release
is already cached:

```bash
poetry run ncit-drug-matching-build --ncit-version latest
```

An explicit release uses its cached graph without network access; downloading or
building occurs only when needed. Different releases coexist in the same cache.
The same defaults apply to `NCItGraph()`, `ensure_graph_file()`, and `download_ncit()`.

Each completed build records the exact NCIT version, package version, UTC build
time, source URLs and SHA-256 checksums, and graph SHA-256 checksum in `build.json`.
Input checksums cover the extracted OWL and FLAT files. The OWL version declaration
is checked against the selected release. `sources.json` records downloaded inputs.

Graphs without build metadata have an unknown NCIT version (`None`). Supply their
filename explicitly to load them; no release is inferred from their directory or
filename.

## Python usage

```python
from ncit_drug_matching.cache import get_cache_dir, ensure_graph_file
from ncit_drug_matching.graph import NCItGraph

print(get_cache_dir())
graph_file = ensure_graph_file(cache_dir="/path/to/cache", ncit_version="26.02d")
ncit = NCItGraph(cache_dir="/path/to/cache", ncit_version="26.02d")
print(ncit.ncit_version)
print(ncit.build_metadata)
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
cache. By default, they select the newest recorded cached release, or an
unversioned cached graph if no recorded release exists. These tests skip when
no graph is available; tests never download or build full NCIT data automatically.

```bash
poetry run ncit-drug-matching-build
poetry run pytest -m integration
# Select one exact cached release
poetry run pytest -m integration --ncit-version 26.02d
```

`poetry run pytest` runs regular tests and any available integration tests.

## Therapy parsing and matching

Pass therapy descriptions as strings. Parsing removes a leading `palliative`
qualifier and trailing `tablet`, `tablets`, `capsule`, or `capsules` labels,
case-insensitively. Drug identifiers and component optionality are preserved.
Parsing creates immutable components with alias sets and optional flags automatically:

```python
from ncit_drug_matching.parse_therapy import standardize_therapy_name

therapy = standardize_therapy_name("RMC-6236 + cetuximab (± mFOLFOX6)")
for component in therapy.components:
    print(component.aliases, component.optional)
```

`therapy.allow_additional_components` identifies a broad regimen such as
`trastuzumab regimen`. An explicitly listed combination retains its component
requirements. Missing input returns `None`.

The matching API accepts text columns and performs parsing internally:

```python
import pandas as pd
from ncit_drug_matching.graph import NCItGraph
from ncit_drug_matching.match import match_drugs

data = pd.DataFrame({
    "therapy": ["trastuzumab + cisplatin"],
    "comparison": ["HER2 inhibitor regimen"],
})
results = match_drugs(data, "therapy", "comparison", NCItGraph())
```

### Term definitions

Graph records include a `definitions` mapping keyed by original lowercase NCIT codes.
Use `ncit.get_definition("C1844")` or `ncit.code2definition` to retrieve definitions.
Lookup accepts either code case and returns `None` (or `default_value`) when absent.
Definitions retain source text and remain separate for merged nodes. Older graph
files still load without definitions; delete the cached graph file and rebuild
to populate the store using the existing source files.
