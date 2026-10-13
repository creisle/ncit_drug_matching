# Graph fixture

`Thesaurus.small.graph.jsonl.gz` contains 667 grouped nodes selected from the
supplied full NCIT graph. It retains concepts referenced by the matching and
graph traversal tests, their generated aliases, and their ancestor paths.
Each selected record retains its complete names and codes; parent references
outside the subset are removed. The compressed fixture is approximately 58 KiB.

Tests copy this file to an isolated temporary cache. Tests marked `integration`
use the full graph already present in the configured package cache.
