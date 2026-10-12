"""Shared graph fixtures and selection of cached integration data."""

import shutil
from pathlib import Path

import pytest

from ncit_drug_matching.cache import GRAPH_FILENAME, get_cache_dir
from ncit_drug_matching.graph import NCItGraph

TEST_DATA = Path(__file__).parent / "data"


def pytest_collection_modifyitems(items):
    """Skip full-graph tests when the configured cache has no completed graph."""
    full_graph = get_cache_dir() / GRAPH_FILENAME
    if not full_graph.is_file():
        missing_graph = pytest.mark.skip(reason=f"Full NCIT graph is not cached: {full_graph}")
        for item in items:
            if item.get_closest_marker("integration"):
                item.add_marker(missing_graph)


@pytest.fixture(scope="session")
def small_graph_file(tmp_path_factory):
    """Put the bundled small graph in an isolated cache for offline tests."""
    directory = tmp_path_factory.mktemp("ncit-cache")
    graph_file = directory / GRAPH_FILENAME
    shutil.copyfile(TEST_DATA / "Thesaurus.small.graph.jsonl.gz", graph_file)
    return graph_file


@pytest.fixture(
    scope="session", params=["small", pytest.param("full", marks=pytest.mark.integration)]
)
def ncit_graph(request, small_graph_file):
    """Run graph tests against the small fixture and any available full cached graph."""
    if request.param == "small":
        return NCItGraph(cache_dir=small_graph_file.parent)
    graph_file = get_cache_dir() / GRAPH_FILENAME
    if not graph_file.is_file():
        pytest.skip(f"Full NCIT graph is not cached: {graph_file}")
    # Loading an explicit existing file keeps integration tests from downloading data.
    return NCItGraph(str(graph_file))
