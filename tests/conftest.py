"""Shared graph fixtures and selection of cached integration data."""

import shutil
from pathlib import Path

import pytest

from ncit_drug_matching.cache import GRAPH_FILENAME, find_cached_graph, get_cache_dir
from ncit_drug_matching.graph import NCItGraph

TEST_DATA = Path(__file__).parent / "data"


def pytest_addoption(parser):
    """Allow integration tests to select an exact cached NCIT release."""
    parser.addoption("--ncit-version", help="Exact cached NCIT release for integration tests.")


def pytest_collection_modifyitems(config, items):
    """Skip full-graph tests when the configured cache has no completed graph."""
    full_graph = find_cached_graph(ncit_version=config.getoption("--ncit-version"))
    if full_graph is None:
        missing_graph = pytest.mark.skip(
            reason=f"Full NCIT graph is not cached in {get_cache_dir()}"
        )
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
        return NCItGraph(str(small_graph_file))
    graph_file = find_cached_graph(ncit_version=request.config.getoption("--ncit-version"))
    if graph_file is None:
        pytest.skip(f"Full NCIT graph is not cached in {get_cache_dir()}")
    # Loading an explicit existing file keeps integration tests from downloading data.
    return NCItGraph(str(graph_file))
