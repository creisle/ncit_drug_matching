from pathlib import Path

import pytest

from ncit_drug_matching.cache import GRAPH_FILENAME

pytest_plugins = ["pytester"]


@pytest.mark.parametrize("cached", [False, True])
def test_integration_marker_requires_cached_graph(pytester, monkeypatch, cached):
    """Marked tests skip without cached data and run once a graph file is present."""
    directory = pytester.path / "ncit-cache"
    monkeypatch.setenv("NCIT_DRUG_MATCHING_CACHEDIR", str(directory))
    if cached:
        directory.mkdir()
        (directory / GRAPH_FILENAME).touch()
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text())
    pytester.makeini("[pytest]\nmarkers = integration: requires the full cached graph\n")
    pytester.makepyfile("""
        import pytest

        def test_regular():
            assert True

        @pytest.mark.integration
        def test_full_graph():
            assert True
    """)
    result = pytester.runpytest("-q")
    result.assert_outcomes(passed=2 if cached else 1, skipped=0 if cached else 1)
    assert directory.exists() == cached
