import hashlib

import pytest


def test_checksum_matches_graph_file(ncit_graph):
    """The cache identifier must equal the checksum of the loaded graph bytes."""
    with open(ncit_graph.filename, "rb") as handle:
        expected = hashlib.file_digest(handle, "md5").hexdigest()
    assert ncit_graph.get_md5checksum() == expected
    assert ncit_graph.get_md5checksum() == expected


def test_expand_terms_preserves_input_and_adds_aliases(ncit_graph):
    """A known drug expands to its names while unknown inputs remain available."""
    terms = ncit_graph.expand_terms({"c1844", "unknown therapy"})
    assert {"c1844", "temsirolimus", "unknown therapy"} <= terms
    assert "temsirolimus" in ncit_graph.get_preferred_name("c1844")


def test_directed_shortest_paths(ncit_graph):
    """An inhibitor class reaches its drug, while the reverse direction has no path."""
    paths = ncit_graph.shortest_paths({"c2201"}, {"c1844"})
    assert paths
    assert any(len(path) == 2 for path in paths)
    assert ncit_graph.shortest_paths({"c1844"}, {"c2201"}) == []


def test_ancestor_and_descendant_terms(ncit_graph):
    """Traversal resolves both an inhibitor class and the named drugs beneath it."""
    assert "temsirolimus" in ncit_graph.more_specific({"mtor inhibitor"})
    assert "mtor inhibitor" in ncit_graph.less_specific({"temsirolimus"})
    assert "temsirolimus" in ncit_graph.more_specific({"c2201"}, maxdepth=1)


def test_common_ancestor_distance_filter(ncit_graph):
    """The common class remains when the shorter path meets the distance restriction."""
    assert ("mtor inhibitor", 1, 2) in ncit_graph.common_ancestors({"c2201"}, {"c1844"})
    assert ("mtor inhibitor", 1, 2) in ncit_graph.common_ancestors(
        {"c2201"}, {"c1844"}, distance_restriction=1
    )
    assert ncit_graph.common_ancestors({"c2201"}, {"c1844"}, distance_restriction=0) == set()


@pytest.mark.parametrize("method", ["expand_terms", "more_specific", "less_specific"])
def test_term_collections_reject_bare_strings(ncit_graph, method):
    """A bare string must not be interpreted as a collection of character terms."""
    with pytest.raises(ValueError):
        getattr(ncit_graph, method)("temsirolimus")
