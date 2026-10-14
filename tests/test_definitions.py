"""Definition persistence, per-code identity, and legacy graph compatibility."""

import json

import pandas as pd
import pytest

from ncit_drug_matching.build_graph_file import load_drug_graph
from ncit_drug_matching.graph import NCItGraph
from ncit_drug_matching.util import dump_jsonl


@pytest.mark.parametrize("include_definitions", [True, False])
def test_definitions_survive_collapsed_nodes(tmp_path, include_definitions):
    records = []
    for code, definition in [("C1", "First definition."), ("C2", "Second definition."),
                             ("C3", None), ("C4", "")]:
        record = {
            "id": code, "name": f"Drug {code}", "synonyms": [], "xrefs": [],
            "parents": [], "has_gene_target": [], "has_salt_or_ester_form": [],
            "chemotherapy_regimen_has_component": [],
        }
        if include_definitions:
            record["definition"] = definition
        records.append(record)
    source = tmp_path / "source.jsonl"
    dump_jsonl(pd.DataFrame(records), str(source))
    # A cycle collapses C1/C2 into one graph node without merging their definitions.
    with pd.option_context("future.infer_string", False):
        grouped = load_drug_graph(source, custom_edges=[(["C1"], ["C2"], ["C1"])])
    expected = {"c1": "First definition.", "c2": "Second definition."} if include_definitions else {}
    merged = grouped[grouped.codes.apply(lambda codes: "c1" in codes)].iloc[0]
    assert set(merged["codes"]) == {"c1", "c2"}
    assert merged["definitions"] == expected
    output = tmp_path / "graph.jsonl.gz"
    dump_jsonl(grouped, str(output))
    graph = NCItGraph(output)
    assert graph.code2definition == expected
    assert graph.get_definition("C1") == expected.get("c1")
    assert graph.get_definition("c2") == expected.get("c2")
    assert graph.get_definition("C3") is None
    assert graph.get_definition("C4", "missing") == "missing"
    assert graph.get_definition("C999", "missing") == "missing"


def test_legacy_graph_without_definition_store(tmp_path):
    path = tmp_path / "legacy.jsonl"
    path.write_text(json.dumps({"group_id": "c1", "codes": ["c1"],
                               "names": ["drug"], "preferred_name": "drug", "parents": []}) + "\n")
    graph = NCItGraph(path)
    assert graph.code2definition == {}
    assert graph.get_definition("C1") is None
    assert graph.expand_terms({"c1"}) == {"c1", "drug"}
