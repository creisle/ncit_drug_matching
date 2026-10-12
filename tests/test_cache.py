import io
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd
import pytest

from ncit_drug_matching import cache
from ncit_drug_matching.graph import NCItGraph


def zipped(name, content):
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(name, content)
    return data.getvalue()


def test_cache_location_precedence(monkeypatch, tmp_path):
    monkeypatch.setattr(cache.sys, "platform", "linux")
    monkeypatch.delenv(cache.CACHE_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache.get_cache_dir() == tmp_path / "xdg" / "ncit_drug_matching"
    monkeypatch.setenv(cache.CACHE_ENV, str(tmp_path / "env"))
    assert cache.get_cache_dir() == tmp_path / "env"
    assert cache.get_cache_dir(tmp_path / "explicit") == tmp_path / "explicit"


@pytest.mark.parametrize(
    "platform, suffix",
    [
        ("darwin", "Library/Caches/ncit_drug_matching"),
        ("win32", "AppData/Local/ncit_drug_matching"),
        ("linux", ".cache/ncit_drug_matching"),
    ],
)
def test_platform_defaults(monkeypatch, tmp_path, platform, suffix):
    monkeypatch.setattr(cache.sys, "platform", platform)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for env in [cache.CACHE_ENV, "XDG_CACHE_HOME", "LOCALAPPDATA"]:
        monkeypatch.delenv(env, raising=False)
    assert cache.get_cache_dir() == tmp_path / suffix
    assert cache.get_cache_dir("~/custom") == Path("~/custom").expanduser().resolve()


def test_download_reuses_sources_and_removes_archives(monkeypatch, tmp_path):
    calls = []

    def download(url, timeout):
        calls.append(url)
        name = "Thesaurus.owl" if url.endswith("OWL.zip") else "Thesaurus.txt"
        # Extract only the requested member, even from a nested archive path.
        return io.BytesIO(zipped("release/" + name, "source"))

    monkeypatch.setattr(cache, "urlopen", download)
    owl, flat = cache.download_ncit(tmp_path)
    assert owl.read_text() == flat.read_text() == "source"
    assert cache.download_ncit(tmp_path) == (owl, flat)
    assert calls == [
        f"{cache.NCIT_BASE_URL}/Thesaurus.OWL.zip",
        f"{cache.NCIT_BASE_URL}/Thesaurus.FLAT.zip",
    ]
    assert set(tmp_path.iterdir()) == {owl, flat}


@pytest.mark.parametrize("payload", [b"not a zip", zipped("../wrong.txt", "bad")])
def test_failed_download_is_retryable(monkeypatch, tmp_path, payload):
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: io.BytesIO(payload))
    with pytest.raises((ValueError, BadZipFile)):
        cache.download_ncit(tmp_path)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(
        cache,
        "urlopen",
        lambda url, **k: io.BytesIO(
            zipped("Thesaurus.owl" if url.endswith("OWL.zip") else "Thesaurus.txt", "ok")
        ),
    )
    assert all(path.is_file() for path in cache.download_ncit(tmp_path))


def test_cached_graph_skips_download_and_build(monkeypatch, tmp_path):
    graph = tmp_path / cache.GRAPH_FILENAME
    graph.write_text("already built")
    monkeypatch.setattr(cache, "download_ncit", lambda *a: pytest.fail("unexpected download"))
    assert cache.ensure_graph_file(tmp_path) == graph


def ncit_sources():
    """Small ontology exercising the actual three-stage processing pipeline."""
    from rdflib import RDFS, Graph, Literal, Namespace

    ncit = Namespace("http://example.org/ncit#")
    graph = Graph()
    properties = [
        "FDA_UNII_Code",
        "Preferred_Name",
        "Display_Name",
        "FULL_SYN",
        "Semantic_Type",
        "Has_Target",
        "Has_Salt_Or_Ester_Form",
        "Chemotherapy_Regimen_Has_Component",
        "Chemical_Or_Drug_Has_Mechanism_Of_Action",
        "Chemical_Or_Drug_Has_Physiologic_Effect",
    ]
    for name in properties:
        graph.add((ncit[name], RDFS.label, Literal(name)))
    terms = [
        ("C1", "Test Drug", "Pharmacologic Substance", "Test Drug"),
        ("C2", "TEST Gene", "Gene or Genome", "TEST"),
        ("C3", "TEST Protein", "Amino Acid, Peptide, or Protein", "TEST"),
        ("C4", "Test inhibition", "Molecular Function", "Test inhibition"),
        ("C5", "Test Salt", "Pharmacologic Substance", "Test Salt"),
    ]
    flat = []
    for code, name, semantic_type, synonym in terms:
        for prop, value in [
            (RDFS.label, name),
            (ncit.Preferred_Name, name),
            (ncit.Display_Name, name),
            (ncit.FULL_SYN, synonym),
            (ncit.FDA_UNII_Code, code + "-xref"),
            (ncit.Semantic_Type, semantic_type),
        ]:
            graph.add((ncit[code], prop, Literal(value)))
        flat.append(
            "\t".join([code, str(ncit[code]), "C999", synonym, "", name, "", semantic_type, ""])
        )
    graph.add((ncit.C1, RDFS.subClassOf, ncit.C999))
    for prop, target in [
        (ncit.Has_Target, ncit.C3),
        (ncit.Has_Salt_Or_Ester_Form, ncit.C5),
        (ncit.Chemotherapy_Regimen_Has_Component, ncit.C5),
        (ncit.Chemical_Or_Drug_Has_Mechanism_Of_Action, ncit.C4),
        (ncit.Chemical_Or_Drug_Has_Physiologic_Effect, ncit.C4),
    ]:
        graph.add((ncit.C1, prop, target))
    return graph.serialize(format="xml"), "\n".join(flat) + "\n"


@pytest.mark.parametrize("hardlink_supported", [True, False])
def test_download_build_and_default_graph_loading(monkeypatch, tmp_path, hardlink_supported):
    owl, flat = ncit_sources()
    calls = []
    infer_string = pd.get_option("future.infer_string")
    if not hardlink_supported:

        def unsupported(*args):
            raise OSError("hard links unavailable")

        monkeypatch.setattr(cache.os, "link", unsupported)

    def download(url, **kwargs):
        calls.append(url)
        if url.endswith("OWL.zip"):
            return io.BytesIO(zipped("Thesaurus.owl", owl))
        return io.BytesIO(zipped("Thesaurus.txt", flat))

    monkeypatch.setattr(cache, "urlopen", download)
    monkeypatch.setenv(cache.CACHE_ENV, str(tmp_path))
    graph = NCItGraph()
    assert graph.filename == str(tmp_path / cache.GRAPH_FILENAME)
    assert "c1" in graph.name2code["test drug"]
    assert "test drug" in graph.more_specific({"test inhibitor"})
    checksum = graph.get_md5checksum()
    assert NCItGraph(cache_dir=tmp_path).get_md5checksum() == checksum
    assert len(calls) == 2
    assert pd.get_option("future.infer_string") == infer_string
    assert {path.name for path in tmp_path.iterdir()} == {
        "Thesaurus.owl",
        "Thesaurus.txt",
        cache.GRAPH_FILENAME,
    }


def test_explicit_graph_filename_bypasses_cache(monkeypatch, small_graph_file):
    monkeypatch.setattr(cache, "ensure_graph_file", lambda *a: pytest.fail("unexpected build"))
    graph = NCItGraph(str(small_graph_file), cache_dir="unused")
    assert graph.g.number_of_nodes() > 0


def test_failed_build_leaves_no_graph_and_reuses_sources(monkeypatch, tmp_path):
    from ncit_drug_matching import simplify_ncit

    owl, flat = ncit_sources()
    (tmp_path / "Thesaurus.owl").write_text(owl)
    (tmp_path / "Thesaurus.txt").write_text(flat)
    original_simplify = simplify_ncit.simplify_ncit
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))

    def fail(*args):
        Path(args[-1]).write_text("partial")
        raise RuntimeError("build failed")

    monkeypatch.setattr(simplify_ncit, "simplify_ncit", fail)
    with pytest.raises(RuntimeError, match="build failed"):
        cache.ensure_graph_file(tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {"Thesaurus.owl", "Thesaurus.txt"}
    monkeypatch.setattr(simplify_ncit, "simplify_ncit", original_simplify)
    assert cache.ensure_graph_file(tmp_path).is_file()


def test_cli_cache_argument(monkeypatch, tmp_path, capsys):
    path = tmp_path / cache.GRAPH_FILENAME
    path.touch()
    monkeypatch.setattr(
        cache.sys, "argv", ["ncit-drug-matching-build", "--cache-dir", str(tmp_path)]
    )
    cache.main()
    assert capsys.readouterr().out.strip() == str(path)


def test_cli_print_cache_dir_does_not_build(monkeypatch, tmp_path, capsys):
    """Printing the configured location must not create a cache or fetch data."""
    directory = tmp_path / "not-created"
    monkeypatch.setenv(cache.CACHE_ENV, str(directory))
    monkeypatch.setattr(cache, "ensure_graph_file", lambda *a: pytest.fail("unexpected build"))
    monkeypatch.setattr(cache.sys, "argv", ["ncit-drug-matching-build", "--print-cache-dir"])
    cache.main()
    assert capsys.readouterr().out.strip() == str(directory)
    assert not directory.exists()


def test_cli_print_explicit_cache_dir(monkeypatch, tmp_path, capsys):
    """An explicit CLI path takes precedence over the environment when printing."""
    monkeypatch.setenv(cache.CACHE_ENV, str(tmp_path / "environment"))
    directory = tmp_path / "explicit"
    monkeypatch.setattr(cache, "ensure_graph_file", lambda *a: pytest.fail("unexpected build"))
    monkeypatch.setattr(
        cache.sys,
        "argv",
        ["ncit-drug-matching-build", "--print-cache-dir", "--cache-dir", str(directory)],
    )
    cache.main()
    assert capsys.readouterr().out.strip() == str(directory)
    assert not directory.exists()
