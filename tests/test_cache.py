import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd
import pytest

from ncit_drug_matching import cache
from ncit_drug_matching.graph import NCItGraph

RELEASE = "26.02d"
MINI_OWL = '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:owl="http://www.w3.org/2002/07/owl#"><owl:Ontology><owl:versionInfo>26.02d</owl:versionInfo></owl:Ontology></rdf:RDF>'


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
        return io.BytesIO(zipped("release/" + name, MINI_OWL if name.endswith("owl") else "source"))

    monkeypatch.setattr(cache, "urlopen", download)
    owl, flat = cache.download_ncit(tmp_path, RELEASE)
    assert owl.read_text() == MINI_OWL
    assert flat.read_text() == "source"
    assert cache.download_ncit(tmp_path, RELEASE) == (owl, flat)
    assert calls == [
        f"{cache.NCIT_BASE_URL}/Thesaurus_26.02d.OWL.zip",
        f"{cache.NCIT_BASE_URL}/Thesaurus_26.02d.FLAT.zip",
    ]
    assert set((tmp_path / RELEASE).iterdir()) == {
        owl,
        flat,
        tmp_path / RELEASE / cache.SOURCES_FILENAME,
    }


@pytest.mark.parametrize("payload", [b"not a zip", zipped("../wrong.txt", "bad")])
def test_failed_download_is_retryable(monkeypatch, tmp_path, payload):
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: io.BytesIO(payload))
    with pytest.raises((ValueError, BadZipFile)):
        cache.download_ncit(tmp_path, RELEASE)
    assert list((tmp_path / RELEASE).iterdir()) == []
    monkeypatch.setattr(
        cache,
        "urlopen",
        lambda url, **k: io.BytesIO(
            zipped("Thesaurus.owl", MINI_OWL)
            if url.endswith("OWL.zip")
            else zipped("Thesaurus.txt", "ok")
        ),
    )
    assert all(path.is_file() for path in cache.download_ncit(tmp_path, RELEASE))


def test_cached_graph_skips_download_and_build(monkeypatch, tmp_path):
    (tmp_path / RELEASE).mkdir()
    graph = tmp_path / RELEASE / cache.GRAPH_FILENAME
    graph.write_text("already built")
    monkeypatch.setattr(cache, "download_ncit", lambda *a: pytest.fail("unexpected download"))
    assert cache.ensure_graph_file(tmp_path, RELEASE) == graph


def ncit_sources():
    """Small ontology exercising the actual three-stage processing pipeline."""
    from rdflib import OWL, RDFS, Graph, Literal, Namespace

    ncit = Namespace("http://example.org/ncit#")
    graph = Graph()
    graph.add((ncit.ontology, OWL.versionInfo, Literal(RELEASE)))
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
            "\t".join([code, str(ncit[code]), "C999", synonym, f"Definition for {name}." if code != "C5" else "", name, "", semantic_type, ""])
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
        if url.endswith("ReadMe.txt"):
            return io.BytesIO((RELEASE + "\nRelease information").encode())
        if url.endswith("OWL.zip"):
            return io.BytesIO(zipped("Thesaurus.owl", owl))
        return io.BytesIO(zipped("Thesaurus.txt", flat))

    monkeypatch.setattr(cache, "urlopen", download)
    monkeypatch.setenv(cache.CACHE_ENV, str(tmp_path))
    graph = NCItGraph()
    assert graph.filename == str(tmp_path / RELEASE / cache.GRAPH_FILENAME)
    assert "c1" in graph.name2code["test drug"]
    assert "test drug" in graph.more_specific({"test inhibitor"})
    checksum = graph.get_md5checksum()
    assert NCItGraph(cache_dir=tmp_path, ncit_version=RELEASE).get_md5checksum() == checksum
    assert graph.ncit_version == RELEASE
    assert graph.get_definition("C1") == "Definition for Test Drug."
    assert graph.get_definition("c1") == "Definition for Test Drug."
    assert graph.get_definition("C5") is None
    metadata = json.loads((tmp_path / RELEASE / cache.BUILD_FILENAME).read_text())
    assert metadata == graph.build_metadata
    assert metadata["package_version"] == "0.1.0"
    assert metadata["graph"]["sha256"] == cache._sha256(graph.filename)
    assert metadata["sources"]["Thesaurus.owl"]["sha256"] == cache._sha256(
        tmp_path / RELEASE / "Thesaurus.owl"
    )
    assert "built_at" in metadata
    assert len(calls) == 3
    assert pd.get_option("future.infer_string") == infer_string
    assert {path.name for path in (tmp_path / RELEASE).iterdir()} == {
        cache.BUILD_FILENAME,
        cache.SOURCES_FILENAME,
        "Thesaurus.owl",
        "Thesaurus.txt",
        cache.GRAPH_FILENAME,
    }


def test_explicit_graph_filename_bypasses_cache(monkeypatch, small_graph_file):
    monkeypatch.setattr(cache, "ensure_graph_file", lambda *a: pytest.fail("unexpected build"))
    graph = NCItGraph(str(small_graph_file), cache_dir="unused")
    assert graph.g.number_of_nodes() > 0
    assert graph.ncit_version is None
    assert graph.build_metadata is None


def test_failed_build_leaves_no_graph_and_reuses_sources(monkeypatch, tmp_path):
    from ncit_drug_matching import simplify_ncit

    owl, flat = ncit_sources()
    monkeypatch.setattr(
        cache,
        "urlopen",
        lambda url, **k: io.BytesIO(
            zipped("Thesaurus.owl", owl)
            if url.endswith("OWL.zip")
            else zipped("Thesaurus.txt", flat)
        ),
    )
    cache.download_ncit(tmp_path, RELEASE)
    original_simplify = simplify_ncit.simplify_ncit
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))

    def fail(*args):
        Path(args[-1]).write_text("partial")
        raise RuntimeError("build failed")

    monkeypatch.setattr(simplify_ncit, "simplify_ncit", fail)
    with pytest.raises(RuntimeError, match="build failed"):
        cache.ensure_graph_file(tmp_path, RELEASE)
    assert {path.name for path in (tmp_path / RELEASE).iterdir()} == {
        "Thesaurus.owl",
        "Thesaurus.txt",
        cache.SOURCES_FILENAME,
    }
    monkeypatch.setattr(simplify_ncit, "simplify_ncit", original_simplify)
    assert cache.ensure_graph_file(tmp_path, RELEASE).is_file()


def test_cli_cache_argument(monkeypatch, tmp_path, capsys):
    (tmp_path / RELEASE).mkdir()
    path = tmp_path / RELEASE / cache.GRAPH_FILENAME
    path.touch()
    monkeypatch.setattr(
        cache.sys,
        "argv",
        ["ncit-drug-matching-build", "--cache-dir", str(tmp_path), "--ncit-version", RELEASE],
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


def test_latest_resolves_readme_before_sources(monkeypatch, tmp_path):
    """Both input archives must use the release resolved from NCI's README."""
    calls = []

    def download(url, **kwargs):
        calls.append(url)
        if url.endswith("ReadMe.txt"):
            return io.BytesIO((RELEASE + "\nEditing completed").encode())
        return io.BytesIO(
            zipped("Thesaurus.owl", MINI_OWL)
            if url.endswith("OWL.zip")
            else zipped("Thesaurus.txt", "flat")
        )

    monkeypatch.setattr(cache, "urlopen", download)
    owl, flat = cache.download_ncit(tmp_path)
    assert owl.parent == flat.parent == tmp_path / RELEASE
    assert calls == [
        f"{cache.NCIT_BASE_URL}/ReadMe.txt",
        f"{cache.NCIT_BASE_URL}/Thesaurus_{RELEASE}.OWL.zip",
        f"{cache.NCIT_BASE_URL}/Thesaurus_{RELEASE}.FLAT.zip",
    ]


@pytest.mark.parametrize("release", ["../escape", "", "26.13", None, "latest/../../bad"])
def test_invalid_release_rejected_without_network(monkeypatch, release):
    """Invalid release identifiers must not become filesystem or URL paths."""
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: pytest.fail("unexpected request"))
    with pytest.raises(ValueError, match="Invalid NCIT release"):
        cache.resolve_ncit_version(release)


@pytest.mark.parametrize("payload", [b"", b"<html>error</html>"])
def test_invalid_latest_response_rejected(monkeypatch, payload):
    """Unexpected README content must not be treated as a release identifier."""
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: io.BytesIO(payload))
    with pytest.raises(ValueError, match="Invalid NCIT release"):
        cache.resolve_ncit_version()


@pytest.mark.parametrize("archive_base", ["archive/26.02d_Release", "archive/2026/26.02d_Release"])
def test_archive_location_fallback(monkeypatch, tmp_path, archive_base):
    """Pinned releases can be retrieved from direct or year-grouped archives."""
    calls = []

    def download(url, **kwargs):
        calls.append(url)
        if f"/{archive_base}/" not in url:
            raise cache.HTTPError(url, 404, "Not Found", {}, None)
        return io.BytesIO(
            zipped("Thesaurus.owl", MINI_OWL)
            if url.endswith("OWL.zip")
            else zipped("Thesaurus.txt", "flat")
        )

    monkeypatch.setattr(cache, "urlopen", download)
    owl, flat = cache.download_ncit(tmp_path, RELEASE)
    sources = json.loads((owl.parent / cache.SOURCES_FILENAME).read_text())["sources"]
    assert all(f"/{archive_base}/" in source["url"] for source in sources.values())
    count = len(calls)
    assert cache.download_ncit(tmp_path, RELEASE) == (owl, flat)
    assert len(calls) == count


def test_missing_release_has_clear_error(monkeypatch, tmp_path):
    """An unavailable release must not silently download an unversioned latest file."""

    def unavailable(url, **kwargs):
        raise cache.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(cache, "urlopen", unavailable)
    with pytest.raises(ValueError, match="no available OWL archive"):
        cache.download_ncit(tmp_path, RELEASE)


def test_server_failure_does_not_try_other_sources(monkeypatch, tmp_path):
    """Unexpected server errors propagate instead of being mistaken for missing releases."""
    calls = []

    def unavailable(url, **kwargs):
        calls.append(url)
        raise cache.HTTPError(url, 503, "Unavailable", {}, None)

    monkeypatch.setattr(cache, "urlopen", unavailable)
    with pytest.raises(cache.HTTPError):
        cache.download_ncit(tmp_path, RELEASE)
    assert len(calls) == 1


def test_owl_release_mismatch_rejected(monkeypatch, tmp_path):
    """The OWL declaration must agree with the selected release before building."""
    monkeypatch.setattr(
        cache,
        "urlopen",
        lambda *a, **k: io.BytesIO(zipped("Thesaurus.owl", MINI_OWL.replace(RELEASE, "25.01d"))),
    )
    with pytest.raises(ValueError, match="does not declare"):
        cache.download_ncit(tmp_path, RELEASE)
    assert not (tmp_path / RELEASE / "Thesaurus.owl").exists()


def test_sources_are_checked_on_reuse(monkeypatch, tmp_path):
    """Changing a cached input must be detected rather than building mislabelled data."""
    monkeypatch.setattr(
        cache,
        "urlopen",
        lambda url, **k: io.BytesIO(
            zipped("Thesaurus.owl", MINI_OWL)
            if url.endswith("OWL.zip")
            else zipped("Thesaurus.txt", "flat")
        ),
    )
    owl, _ = cache.download_ncit(tmp_path, RELEASE)
    owl.write_text(owl.read_text() + " ")
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        cache.download_ncit(tmp_path, RELEASE)


def test_latest_selects_new_release_without_overwriting_old(monkeypatch, tmp_path):
    """A change in latest selects a separate cache while pinned reuse stays offline."""
    for release in [RELEASE, "26.03d"]:
        directory = tmp_path / release
        directory.mkdir()
        (directory / cache.GRAPH_FILENAME).write_text(release)
    latest = [RELEASE]
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: io.BytesIO(latest[0].encode()))
    assert cache.ensure_graph_file(tmp_path, "latest").parent.name == RELEASE
    latest[0] = "26.03d"
    assert cache.ensure_graph_file(tmp_path, "latest").parent.name == "26.03d"
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: pytest.fail("unexpected request"))
    assert cache.ensure_graph_file(tmp_path, RELEASE).read_text() == RELEASE


def test_metadata_checksum_mismatch_rejected(tmp_path, small_graph_file):
    """A metadata sidecar cannot claim provenance for different graph bytes."""
    cache._write_json(
        small_graph_file.with_name(cache.BUILD_FILENAME),
        {"ncit_version": RELEASE, "graph": {"filename": cache.GRAPH_FILENAME, "sha256": "wrong"}},
    )
    try:
        with pytest.raises(ValueError, match="Graph checksum"):
            NCItGraph(str(small_graph_file))
    finally:
        small_graph_file.with_name(cache.BUILD_FILENAME).unlink()


def test_offline_lookup_selects_newest_recorded_graph(monkeypatch, tmp_path, small_graph_file):
    """Integration discovery uses recorded releases without requesting latest from NCI."""
    import shutil

    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: pytest.fail("unexpected request"))
    for release in [RELEASE, "26.03d"]:
        directory = tmp_path / release
        directory.mkdir()
        graph = directory / cache.GRAPH_FILENAME
        shutil.copyfile(small_graph_file, graph)
        cache._write_json(
            directory / cache.BUILD_FILENAME,
            {
                "ncit_version": release,
                "graph": {"filename": cache.GRAPH_FILENAME, "sha256": cache._sha256(graph)},
            },
        )
    assert cache.find_cached_graph(tmp_path).parent.name == "26.03d"
    assert cache.find_cached_graph(tmp_path, RELEASE).parent.name == RELEASE
    assert cache.find_cached_graph(tmp_path, "25.01d") is None
    assert NCItGraph(cache_dir=tmp_path, ncit_version=RELEASE).ncit_version == RELEASE


@pytest.mark.parametrize("requested", [None, RELEASE, "latest"])
def test_default_prefers_cached_release_and_warns(
    monkeypatch, tmp_path, small_graph_file, caplog, requested
):
    """Only an omitted version reuses the newest cached release with a warning."""
    import shutil

    for release in [RELEASE, "26.03d"]:
        directory = tmp_path / release
        directory.mkdir()
        graph = directory / cache.GRAPH_FILENAME
        shutil.copyfile(small_graph_file, graph)
        cache._write_json(
            directory / cache.BUILD_FILENAME,
            {
                "ncit_version": release,
                "graph": {"filename": cache.GRAPH_FILENAME, "sha256": cache._sha256(graph)},
            },
        )
    calls = []

    def read_latest(url, **kwargs):
        calls.append(url)
        assert url.endswith("ReadMe.txt")
        return io.BytesIO(b"26.03d\n")

    monkeypatch.setattr(cache, "urlopen", read_latest)
    graph = NCItGraph(cache_dir=tmp_path, ncit_version=requested)
    assert graph.ncit_version == (RELEASE if requested == RELEASE else "26.03d")
    assert len(calls) == int(requested == "latest")
    warnings = [record.message for record in caplog.records if record.levelname == "WARNING"]
    if requested is None:
        assert len(warnings) == 1
        assert "using cached release 26.03d" in warnings[0]
        assert "--ncit-version latest" in warnings[0]
    else:
        assert not warnings


def test_cli_omitted_version_uses_cache_without_network(
    monkeypatch, tmp_path, small_graph_file, caplog, capsys
):
    """The CLI must distinguish omitted version selection from explicit latest."""
    import shutil

    directory = tmp_path / RELEASE
    directory.mkdir()
    graph = directory / cache.GRAPH_FILENAME
    shutil.copyfile(small_graph_file, graph)
    cache._write_json(
        directory / cache.BUILD_FILENAME,
        {
            "ncit_version": RELEASE,
            "graph": {"filename": cache.GRAPH_FILENAME, "sha256": cache._sha256(graph)},
        },
    )
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: pytest.fail("unexpected request"))
    monkeypatch.setattr(
        cache.sys, "argv", ["ncit-drug-matching-build", "--cache-dir", str(tmp_path)]
    )
    cache.main()
    assert capsys.readouterr().out.strip() == str(graph)
    assert f"using cached release {RELEASE}" in caplog.text


def test_unknown_graph_does_not_supply_a_guessed_release(monkeypatch, tmp_path, caplog):
    """An unlabelled cached graph cannot be used to infer an NCIT release."""
    (tmp_path / cache.GRAPH_FILENAME).touch()
    monkeypatch.setattr(cache, "urlopen", lambda *a, **k: io.BytesIO(RELEASE.encode()))
    assert cache.get_release_dir(tmp_path) == tmp_path / RELEASE
    assert "using cached release" not in caplog.text
