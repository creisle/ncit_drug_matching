"""Download NCIT source files and prepare the package's cached drug graph."""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

NCIT_BASE_URL = "https://evs.nci.nih.gov/ftp1/NCI_Thesaurus"
CACHE_ENV = "NCIT_DRUG_MATCHING_CACHEDIR"
GRAPH_FILENAME = "Thesaurus.preprocessed.graph.jsonl.gz"
BUILD_FILENAME = "build.json"
SOURCES_FILENAME = "sources.json"


def get_cache_dir(cache_dir=None) -> Path:
    """Resolve an explicit path, environment override, or platform default."""
    if cache_dir is None:
        cache_dir = os.environ.get(CACHE_ENV)
    if cache_dir is None:
        if sys.platform == "win32":
            root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        elif sys.platform == "darwin":
            root = Path.home() / "Library" / "Caches"
        else:
            root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        cache_dir = root / "ncit_drug_matching"
    return Path(cache_dir).expanduser().resolve()


def resolve_ncit_version(ncit_version="latest") -> str:
    """Resolve latest from NCI's release README, or validate an explicit release identifier."""
    if ncit_version == "latest":
        with urlopen(f"{NCIT_BASE_URL}/ReadMe.txt", timeout=120) as response:
            lines = response.read(4096).decode("utf-8-sig").splitlines()
            ncit_version = lines[0].strip() if lines else ""
    if not isinstance(ncit_version, str) or not re.fullmatch(r"\d{2}\.\d{2}[a-zA-Z]", ncit_version):
        raise ValueError(f"Invalid NCIT release: {ncit_version!r}; expected e.g. 26.02d or latest")
    return ncit_version


def get_release_dir(cache_dir=None, ncit_version=None) -> Path:
    """Return the selected release cache path, preferring cached data when unspecified."""
    return get_cache_dir(cache_dir) / _select_ncit_version(cache_dir, ncit_version)


def _sha256(filename) -> str:
    """Compute a file's SHA-256 checksum without loading it into memory."""
    with open(filename, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _write_json(filename: Path, data):
    """Atomically publish JSON metadata in the same directory as its destination."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=filename.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        temporary.replace(filename)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _owl_version(filename: Path) -> str:
    """Read the ontology's declared NCIT release without parsing the complete ontology."""
    with filename.open("rb") as handle:
        for _, element in ElementTree.iterparse(handle, events=("end",)):
            if element.tag == "{http://www.w3.org/2002/07/owl#}versionInfo":
                return (element.text or "").strip()
            element.clear()
    raise ValueError(f"NCIT OWL source has no owl:versionInfo: {filename}")


def read_build_metadata(graph_file) -> dict | None:
    """Read matching build metadata, returning None for an unlabelled graph file."""
    graph_file = Path(graph_file)
    metadata_file = graph_file.with_name(BUILD_FILENAME)
    if not metadata_file.is_file():
        return None
    metadata = json.loads(metadata_file.read_text())
    # Metadata in a shared directory must belong to the supplied graph.
    if metadata.get("graph", {}).get("filename") != graph_file.name:
        return None
    if metadata["graph"].get("sha256") != _sha256(graph_file):
        raise ValueError(f"Graph checksum does not match {metadata_file}")
    return metadata


def find_cached_graph(cache_dir=None, ncit_version=None) -> Path | None:
    """Find a cached graph without network access, preferring the newest recorded release.

    With no release specified, an unversioned graph is used only if no recorded
    release is available. Unknown graphs are never assigned a guessed release.
    """
    directory = get_cache_dir(cache_dir)
    if ncit_version is not None:
        release = resolve_ncit_version(ncit_version) if ncit_version != "latest" else None
        if release is None:
            raise ValueError("Offline cache lookup requires an exact NCIT release")
        graph = directory / release / GRAPH_FILENAME
        return graph if graph.is_file() else None
    candidates = []
    if directory.is_dir():
        for child in directory.iterdir():
            if re.fullmatch(r"\d{2}\.\d{2}[a-zA-Z]", child.name):
                graph = child / GRAPH_FILENAME
                if graph.is_file() and (child / BUILD_FILENAME).is_file():
                    metadata = read_build_metadata(graph)
                    if metadata and metadata.get("ncit_version") == child.name:
                        candidates.append(graph)
    if candidates:
        return max(candidates, key=lambda path: path.parent.name.lower())
    legacy = directory / GRAPH_FILENAME
    return legacy if legacy.is_file() else None


def _select_ncit_version(cache_dir, ncit_version) -> str:
    """Prefer the newest recorded cache when no release is specified, warning on reuse."""
    if ncit_version is None:
        graph = find_cached_graph(cache_dir)
        if graph is not None:
            metadata = read_build_metadata(graph)
            if metadata and metadata.get("ncit_version"):
                release = resolve_ncit_version(metadata["ncit_version"])
                logging.warning(
                    "No NCIT release specified; using cached release %s. "
                    "Set ncit_version='latest' or --ncit-version latest to check NCI for updates.",
                    release,
                )
                return release
        ncit_version = "latest"
    return resolve_ncit_version(ncit_version)


def _download_source(url: str, destination: Path):
    """Publish only a completely extracted source; leave failed downloads retryable."""
    logging.info("Downloading %s", url)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp_dir:
        archive = Path(temp_dir) / "source.zip"
        with urlopen(url, timeout=120) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
        with ZipFile(archive) as source:
            members = [
                entry
                for entry in source.infolist()
                if not entry.is_dir() and Path(entry.filename).name == destination.name
            ]
            if len(members) != 1:
                raise ValueError(f"Expected one {destination.name} in {url}")
            extracted = Path(temp_dir) / destination.name
            with source.open(members[0]) as input_file, extracted.open("wb") as output:
                shutil.copyfileobj(input_file, output)
        extracted.replace(destination)


def download_ncit(cache_dir=None, ncit_version=None) -> tuple[Path, Path]:
    """Download selected release sources, preferring a recorded cache when unspecified."""
    release = _select_ncit_version(cache_dir, ncit_version)
    directory = get_cache_dir(cache_dir) / release
    directory.mkdir(parents=True, exist_ok=True)
    metadata_file = directory / SOURCES_FILENAME
    previous = json.loads(metadata_file.read_text()) if metadata_file.is_file() else {}
    sources = {}
    for suffix, name in [("OWL", "Thesaurus.owl"), ("FLAT", "Thesaurus.txt")]:
        destination = directory / name
        source = previous.get("sources", {}).get(name)
        if not destination.is_file() or source is None:
            archive = f"Thesaurus_{release}.{suffix}.zip"
            bases = [
                NCIT_BASE_URL,
                f"{NCIT_BASE_URL}/archive/{release}_Release",
                f"{NCIT_BASE_URL}/archive/20{release[:2]}/{release}_Release",
            ]
            for base in bases:
                url = f"{base}/{archive}"
                try:
                    _download_source(url, destination)
                    break
                except HTTPError as error:
                    if error.code != 404:
                        raise
            else:
                raise ValueError(f"NCIT release {release} has no available {suffix} archive")
            source = {"url": url, "sha256": _sha256(destination)}
        if source["sha256"] != _sha256(destination):
            raise ValueError(f"Cached NCIT source checksum mismatch: {destination}")
        if suffix == "OWL" and _owl_version(destination) != release:
            destination.unlink()
            raise ValueError(
                f"Downloaded OWL does not declare the requested NCIT release {release}"
            )
        sources[name] = source
        # Keep successful downloads reusable if the next source fails.
        _write_json(metadata_file, {"ncit_version": release, "sources": sources})
    return directory / "Thesaurus.owl", directory / "Thesaurus.txt"


def ensure_graph_file(cache_dir=None, ncit_version=None) -> Path:
    """Reuse the newest recorded cached graph by default, or prepare the selected release."""
    release = _select_ncit_version(cache_dir, ncit_version)
    root = get_cache_dir(cache_dir)
    directory = root / release
    graph_file = directory / GRAPH_FILENAME
    if graph_file.is_file():
        return graph_file

    import pandas as pd

    from .build_graph_file import CUSTOM_EDGES, load_drug_graph
    from .preprocess_ncit import preprocess_ncit
    from .simplify_ncit import simplify_ncit
    from .util import dump_jsonl

    owl, flat = download_ncit(root, release)
    # Keep partial graphs and intermediate files out of the reusable cache.
    with tempfile.TemporaryDirectory(prefix="build-", dir=directory) as temp_dir:
        staging = Path(temp_dir)
        # The existing simplifier caches triples beside the OWL source.
        # A link keeps that intermediate in staging without copying the large OWL.
        staged_owl = staging / owl.name
        try:
            os.link(owl, staged_owl)
        except OSError:
            shutil.copyfile(owl, staged_owl)
        simplified = staging / "Thesaurus.jsonl.gz"
        preprocessed = staging / "Thesaurus.preprocessed.jsonl.gz"
        result = staging / GRAPH_FILENAME
        logging.info("Building NCIT graph in %s", directory)
        # Preserve the existing JSON encoder's NumPy-array representation.
        # Pandas 3 otherwise infers StringArray, whose unique values serialize as {}.
        with pd.option_context("future.infer_string", False):
            simplify_ncit(staged_owl, flat, simplified)
            preprocess_ncit(simplified, preprocessed)
            dump_jsonl(load_drug_graph(str(preprocessed), CUSTOM_EDGES), str(result))
        try:
            package_version = version("ncit-drug-matching")
        except PackageNotFoundError:
            import tomllib

            project = Path(__file__).parents[2] / "pyproject.toml"
            package_version = (
                tomllib.loads(project.read_text())["tool"]["poetry"]["version"]
                if project.is_file()
                else "unknown"
            )
        metadata = {
            "ncit_version": release,
            "package_version": package_version,
            "built_at": datetime.now(UTC).isoformat(),
            "sources": json.loads((directory / SOURCES_FILENAME).read_text())["sources"],
            "graph": {"filename": GRAPH_FILENAME, "sha256": _sha256(result)},
        }
        # Publish metadata before the graph; the graph is the completion indicator.
        _write_json(directory / BUILD_FILENAME, metadata)
        result.replace(graph_file)
    return graph_file


def main():
    """Print the resolved cache directory or prepare and print the cached graph path."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Download NCIT and build the cached drug graph.")
    parser.add_argument("--cache-dir", help=f"Cache directory (overrides {CACHE_ENV}).")
    parser.add_argument(
        "--print-cache-dir",
        action="store_true",
        help="Print the resolved cache directory without downloading or building anything.",
    )
    parser.add_argument(
        "--ncit-version",
        help="NCIT release or latest (default: newest cached release, otherwise latest).",
    )
    args = parser.parse_args()
    if args.print_cache_dir:
        print(get_cache_dir(args.cache_dir))
        return
    print(ensure_graph_file(args.cache_dir, args.ncit_version))


if __name__ == "__main__":
    main()
