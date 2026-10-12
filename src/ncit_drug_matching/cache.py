"""Download NCIT source files and prepare the package's cached drug graph."""

import argparse
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

NCIT_BASE_URL = "https://evs.nci.nih.gov/ftp1/NCI_Thesaurus"
CACHE_ENV = "NCIT_DRUG_MATCHING_CACHEDIR"
GRAPH_FILENAME = "Thesaurus.preprocessed.graph.jsonl.gz"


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


def download_ncit(cache_dir=None) -> tuple[Path, Path]:
    """Download missing OWL and FLAT files, reusing existing cached sources."""
    directory = get_cache_dir(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    owl = directory / "Thesaurus.owl"
    flat = directory / "Thesaurus.txt"
    for archive, destination in [("Thesaurus.OWL.zip", owl), ("Thesaurus.FLAT.zip", flat)]:
        if not destination.is_file():
            _download_source(f"{NCIT_BASE_URL}/{archive}", destination)
    return owl, flat


def ensure_graph_file(cache_dir=None) -> Path:
    """Return the cached graph, downloading and building it on first use."""
    directory = get_cache_dir(cache_dir)
    graph_file = directory / GRAPH_FILENAME
    if graph_file.is_file():
        return graph_file

    import pandas as pd

    from .build_graph_file import CUSTOM_EDGES, load_drug_graph
    from .preprocess_ncit import preprocess_ncit
    from .simplify_ncit import simplify_ncit
    from .util import dump_jsonl

    owl, flat = download_ncit(directory)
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
    args = parser.parse_args()
    if args.print_cache_dir:
        print(get_cache_dir(args.cache_dir))
        return
    print(ensure_graph_file(args.cache_dir))


if __name__ == "__main__":
    main()
