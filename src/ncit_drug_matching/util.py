import json
import logging
import os
import re
import subprocess
from functools import lru_cache
from uuid import UUID

import numpy as np
import pandas as pd


@lru_cache(maxsize=4096)
def compile_pattern(patt, **kwargs):
    """Compile and cache a regular expression using the supplied flags."""
    return re.compile(patt, **kwargs)


def read_jsonl(
    *files, add_filename=False, required_columns: list[str] | None = None, quiet=False, **kwargs
) -> pd.DataFrame:
    """Read and concatenate JSONL files, optionally validating columns and recording source paths."""
    dfs = []
    for filename in files:
        if not os.path.exists(filename):
            raise FileNotFoundError(filename)
    for filename in files:
        if not quiet:
            logging.info(f"reading: {filename}")
        df = pd.read_json(filename, lines=True, dtype=False, **kwargs)
        if required_columns and df.shape[0] > 0:
            for col in required_columns:
                assert col in df.columns, f"file {filename} is missing required column: {col}"
        if add_filename:
            df["filename"] = filename
        dfs.append(df)
    return pd.concat(dfs).reset_index(drop=True)


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        """Convert NumPy values, sets, UUIDs, and supported objects into JSON-compatible values."""
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, set):
            return list(o)
        if isinstance(o, UUID):
            return str(o)
        try:
            if np.isnan(o):
                return None
        except TypeError:
            pass
        try:
            return o.to_json()
        except AttributeError:
            pass

        if hasattr(o, "__dict__"):
            return o.__dict__
        try:
            return dict(o)
        except TypeError:
            pass
        return super().default(o)


def dump_records(df) -> "list[dict]":
    """Return dataframe records with missing scalar values replaced by None."""
    df = df.astype(object).where(pd.notnull(df), None)
    records = df.to_dict("records")
    return records


def dump_json_to_str(o):
    """Serialize a value as JSON with sorted keys and support for NumPy values."""
    return json.dumps(o, sort_keys=True, cls=NpEncoder)


def dump_jsonl(df, filename):
    """Write dataframe records as JSONL, compressing with gzip for filenames ending in .gz."""
    records = dump_records(df)
    if filename.endswith(".gz"):
        jsonl_output = filename[:-3]
    else:
        jsonl_output = filename
    logging.info(f"writing: {jsonl_output}")
    if not os.path.exists(os.path.dirname(filename)) and os.path.dirname(filename) not in {"", "."}:
        os.makedirs(os.path.dirname(filename))
    with open(jsonl_output, "w") as fh:
        rows = []
        for record in records:
            try:
                rows.append(dump_json_to_str(record))
            except TypeError as err:
                logging.error(f"failed to JSON serialize the following record: {record}")
                raise err
        fh.write("\n".join(rows) + "\n")
    if filename.endswith(".gz"):
        if os.path.exists(filename):
            os.remove(filename)
        logging.info(f"compressing {jsonl_output}")
        subprocess.check_call(["gzip", "-n", jsonl_output])
