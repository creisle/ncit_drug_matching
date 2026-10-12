import logging
import re
import sqlite3
import time
from functools import lru_cache

import pandas as pd

from .graph import NCItGraph
from .parse_therapy import (
    expand_therapy_aliases,
    generate_ancestors,
    generate_children,
    standardize_therapy_name,
)
from .util import compile_pattern

CACHE_DB = ".drug_matching.sqlite"
CACHE_TABLE = "match_drugs"
TEMP_TABLE = "temp_drug_names_table"


def cache_setup(cache_db_file=CACHE_DB):
    """Open the SQLite matching cache and create its table and indexes if needed."""
    conn = sqlite3.connect(cache_db_file, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute(f"""\
        CREATE TABLE IF NOT EXISTS {CACHE_TABLE} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            drug1 VARCHAR NOT NULL,
            drug2 VARCHAR NOT NULL,
            enforce_combinations INTEGER NOT NULL,
            directional INTEGER NOT NULL,
            no_tree INTEGER NOT NULL,
            ncit_md5 VARCHAR NOT NULL,
            match_status INTEGER NOT NULL,
            last_updated datetime default current_timestamp
        )""")
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{CACHE_TABLE}_ncit_md5 ON {CACHE_TABLE}(ncit_md5);"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{CACHE_TABLE}_ncit_drug1 ON {CACHE_TABLE}(drug1);"
    )
    # conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def db_insert_dataframe(df, table_name, cache_conn, max_retries=10, sleep=1):
    """Append dataframe rows to a SQLite table, retrying when the database is locked."""
    if df.shape[0] == 0:
        return
    try:
        df.to_sql(table_name, cache_conn, if_exists="append", index=False)
    except sqlite3.OperationalError as err:
        if max_retries > 0 and "locked" in str(err):
            logging.debug(f"{err}: retrying up to {max_retries} more times in {sleep} seconds")
            time.sleep(sleep)
            db_insert_dataframe(df, table_name, cache_conn, max_retries - 1)
        else:
            raise err


def getadd_previous_matches(
    df,
    drug_col1: str,
    drug_col2: str,
    ncit: NCItGraph,
    enforce_combinations: bool,
    directional: bool,
    no_tree: bool,
    cache_db_file=CACHE_DB,
    match_status_col="match_status",
) -> pd.DataFrame:
    """Read cached matches for these drug pairs and settings, storing supplied new statuses."""
    md5 = ncit.get_md5checksum()

    df = df.copy()
    df = df.rename(columns={drug_col1: "drug1", drug_col2: "drug2"})
    df["enforce_combinations"] = int(enforce_combinations)
    df["directional"] = int(directional)
    df["no_tree"] = int(no_tree)
    df["ncit_md5"] = md5
    df = df[
        [
            c
            for c in [
                "drug1",
                "drug2",
                "enforce_combinations",
                "directional",
                "no_tree",
                "ncit_md5",
                match_status_col,
            ]
            if c in df.columns
        ]
    ]

    cache_conn = cache_setup(cache_db_file)
    try:
        drugs_df = df[["drug1", "drug2"]].drop_duplicates().dropna(how="any")

        params = [enforce_combinations, no_tree, md5, directional]
        drug1_param_list = drugs_df.drug1.unique().tolist()
        params += drug1_param_list
        drug1_param_list = ", ".join(["?" for _ in drug1_param_list])

        rows = cache_conn.execute(
            f"""\
SELECT * FROM {CACHE_TABLE}
WHERE
    enforce_combinations = ?
    AND no_tree = ?
    AND ncit_md5 = ?
    AND directional = ?
    AND drug1 IN ({drug1_param_list})""",
            params,
        ).fetchall()
        rows = [dict(r) for r in rows]
        result_df = pd.DataFrame.from_records(rows)

        if len(result_df.columns) == 0:
            result_df = pd.DataFrame(columns=["drug1", "drug2", match_status_col])

        result_df = result_df.merge(drugs_df)

        if match_status_col in df.columns:
            result_df["_in_db"] = True
            df = df.merge(result_df[["drug1", "drug2", "_in_db"]], how="left")
            df = df[df._in_db != True]
            df = df.dropna(subset=["drug1", "drug2"], how="any")
            df = df.drop(columns=["_in_db"])
            if df.shape[0] > 0:
                logging.info(f"appending {df.shape[0]} new matches to table")
                db_insert_dataframe(df, CACHE_TABLE, cache_conn)
            result_df.drop(columns=["_in_db"])

        result_df = result_df.rename(columns={"drug1": drug_col1, "drug2": drug_col2})
        return result_df
    finally:
        cache_conn.close()


def is_null(item) -> bool:
    """Return whether a non-iterable value is missing; treat iterable values as non-null."""
    if hasattr(item, "__iter__"):
        return False
    return pd.isnull(item)


@lru_cache(maxsize=4096)
def _standardize_no_codes(name: str):
    """Standardize a therapy into component aliases with NCIT code tokens removed."""
    std_drug_name = standardize_therapy_name(name)

    if not std_drug_name:
        raise ValueError(f"unable to standardize drug name: {name}")
    result = []
    for part in std_drug_name:
        part = {d for d in part if not compile_pattern(r"c\d+", flags=re.IGNORECASE).match(d)}
        result.append(part)
    return result


def _compare_drug_names(drug1: str, drug2: str):
    """Return whether both therapies match component by component through expanded aliases."""
    logging.debug(f"_compare_drug_names: {drug1} vs {drug2}")
    std1 = _standardize_no_codes(drug1)
    std2 = _standardize_no_codes(drug2)

    for part1 in std1:
        matched = False
        for part2 in std2:
            if expand_therapy_aliases(part1) & expand_therapy_aliases(part2):
                matched = True
                break
        if not matched:
            return False
    for part2 in std2:
        matched = False
        for part1 in std1:
            if expand_therapy_aliases(part1) & expand_therapy_aliases(part2):
                matched = True
                break
        if not matched:
            return False
    return True


def check_ncit_code_error(input_name: str, ncit: NCItGraph) -> set[str]:
    """Return embedded NCIT codes whose graph names do not match the supplied therapy name."""
    std_therapy_name = standardize_therapy_name(input_name)
    if not std_therapy_name:
        raise ValueError(f"unable to standardize drug name: {input_name}")
    bad_codes = set()
    matched_codes = set()

    for part in std_therapy_name:
        codes = set()
        names = {input_name}
        for name in part:
            if compile_pattern(r"^c\d+$", flags=re.IGNORECASE).match(name):
                codes.add(name.casefold())
            else:
                names.add(name)

        for code in codes:
            name_match = False

            for name in names:
                for code_name in ncit.code2name.get(code, set()):
                    if _compare_drug_names(name, code_name):
                        name_match = True
                        break
                if name_match:
                    break
            if not name_match:
                bad_codes.add(code)
            else:
                matched_codes.add(code)

    return bad_codes - matched_codes


def match_drugs(
    df,
    drug_col1: str,
    drug_col2: str,
    ncit: NCItGraph,
    enforce_combinations: bool = True,
    directional: bool = False,
    no_tree: bool = False,
    cache_only: bool = False,
    ignore_cache: bool = False,
    store: bool = True,
) -> list[bool | None]:
    """Compare therapy pairs using aliases, graph relationships, and optional cached results.

    Args:
        df: Input dataframe containing the two therapy columns.
        drug_col1: Column containing the first therapy in each pair.
        drug_col2: Column containing the second therapy in each pair.
        ncit: Loaded NCIT graph used for name expansion and graph traversal.
        enforce_combinations: Require every component of a combination to match.
        directional: Require the first therapy to be equal to or broader than the second.
        no_tree: Compare names without graph ancestor or descendant traversal.
        cache_only: Return cached results without calculating missing comparisons.
        ignore_cache: Bypass reading and writing the SQLite matching cache.
        store: Enable reading and writing the SQLite matching cache.

    Returns:
        Match statuses in dataframe row order, with None for unresolved comparisons.
    """
    logging.debug(f"comparing {df.shape[0]} drug pairs (cache_only={cache_only})")
    df = df.copy()

    if store and df.shape[0] and not ignore_cache:
        match_df = getadd_previous_matches(
            df,
            drug_col1=drug_col1,
            drug_col2=drug_col2,
            ncit=ncit,
            enforce_combinations=enforce_combinations,
            directional=directional,
            no_tree=no_tree,
            cache_db_file=CACHE_DB,
        )
        match_df["match_status"] = match_df["match_status"].astype(bool)
        df = df.merge(
            match_df[[drug_col1, drug_col2, "match_status"]].drop_duplicates(),
            how="left",
            validate="many_to_one",
        )
    else:
        df["match_status"] = None
    counts_df = df[(~df[drug_col1].isna()) & (~df[drug_col2].isna())]
    previous_matches = counts_df[~counts_df.match_status.isna()].shape[0]
    expected_comparisons = counts_df.shape[0]
    logging.debug(f"{previous_matches} / {expected_comparisons} previously matched pairs")
    if previous_matches == expected_comparisons:
        return df["match_status"].tolist()
    # standardize drug names
    df["std1"] = df[drug_col1].map(standardize_therapy_name)
    df["std2"] = df[drug_col2].map(standardize_therapy_name)

    DRUG_DISAMBIG = {"more_specific_terms": {}, "less_specific_terms": {}}
    # get all drugs in one list
    drug_list = set()
    for std_name in (
        df[df.match_status.isna()]["std1"].dropna().tolist()
        + df[df.match_status.isna()]["std2"].dropna().tolist()
    ):
        for termset in std_name:
            drug_list.update(termset)

    parent_terms = {}
    child_terms = {}
    aliases = {}
    for drug in drug_list:
        # expand drug alias terms
        if drug not in aliases:
            aliases[drug] = expand_therapy_aliases({drug})
        if not no_tree:
            # get drug child terms and parent terms
            parents = set()
            children = set()
            for alias in aliases[drug]:
                if compile_pattern(r"^c\d+$").match(alias):
                    # we have a local copy of NCiT so no need to fetch from gkb as well
                    continue
                if alias not in DRUG_DISAMBIG["more_specific_terms"]:
                    DRUG_DISAMBIG["more_specific_terms"][alias] = set()

                if alias not in DRUG_DISAMBIG["less_specific_terms"]:
                    DRUG_DISAMBIG["less_specific_terms"][alias] = set()

                children.update(DRUG_DISAMBIG["more_specific_terms"][alias])
                parents.update(DRUG_DISAMBIG["less_specific_terms"][alias])
                parents.update(generate_ancestors(alias))
                children.update(generate_children(alias))
            parents.update(ncit.less_specific(aliases[drug]))
            parent_terms[drug] = parents
            child_terms[drug] = children

        # aliases[drug] = ncit.expand_terms(aliases[drug])

    for drug in parent_terms:
        parent_terms[drug] = expand_therapy_aliases(parent_terms[drug])

    def _compare_row(drug1_std, drug2_std):
        """Compare one pair of standardized therapy combinations using the surrounding graph mappings."""
        drug1_matches = []
        for drug1 in drug1_std:
            matched = False

            drug1_alias_terms = ncit.expand_terms(set().union(*[aliases[d] for d in drug1]))
            drug1_kids = set().union(*[child_terms.get(d, set()) for d in drug1])
            drug1_parents = set().union(*[parent_terms.get(d, set()) for d in drug1])

            for drug2 in drug2_std:
                drug2_alias_terms = ncit.expand_terms(set().union(*[aliases[d] for d in drug2]))
                drug2_kids = set().union(*[child_terms.get(d, set()) for d in drug2])
                drug2_parents = set().union(*[parent_terms.get(d, set()) for d in drug2])

                if no_tree:
                    matched = drug1_alias_terms & drug2_alias_terms
                elif directional:
                    matched = (
                        drug1_alias_terms & drug2_alias_terms
                        or drug2_parents & drug1_alias_terms
                        or drug1_kids & drug2_alias_terms
                    )
                else:
                    matched = (
                        drug1_alias_terms & drug2_alias_terms
                        or drug1_kids & drug2_alias_terms
                        or drug2_kids & drug1_alias_terms
                        or drug1_parents & drug2_alias_terms
                        or drug2_parents & drug1_alias_terms
                    )

                if matched:
                    break
            if not matched and enforce_combinations:
                return False
            drug1_matches.append(bool(matched))

        drug2_matches = []
        for drug2 in drug2_std:
            matched = False
            drug2_alias_terms = ncit.expand_terms(set().union(*[aliases[d] for d in drug2]))
            drug2_kids = set().union(*[child_terms.get(d, set()) for d in drug2])
            drug2_parents = set().union(*[parent_terms.get(d, set()) for d in drug2])

            for drug1 in drug1_std:
                drug1_alias_terms = ncit.expand_terms(set().union(*[aliases[d] for d in drug1]))
                drug1_kids = set().union(*[child_terms.get(d, set()) for d in drug1])
                drug1_parents = set().union(*[parent_terms.get(d, set()) for d in drug1])

                if no_tree:
                    matched = drug1_alias_terms & drug2_alias_terms
                elif directional:
                    matched = (
                        drug1_alias_terms & drug2_alias_terms
                        or drug2_parents & drug1_alias_terms
                        or drug1_kids & drug2_alias_terms
                    )
                else:
                    matched = (
                        drug1_alias_terms & drug2_alias_terms
                        or drug1_kids & drug2_alias_terms
                        or drug2_kids & drug1_alias_terms
                        or drug1_parents & drug2_alias_terms
                        or drug2_parents & drug1_alias_terms
                    )
                if matched:
                    break
            if not matched and enforce_combinations:
                return False
            drug2_matches.append(bool(matched))

        if not enforce_combinations:
            return bool(sum(drug1_matches) > 0 and sum(drug2_matches) > 0)

        return True

    expanded_children = set()
    result = []
    new_match = 0
    # expanding children alias terms is the most expensive action so this loop is modified to only perform it when required and not for easy matches
    for _, row in df.iterrows():
        if not pd.isnull(row["match_status"]):
            result.append(row["match_status"])
            continue
        if is_null(row["std1"]) or is_null(row["std2"]):
            result.append(None)
            continue
        comp = _compare_row(row["std1"], row["std2"])
        if not no_tree:
            if not comp:
                # try expanding the children of drug1 first since drug1 must be a parent of drug2 if directionality is implied
                for termset in row["std1"]:
                    for drug in termset:
                        if drug not in expanded_children:
                            child_terms[drug] = expand_therapy_aliases(
                                ncit.more_specific(aliases[drug])
                            )
                            expanded_children.add(drug)
                comp = _compare_row(row["std1"], row["std2"])
                # if directionality is not implied then we must also expand the children of the second drug
                if not directional:
                    for termset in row["std2"]:
                        for drug in termset:
                            if drug not in expanded_children:
                                child_terms[drug] = expand_therapy_aliases(
                                    ncit.more_specific(aliases[drug])
                                )
                                expanded_children.add(drug)
                    comp = _compare_row(row["std1"], row["std2"])
        if comp is not None:
            new_match += 1
        result.append(comp)
    df["match_status"] = result
    if store and not ignore_cache:
        getadd_previous_matches(
            df,
            drug_col1=drug_col1,
            drug_col2=drug_col2,
            ncit=ncit,
            enforce_combinations=enforce_combinations,
            directional=directional,
            no_tree=no_tree,
            cache_db_file=CACHE_DB,
        )
    return result


def graph_match_drugs(
    df,
    drug_col1: str,
    drug_col2: str,
    ncit: NCItGraph,
    enforce_combinations: bool = True,
    directional: bool = False,
    no_tree: bool = False,
) -> list[bool | None]:
    """Compare therapy pairs using names and graph relationships without the SQLite cache.

    Args:
        enforce_combinations: Require every component of a combination to match.
        directional: Require the first therapy to be equal to or broader than the second.
        no_tree: Compare names without graph ancestor or descendant traversal.

    Returns:
        Match statuses in dataframe row order, with None for unresolved comparisons.
    """
    df = df.copy()

    # standardize drug names
    df["std1"] = df[drug_col1].map(standardize_therapy_name)
    df["std2"] = df[drug_col2].map(standardize_therapy_name)

    # get all drugs in one list
    drug_list = set()
    for std_name in df["std1"].dropna().tolist() + df["std2"].dropna().tolist():
        for termset in std_name:
            drug_list.update(termset)

    parent_terms = {}
    child_terms = {}
    aliases = {}
    for drug in drug_list:
        # expand drug alias terms
        if drug not in aliases:
            aliases[drug] = expand_therapy_aliases({drug})
        if not no_tree:
            # get drug child terms and parent terms
            parents = set()
            children = set()
            for alias in aliases[drug]:
                if compile_pattern(r"^c\d+$").match(alias):
                    # we have a local copy of NCiT so no need to fetch from gkb as well
                    continue

                parents.update(generate_ancestors(alias))
                children.update(generate_children(alias))
            parents.update(ncit.less_specific(aliases[drug]))
            parent_terms[drug] = parents
            child_terms[drug] = children

        # aliases[drug] = ncit.expand_terms(aliases[drug])

    for drug in parent_terms:
        parent_terms[drug] = expand_therapy_aliases(parent_terms[drug])

    def _compare_row(drug1_std, drug2_std):
        """Compare one pair of standardized therapy combinations using the surrounding graph mappings."""
        drug1_matches = []
        for drug1 in drug1_std:
            matched = False

            drug1_alias_terms = ncit.expand_terms(set().union(*[aliases[d] for d in drug1]))
            drug1_kids = set().union(*[child_terms.get(d, set()) for d in drug1])
            drug1_parents = set().union(*[parent_terms.get(d, set()) for d in drug1])

            for drug2 in drug2_std:
                drug2_alias_terms = ncit.expand_terms(set().union(*[aliases[d] for d in drug2]))
                drug2_kids = set().union(*[child_terms.get(d, set()) for d in drug2])
                drug2_parents = set().union(*[parent_terms.get(d, set()) for d in drug2])

                if no_tree:
                    matched = drug1_alias_terms & drug2_alias_terms
                elif directional:
                    matched = (
                        drug1_alias_terms & drug2_alias_terms
                        or drug2_parents & drug1_alias_terms
                        or drug1_kids & drug2_alias_terms
                    )
                else:
                    matched = (
                        drug1_alias_terms & drug2_alias_terms
                        or drug1_kids & drug2_alias_terms
                        or drug2_kids & drug1_alias_terms
                        or drug1_parents & drug2_alias_terms
                        or drug2_parents & drug1_alias_terms
                    )

                if matched:
                    break
            if not matched and enforce_combinations:
                return False
            drug1_matches.append(bool(matched))

        drug2_matches = []
        for drug2 in drug2_std:
            matched = False
            drug2_alias_terms = ncit.expand_terms(set().union(*[aliases[d] for d in drug2]))
            drug2_kids = set().union(*[child_terms.get(d, set()) for d in drug2])
            drug2_parents = set().union(*[parent_terms.get(d, set()) for d in drug2])

            for drug1 in drug1_std:
                drug1_alias_terms = ncit.expand_terms(set().union(*[aliases[d] for d in drug1]))
                drug1_kids = set().union(*[child_terms.get(d, set()) for d in drug1])
                drug1_parents = set().union(*[parent_terms.get(d, set()) for d in drug1])

                if no_tree:
                    matched = drug1_alias_terms & drug2_alias_terms
                elif directional:
                    matched = (
                        drug1_alias_terms & drug2_alias_terms
                        or drug2_parents & drug1_alias_terms
                        or drug1_kids & drug2_alias_terms
                    )
                else:
                    matched = (
                        drug1_alias_terms & drug2_alias_terms
                        or drug1_kids & drug2_alias_terms
                        or drug2_kids & drug1_alias_terms
                        or drug1_parents & drug2_alias_terms
                        or drug2_parents & drug1_alias_terms
                    )
                if matched:
                    break
            if not matched and enforce_combinations:
                return False
            drug2_matches.append(bool(matched))

        if not enforce_combinations:
            return bool(sum(drug1_matches) > 0 and sum(drug2_matches) > 0)

        return True

    expanded_children = set()
    result = []
    new_match = 0
    # expanding children alias terms is the most expensive action so this loop is modified to only perform it when required and not for easy matches
    for _, row in df.iterrows():
        if is_null(row["std1"]) or is_null(row["std2"]):
            result.append(None)
            continue
        comp = _compare_row(row["std1"], row["std2"])
        if not no_tree:
            if not comp:
                # try expanding the children of drug1 first since drug1 must be a parent of drug2 if directionality is implied
                for termset in row["std1"]:
                    for drug in termset:
                        if drug not in expanded_children:
                            child_terms[drug] = expand_therapy_aliases(
                                ncit.more_specific(aliases[drug])
                            )
                            expanded_children.add(drug)
                comp = _compare_row(row["std1"], row["std2"])
                # if directionality is not implied then we must also expand the children of the second drug
                if not directional:
                    for termset in row["std2"]:
                        for drug in termset:
                            if drug not in expanded_children:
                                child_terms[drug] = expand_therapy_aliases(
                                    ncit.more_specific(aliases[drug])
                                )
                                expanded_children.add(drug)
                    comp = _compare_row(row["std1"], row["std2"])
        if comp is not None:
            new_match += 1
        result.append(comp)
    df["match_status"] = result
    return result
