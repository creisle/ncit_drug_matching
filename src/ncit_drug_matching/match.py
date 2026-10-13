import logging
import re
from functools import lru_cache

import pandas as pd

from .graph import NCItGraph
from .parse_therapy import (
    StandardizedTherapy,
    TherapyComponent,
    expand_therapy_aliases,
    generate_ancestors,
    generate_children,
    standardize_therapy_name,
)
from .util import compile_pattern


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
    for component in std_drug_name.components:
        part = {
            d
            for d in component.aliases
            if not compile_pattern(r"c\d+", flags=re.IGNORECASE).match(d)
        }
        result.append(TherapyComponent(frozenset(part), component.optional))
    return StandardizedTherapy(tuple(result), std_drug_name.allow_additional_components)


def _compare_drug_names(drug1: str, drug2: str):
    """Return whether both therapies match component by component through expanded aliases."""
    logging.debug(f"_compare_drug_names: {drug1} vs {drug2}")
    std1 = _standardize_no_codes(drug1)
    std2 = _standardize_no_codes(drug2)

    for component1 in std1.components:
        if component1.optional:
            continue
        part1 = component1.aliases
        matched = False
        for component2 in std2.components:
            part2 = component2.aliases
            if expand_therapy_aliases(part1) & expand_therapy_aliases(part2):
                matched = True
                break
        if not matched:
            return False
    for component2 in std2.components:
        if component2.optional:
            continue
        part2 = component2.aliases
        matched = False
        for component1 in std1.components:
            part1 = component1.aliases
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

    for component in std_therapy_name.components:
        part = component.aliases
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
        for component in std_name.components:
            drug_list.update(component.aliases)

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
        enforce_drug1 = enforce_combinations and not drug2_std.allow_additional_components
        enforce_drug2 = enforce_combinations and not drug1_std.allow_additional_components
        drug1_matches = []
        for component1 in drug1_std.components:
            if component1.optional and enforce_drug1:
                continue
            drug1 = component1.aliases
            matched = False

            drug1_alias_terms = ncit.expand_terms(set().union(*[aliases[d] for d in drug1]))
            drug1_kids = set().union(*[child_terms.get(d, set()) for d in drug1])
            drug1_parents = set().union(*[parent_terms.get(d, set()) for d in drug1])

            for component2 in drug2_std.components:
                drug2 = component2.aliases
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
            if not matched and enforce_drug1:
                return False
            drug1_matches.append(bool(matched))

        drug2_matches = []
        for component2 in drug2_std.components:
            if component2.optional and enforce_drug2:
                continue
            drug2 = component2.aliases
            matched = False
            drug2_alias_terms = ncit.expand_terms(set().union(*[aliases[d] for d in drug2]))
            drug2_kids = set().union(*[child_terms.get(d, set()) for d in drug2])
            drug2_parents = set().union(*[parent_terms.get(d, set()) for d in drug2])

            for component1 in drug1_std.components:
                drug1 = component1.aliases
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
            if not matched and enforce_drug2:
                return False
            drug2_matches.append(bool(matched))

        return any(drug1_matches) and any(drug2_matches)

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
                for component in row["std1"].components:
                    for drug in component.aliases:
                        if drug not in expanded_children:
                            child_terms[drug] = expand_therapy_aliases(
                                ncit.more_specific(aliases[drug])
                            )
                            expanded_children.add(drug)
                comp = _compare_row(row["std1"], row["std2"])
                # if directionality is not implied then we must also expand the children of the second drug
                if not directional:
                    for component in row["std2"].components:
                        for drug in component.aliases:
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
