import itertools
import logging
import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
from anyascii import anyascii


@dataclass(frozen=True)
class TherapyComponent:
    """Aliases for one therapy component and whether its inclusion is optional."""

    aliases: frozenset[str]
    optional: bool = False


@dataclass(frozen=True)
class StandardizedTherapy:
    """Parsed therapy components and whether a broad regimen permits additional drugs."""

    components: tuple[TherapyComponent, ...]
    allow_additional_components: bool = False


TERM_PATT = r"([^[;,()+[\]]|\d\+)+"
CODE_PATT = r"(\w+|[a-z0-9]+[a-z0-9-]+[a-z0-9]+)"
STOP_TERMS = {
    "class",
    "broad",
    "targeted",
    "",
    "-",
    "context dependent",
    "trial",
    "trials",
    "trial context",
    "preclinical",
    "selective",
    " ",
    "multiple",
    "alone",
}

# these should likely be updated at the report itself to use a proper ontology term
# includes typo fixes
HARDCODED_SYNONYMS = {
    "Anti-IGF_1_2_Monoclonal_Antibody_MEDI-573": "Anti-IGF1/2 Monoclonal Antibody MEDI-573",  # seems like NCIT renamed these at some point (and added all the weird characters?)
    "anti-PD-1": "PD-1 antibody",
    "anti-pd-1/anti-vegf bispecific antibody ak112": "Anti-PD-1/VEGF Bispecific Antibody AK112",
    "autologous mage-a4 c1032 tcr-modified t cells": "Autologous Genetically-modified MAGE-A4 C1032 T Cells",
    "ca9 inhibitor": "CAIX inhibitor",
    "cancer vaccine ELI-002 7P": "AMP KRAS Vaccine ELI-002",
    "cldn6 targeted agent sail66": "SAIL66",
    "edfr tki": "EGFR Tyrosine Kinase Inhibitor",
    "Erlotinib/Bevacizumab": "Bevacizumab/Erlotinib",  # some assumptions here about the intent of the analyst from discussions with melissa
    "ESR1 Inhibitor": "ER Inhibitor",
    "fgfr4 inhibitor blu-554": "Fibroblast Growth Factor Receptor 4 Inhibitor BLU-554",  # if these issues persist, could automatically alias full gene name -> gene symbol in drug names
    "FGFR4 inhibitor fisogatinib": "fisogatinib",
    "HPV16 E6 E7 vaccine (RNA, DNA, peptide)": "HPV16 E6/7 Vaccine",
    "immune checkpoint blockade": "immune checkpoint blockade therapy",
    "KRAS degrader ASP3082": "ASP3082",
    "pan-HER kinase inhibitor": "Pan-ErbB Inhibitor",
    "PIK3CB inhibitor": "PI3K-beta Inhibitor",
    "platinum based therapies": "Platinum-Based Chemotherapeutic Agent",
    "Platinum chemotherapy": "Platinum-Based Chemotherapeutic Agent",
    "raf/mek serine/threonine kinase inhibitor ro5126766": "Avutometinib",
    "RTK inhibitor": "Receptor Tyrosine Kinase Inhibitor",
    "small molecule corrector PC14586": "PC14586",
    "sos1:kras interaction inhibitor MRTX0902": "MRTX0902",
    "Taxane Chemotherapy": "Taxanes",
    "Trifluorothymidine": "Triflorothymidine",  # american spelling?
    "WNT signaling inhibitor": "WNT signaling pathway inhibitor",
    "aurk inhibitor": "Aurora Kinase Inhibitor",
    "anti her3 mabs": "anti-HER3 monoclonal antibody",
}
HARDCODED_SYNONYMS_CF = {c.casefold(): v.casefold() for c, v in HARDCODED_SYNONYMS.items()}

# There are a few genes where the older gene symbol is more commonly used
COMMON_GENE_ALIASES_USED = {
    "ERBB3": "HER3",
    "ERBB2": "HER2",
    "PDL1": "CD274",
    "PIK3CA": "PI3K-alpha",
    "PIK3CB": "PI3K-beta",
    "MAP2K1": "MEK1",
    "MAP2K2": "MEK2",
}
COMMON_GENE_ALIASES_USED.update({v: k for k, v in COMMON_GENE_ALIASES_USED.items()})
COMMON_GENE_ALIASES_USED = {k.casefold(): v.casefold() for k, v in COMMON_GENE_ALIASES_USED.items()}

AGENT_TYPES = [
    "inhibitor",
    "agonist",
    "antagonist",
    "degrader",
    "analog",
    "protac",
    "antibody",
    "modulator",
]

# only need to list those that are not directly part of the name
PATHWAY_TARGETS = {
    "pi3k": ["PIK3CA"],
    "wnt": ["SHP2", "CTNNB1", "b-Catenin", "beta-Catenin"],
    "mapk": ["RAS", "RAF", "MEK", "MAP2K", "ERK"],
    "igf": ["IGF", "IGF1R", "IGF receptor"],
}

TARGETED_RE = re.compile(r"\b(targeted|directed|targeting)\b")


# AGENT_CODE_PATT = re.compile(
#     r".*(" + r"|".join(AGENT_TYPES) + r") (?P<code>[a-z][a-z0-9-]{3,}[a-z0-9])$"
# )

# Precompiled regexes
ANTI_SPACE_RE = re.compile(r"\banti\s")
MUTANT_SPECIFIC_RE = re.compile(r"\bmutant[- ](selective|specific)")
MONOTHERAPY_RE = re.compile(r"\smonotherapy$")
INHIBITOR_CODE_RE = re.compile(r"^\S+ inhibitor ([a-z]+\d{4,})$")
GENE_HYPEN_RE = re.compile(r"^([a-z]{3,}-\d+)\s(inhibit|antibody)")
ALPHA_BETA_DELTA_RE = re.compile(r"([- ]?(alpha|beta|delta))\b")
ANTIBODIES_RE = re.compile(r"\bantibodies\b")
VACCINES_RE = re.compile(r"\bvaccines\b")
TRAILING_S_RE = re.compile(r"[^aeiou]s$")
AGENT_CODE_RE = re.compile(
    r".*(?:" + "|".join(AGENT_TYPES) + r") (?P<code>[a-z][a-z0-9-]{,3}\d{3,})$"
)
# for our purproses we treat these as equivalent and standardize them all down to simply inhibitor
REGIMEN_SUFFIX = re.compile(
    r"(?P<pathway>pathway[- ](directed|targeted|targeting))?(?P<regimen> (options?|approaches|strategy|strategies|combinations?|regimen))$"
)

INHIBIT_SUFFIX_RE = re.compile(
    r"(\s+(inhibitors?|inhibition|((targeted|targeting|directed) (therapy|therapies|agents?))))( trial)?"
    r"(?P<regimen> (options?|approaches|strategy|strategies|combinations?|regimen))?$"
)
ANTI_GENE_RE = re.compile(r"^anti[- ](?P<gene>[a-z][a-z0-9-]*[a-z0-9])[- ](?P<suffix>\w+)$")
SIGNALING_PATHWAY_RE = re.compile(
    r"^(?P<prefix>((?!receptor).)*[-\s])((receptor )?(signaling pathway|signaling|pathway))(?P<suffix> inhibit.*)$"
)
HPV_RE = re.compile(r"^(hpv\d+ e\d+/)(\d+)")
MD_BOLD_RE = re.compile(r"^\s*\*\*\s*(.+)\s*\*\*\s*$")

GENE_ALIAS_RES = [
    (re.compile(rf"\b{re.escape(gene)}\b"), gene, alias)
    for gene, alias in COMMON_GENE_ALIASES_USED.items()
]


@lru_cache(maxsize=4096)
def normalize_term(input_term):
    """Normalize therapy suffixes, gene spellings, vaccine names, and pathway terminology."""
    term = ANTI_SPACE_RE.sub("anti-", input_term)
    term = MUTANT_SPECIFIC_RE.sub("mutant-specific", term)
    term = MONOTHERAPY_RE.sub("", term)
    term = TARGETED_RE.sub("targeted", term)
    m = INHIBIT_SUFFIX_RE.search(term)
    if m:
        term = term[: -len(m.group(0))]
        if m.group("regimen"):
            term += " inhibitor regimen"
        else:
            term += " inhibitor"

    term = ANTIBODIES_RE.sub("antibody", term)
    term = VACCINES_RE.sub("vaccine", term)
    m = HPV_RE.search(term)
    if m:
        term = m.group(1) + "e" + m.group(2) + term[len(m.group(0)) :]
    m = GENE_HYPEN_RE.search(term)
    if m:
        term = m.group(1).replace("-", "") + term[len(m.group(1)) :]
    if TRAILING_S_RE.search(term):
        term = term[:-1]

    m = SIGNALING_PATHWAY_RE.match(term)
    if m:
        term = m.group("prefix") + "pathway" + m.group("suffix")
    # logging.debug(f"normalize_term({input_term}) -> {term}")
    return term


@lru_cache(maxsize=4096)
def _variants_for_term(term: str) -> set[str]:
    """Generate direct aliases using known synonyms, gene aliases, and textual normalization."""
    out = set()
    term = term.casefold()

    # hardcoded exact synonyms
    alias = HARDCODED_SYNONYMS_CF.get(term)
    if alias:
        out.add(alias)

    # gene aliases
    for patt, gene, alias in GENE_ALIAS_RES:
        if gene in term:
            out.add(patt.sub(alias, term))

    # textual normalizations
    out.add(normalize_term(term))
    out.add(term.replace(":p.", " "))
    out.add(term.replace(":p.", " p."))

    if term.endswith(" combination"):
        out.add(term[: -len(" combination")])

    m = INHIBITOR_CODE_RE.match(term)
    if m:
        out.add(m.group(1).casefold())

    if "-" in term and "(" not in term:
        out.add(term.replace("-", " "))

    out.add(ALPHA_BETA_DELTA_RE.sub(r"-\2", term))
    out.add(ALPHA_BETA_DELTA_RE.sub(r"\2", term))
    out.add(ALPHA_BETA_DELTA_RE.sub(r" \2", term))

    # for agent in AGENT_TYPES:
    #     suffix = f"{agent} therapy"
    #     if term.endswith(suffix):
    #         out.add(term[: -len(" therapy")])

    m = AGENT_CODE_RE.match(term)
    if m:
        out.add(m.group("code").casefold())

    m = ANTI_GENE_RE.match(term)
    if m:
        out.add(f"{m.group('gene').casefold()} targeted {m.group('suffix').casefold()}")

    # m = SIGNALING_PATHWAY_RE.match(term)
    # if m:
    #     out.add(m.group(1) + "pathway" + m.group(3))
    # logging.debug(f"_variants_for_term({term}) -> {out}")
    return out


@lru_cache(maxsize=4096)
def _expand_therapy_aliases(input_term: str) -> set[str]:
    # logging.debug(f"_expand_therapy_aliases: {input_term}")
    """Expand a therapy term transitively through alias rules, excluding stop terms."""
    if not isinstance(input_term, str):
        raise TypeError("input_term must be a string")

    seen = set()
    queue = deque([input_term.casefold().strip()])

    while queue:
        term = queue.popleft()
        if not term or term in seen:
            continue
        seen.add(term)

        for variant in _variants_for_term(term):
            if variant not in seen:
                queue.append(variant)

    result = seen - STOP_TERMS
    # logging.debug(f"_expand_therapy_aliases({input_term}) -> {result}")
    return result


def expand_therapy_aliases(input_terms: Iterable[str]) -> set[str]:
    """Return the union of expanded aliases for a collection of therapy terms."""
    result = set()
    for term in input_terms:
        result.update(_expand_therapy_aliases(term))
    return result


@lru_cache(maxsize=4096)
def _compile_pattern(patt, **kwargs):
    """Compile and cache a regular expression using the supplied flags."""
    return re.compile(patt, **kwargs)


def _strip_qualifiers(name: str) -> str:
    """Remove a leading treatment-intent qualifier and terminal format or trial labels."""
    name = _compile_pattern(r"^(?:palliative\s+)+(?=\S)", flags=re.IGNORECASE).sub("", name.strip())
    return (
        _compile_pattern(
            r"(?:\s+(?:tablets?|capsules?|(?:clinical\s+)?trial))+(?=\s*(?:\[[^\[\]]+\])?\s*$)",
            flags=re.IGNORECASE,
        )
        .sub("", name)
        .strip()
    )


def standardize_single_drug_name(name) -> set[str]:
    """Extract normalized names and identifiers for one drug or therapy class."""
    logging.debug(f"standardize_single_drug_name: {name!r}")
    name = _strip_qualifiers(name)
    if " + " in name:
        raise AssertionError(f"combination not single drug: {name}")

    if name.startswith("**") and name.endswith("**"):
        return standardize_single_drug_name(name[2:-2])

    # drug [code]
    m = _compile_pattern(r"^(?P<name>[^[]+)\s*\[(?P<code>" + CODE_PATT + r")\]$").match(name)
    if m:
        return standardize_single_drug_name(m.group("name")) | {m.group("code")}

    # m = _compile_pattern(r"^(.+)\s\[(c\d+)\]\s*$").match(name)
    # if m:
    #     return standardize_single_drug_name(m.group(1)) | standardize_single_drug_name(m.group(2))
    name = _strip_qualifiers(_compile_pattern(r"^e\.g\.,?").sub("", name))
    name = _compile_pattern(r"\s\s+").sub(" ", name)
    if _compile_pattern(r"^immune checkpoint inhibit(ion|or|ors)$").match(name):
        return {"immune checkpoint inhibitor"}
    if _compile_pattern(r"([A-Z]+i)$").match(name):
        return {name[:-1] + " inhibitor"}

    # fix older gene separated by hypens instead of / for pathway therapies
    m = _compile_pattern(
        r"^(?P<genes>m?[A-Z0-9]{3,}(-m?[A-Z0-9]{3,})+)(?P<suffix>( (signalling|pathway|targeted|therapy))+)$"
    ).match(name)
    if m:
        return standardize_single_drug_name(
            "/".join(m.group("genes").split("-")) + m.group("suffix")
        )

    for suffix, repl in [
        ("-based combinations", " regimen"),
        ("-based strategies", " regimen"),
        ("-based strategy", " regimen"),
        # ("trial options", ""),
        ("monotherapy", ""),
        # ("combinations", "regimen"),
        # ("combination", "regimen"),
        # ("strategies", "regimen"),
        # ("strategy", "regimen"),
        ("inhibition", "inhibitor"),
        ("targeting", "targeted therapy"),
        ("-based", " regimen"),
        ("inhibitors", "inhibitor"),
        ("antibodies", "antibody"),
        ("therapy targeted therapy", "therapy"),
        ("targeted therapy", "inhibitor"),
        ("targeted therapies", "inhibitor"),
        ("-class", ""),
        (" class", ""),
        ("antibody therapy", "antibody"),
        # ("inhibition regimen", "inhibitor regimen"),
    ]:
        if name.lower().endswith(suffix):
            name = (name[: len(name) - len(suffix)] + repl).strip()

    m = INHIBIT_SUFFIX_RE.search(name)
    if m:
        name = name[: -len(m.group(0))]
        if m.group("regimen"):
            name += " inhibitor regimen"
        else:
            name += " inhibitor"

    m = REGIMEN_SUFFIX.search(name)
    if m:
        if m.group("pathway"):
            name = REGIMEN_SUFFIX.sub(" pathway inhibitor regimen", name)
        else:
            name = REGIMEN_SUFFIX.sub(" regimen", name)

    for prefix, repl in [("multiple ", "")]:
        if name.startswith(prefix):
            name = (repl + name[len(prefix) :]).strip()

    # A parenthesized target alias shares the following therapy suffix.
    m = _compile_pattern(
        r"^(?P<target>[\w-]+(?:\([^()]+\))?)\s+\((?P<alias>[\w-]+)\)"
        r"\s+(?P<suffix>(?:pathway\s+)?inhibitor(?:\s+regimen)?)$",
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        return standardize_single_drug_name(
            m.group("target") + " " + m.group("suffix")
        ) | standardize_single_drug_name(m.group("alias") + " " + m.group("suffix"))

    # split by brackets first
    m = _compile_pattern(r"^(.+)\s+\(((.+\s.+)|[^()]+)\)\s*$").match(name)
    if m:
        # make sure we are not creating any unbalanced brackets
        if m.group(2).count("(") == m.group(2).count(")") and m.group(1).count("(") == m.group(
            1
        ).count(")"):
            return standardize_single_drug_name(m.group(1)) | standardize_single_drug_name(
                m.group(2)
            )

    # then split by ;
    for splitter in [";", " | ", ", "]:
        if splitter in name:
            result = set()
            return result.union(
                *[standardize_single_drug_name(n.strip()) for n in name.split(splitter)]
            )

    # ex. CDK4/6
    m = _compile_pattern(
        r"^[A-Za-z]+[0-9]+(/[0-9]+)+(?P<suffix>(\s+(inhibitor|targeted therapy|(.*)vaccine))( regimen)?)$"
    ).match(name)
    if m:
        result = {name}
        suffix = m.group("suffix") or ""
        suffix = suffix.replace("-", " ")
        if suffix:
            result.add(name)
        name = name[: len(name) - len(suffix)]
        m = re.match(r"^([a-zA-Z]+)(.*)", name)
        if not m:
            raise AssertionError("failed to match gene prefix part of drug name")
        for term in m.group(2).split("/"):
            result.update(standardize_single_drug_name(m.group(1) + term + suffix))

        return result

    # split by non-spaced brackets if single terms
    for pattern in [
        _compile_pattern(
            r"^(?P<prefix>(pan|anti)-)?[\w-]+(/[a-zA-Z][\w-]*\w+)+(?P<suffix>((\s+|-)pathway)\s+(inhibitor|targeted therapy)( regimen)?)$"
        ),
        _compile_pattern(
            r"^(?P<prefix>(pan|anti)-)?[\w-]+(/[\w-]+)+(?P<suffix>(\s+(pathway|checkpoint))?\s+(inhibitor|targeted therapy)( regimen)?)?$"
        ),
    ]:
        m = pattern.match(name)
        if m:
            result = set()
            suffix = m.group("suffix") or ""

            if suffix.startswith("-"):
                suffix = " " + suffix[1:]
            if suffix:
                result.add(name)
            prefix = "" if not m.group("prefix") else m.group("prefix")
            if suffix or prefix:
                result.add(name)
            name = name[: len(name) - len(suffix)]
            if prefix:
                name = name[len(prefix) :]
            for term in name.split("/"):
                result.update(standardize_single_drug_name(prefix + term + suffix))

            return result

    # A shared suffix applies to every spaced-slash target, including state annotations.
    target = r"[\w-]+(?:\([^()]+\))?"
    m = _compile_pattern(
        r"^(?P<targets>" + target + r"(?:\s+/\s+" + target + r")+)"
        r"\s+(?P<suffix>(?:pathway\s+)?inhibitor(?:\s+regimen)?)$",
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        return set().union(
            *[
                standardize_single_drug_name(term + " " + m.group("suffix"))
                for term in _compile_pattern(r"\s+/\s+").split(m.group("targets"))
            ]
        )

    names = set([name])
    # x or y
    m = _compile_pattern(
        r"^(\w+) or (\w+) (?P<suffix>(chemo)?therapy|agents|" + r"|".join(AGENT_TYPES) + r")$",
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        names.update(
            {m.group(1) + " " + m.group("suffix"), m.group(2) + " " + m.group("suffix"), name}
        )
    else:
        split_terms = _compile_pattern(r"\s+(/|or|-)\s+").split(name)
        if len(split_terms) > 1:
            names.remove(name)
            for term in split_terms:
                if term in ["/", "or", "-"]:
                    continue
                names.update(standardize_single_drug_name(term.strip()))

    for name in list(names):
        if name.endswith(" class"):
            names.remove(name)
            names.update(standardize_single_drug_name(name[: len(name) - len(" class")]))

    for name in list(names):
        if _compile_pattern(r"^\w+/\w+$").match(name):
            names.remove(name)
            names.update(name.split("/"))

    names = {_compile_pattern(r"\s\s+").sub(" ", name) for name in names}
    return names - {"class", "broad", "trial", "", "general", "small molecule", "investigational"}


@lru_cache(maxsize=4096)
def normalize_text(text):
    # for some reason anyascii replaces β with v so we need to fix that first
    """Transliterate text to ASCII, replacing beta with b before transliteration."""
    text = text.replace("β", "b")
    return anyascii(text)


def _standardize_combo_drug_name(name) -> list[set[str]]:
    """Parse a therapy description into alias sets for its required drug components."""
    logging.debug(f"_standardize_combo_drug_name: {name}")
    name = normalize_text(name)

    for patt, repl in [(r"\s\s+", " "), (r"\((class|broad)\)", "")]:
        name = _compile_pattern(patt, flags=re.IGNORECASE).sub(repl, name)

    if not _compile_pattern(r"(?<=\d)\+").search(name):
        name = _compile_pattern(r"\sand\s").sub(" + ", name)

    if "+" in name and "[" in name:
        # known combo:
        # drug + drug [code]
        m = _compile_pattern(
            r"^(?P<term1>"
            + TERM_PATT
            + r")\s+\+\s+(?P<term2>"
            + TERM_PATT
            + r")\s+\[(?P<code>"
            + CODE_PATT
            + r")\]$"
        ).match(name)
        if m:
            return [
                standardize_single_drug_name(m.group("term1"))
                | {m.group("code"), m.group("term1") + " + " + m.group("term2")},
                standardize_single_drug_name(m.group("term2"))
                | {m.group("code"), m.group("term1") + " + " + m.group("term2")},
            ]

        # drug + drug . . . [code + code . . . ]
        code_or_term = r"((" + TERM_PATT + r")|" + CODE_PATT + r")"
        m = _compile_pattern(
            r"^(?P<terms>("
            + TERM_PATT
            + r")(\s+\+\s+("
            + TERM_PATT
            + r"))+)\s+\[(?P<codes>"
            + code_or_term
            + r"(\s+\+\s+"
            + code_or_term
            + r")+)\]$"
        ).match(name)
        if m:
            drugs = m.group("terms").split(" + ")
            codes = m.group("codes").split(" + ")
            assert len(drugs) == len(codes)
            return [standardize_single_drug_name(drug) | {code} for drug, code in zip(drugs, codes)]

        result = []
        chunks = _compile_pattern(
            r"(\[[a-z0-9]+[a-z0-9-]+[a-z0-9]+\]) \+ ", flags=re.IGNORECASE
        ).split(name)
        for chunk in chunks:
            if not result or not chunk.startswith("["):
                result.append(chunk)
            else:
                result[-1] += chunk
        if len(result) > 1:
            return list(
                itertools.chain.from_iterable([_standardize_combo_drug_name(p) for p in result])
            )

        m = _compile_pattern(
            r"^(?P<names>([^[]+) (\+ ([^[]+))+)\[(?P<code>" + CODE_PATT + r")\]$"
        ).match(name)
        if m:
            result = []
            for part in m.group("names").split(" + "):
                result.append(
                    standardize_single_drug_name(part) | {m.group("code"), m.group("names")}
                )
            return result

    m = _compile_pattern(
        r"^(?P<name>[^([)+;/]+( \+ [^([)+;/]+)?) \((?P<bracket>[^([)+;/]+ \+ [^([)+;/]+([;,] [^([)+;/]+ \+ [^([)+;/]+)*)\)$"
    ).match(name)
    if m:
        main = _standardize_combo_drug_name(m.group("name"))
        if len(main) == 1:
            main = [main[0], main[0].copy()]
        for part in _compile_pattern(r"[;,]").split(m.group("bracket")):
            part = _standardize_combo_drug_name(part.strip())
            if len(part) == 1:
                for i in range(len(main)):
                    main[i].update(part[0])
            elif len(part) != len(main):
                print("part mismatch")
                break
            else:
                for i in range(len(main)):
                    main[i].update(part[i])

        else:
            return main

    if "+" in name and not _compile_pattern(r"(?<=\d)\+").search(name):
        # and "(" not in name
        terms = [term.strip() for term in name.split("+")]
        # check for any unbalanced brackets
        balanced = True
        for term in terms:
            if term.count(")") != term.count("("):
                balanced = False
                break
        if balanced:
            return [standardize_single_drug_name(t) for t in terms]

    # some combination/regimen (drug + drug + drug)
    m = _compile_pattern(
        r"^(?P<combo>[^()+]+ (combination|regimen)) \((?P<indv>[^()+]+(\s*\+\s*[^()+]+)+)\)$",
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        drugs = _standardize_combo_drug_name(m.group("indv"))
        combo = _standardize_combo_drug_name(m.group("combo"))
        if len(combo) == 1:
            for terms in drugs:
                terms.update(combo[0])
            return drugs

    m = _compile_pattern(
        r"^(?P<combo>\w+(/\w+)+) (combination|regimen)( \[(?P<code>" + CODE_PATT + r")\])?$",
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        drugs = [standardize_single_drug_name(d) for d in m.group("combo").split("/")]
        for terms in drugs:
            terms.update(standardize_single_drug_name(name))
        return drugs

    name = name.replace("(broad)", "")

    # drug (drug; drug)
    m = _compile_pattern(
        r"^(" + TERM_PATT + r")\s\((?P<aliases>[^()[]/;,]+(\s*[;,/]\s*[^()[]/;,]+)+)\)"
    ).match(name)
    if m:
        result = [{m.group(1)}]
        for term in _compile_pattern(r"[,;/]").split(m.group("aliases")):
            result.append(term.strip())
        return [set().union([standardize_single_drug_name(r) for r in result])]

    return [standardize_single_drug_name(name)]


def _standardize_required_therapy_name(name) -> list[set[str]] | None:
    """Return component alias sets for a therapy description, or None for missing input."""
    if pd.isnull(name):
        return None

    m = MD_BOLD_RE.match(name)
    if m:
        name = m.group(1)

    for suffix, repl in [
        ("inhibitor (targeted)", "inhibitor"),
        ("(targeted)", "targeted therapy"),
        ("signaling (targeted therapy)", "pathway targeted therapy"),
        ("(targeted therapy)", "targeted therapy"),
    ]:
        if name.endswith(suffix):
            name = (name[: len(name) - len(suffix)] + repl).strip()
    m = _compile_pattern(r"^(?P<term>.+)\s+\(e(\.g|x)\.,?(?P<examples>[^()]+)\)$").match(
        name
    ) or _compile_pattern(
        r"^(?P<term>.+\+.+)\s+\((?P<examples>(?!\s*(?:±|\+/?-))[^()]+\+[^()]+)\)$"
    ).match(name)
    if m:
        terms = _standardize_combo_drug_name(m.group("term"))

        for term in re.split(r"[;,]\s+", m.group("examples")):
            example = _standardize_combo_drug_name(term)
            if (
                len(terms) == 1
                and len(example) > 1
                and any([d.endswith(" regimen") for d in terms[0]])
            ):
                example = [e | terms[0] for e in example]
                terms = example
            elif len(example) != len(terms):
                logging.warning(
                    f"ditching examples. example drug combinations must be the same number of drugs as the generic combination ({len(example)} vs {len(terms)}): input={name}"
                )
                break
            else:
                for i in range(len(terms)):
                    terms[i].update(example[i])
    else:
        terms = _standardize_combo_drug_name(name)
    if terms is None:
        return None

    combo = []
    for names in terms:
        combo.append({n.strip() for n in names})

    return combo


@lru_cache(maxsize=4096)
def standardize_therapy_name(name) -> StandardizedTherapy | None:
    """Parse a therapy string into immutable required and optional components.

    Missing input returns None. Users provide text; this function constructs the
    parsed representation. A single broad regimen permits additional components.
    """
    if pd.isnull(name):
        return None
    bold = MD_BOLD_RE.match(name)
    if bold:
        name = bold.group(1)
    name = _strip_qualifiers(name)
    normalized = normalize_text(name)
    normalized = _compile_pattern(r"\s+\(\s*(\+/?-\s+[^()]+?)\s*\)$").sub(r" \1", normalized)
    optional = _compile_pattern(r"^(.+)\s\+/?-\s(.+)$").match(normalized)
    if optional and not _compile_pattern(r"[+()]").search(optional.group(2)):
        base = standardize_therapy_name(optional.group(1))
        component = TherapyComponent(
            frozenset(standardize_single_drug_name(optional.group(2))), optional=True
        )
        return StandardizedTherapy(base.components + (component,))
    groups = _standardize_required_therapy_name(name)
    components = tuple(TherapyComponent(frozenset(group)) for group in groups)
    broad_regimen = len(components) == 1 and any(
        alias.casefold().endswith(" regimen") for alias in components[0].aliases
    )
    return StandardizedTherapy(components, broad_regimen)


def convert_combination_pattern(combination):
    """Pair combination drug names with bracketed codes when both lists have equal length."""
    term_patt = r"([^[;,()\+\[\]]+)"
    m = _compile_pattern(
        r"^(?P<terms>"
        + term_patt
        + r"(\s*\+\s*"
        + term_patt
        + r")+)\s*\[(?P<codes>"
        + term_patt
        + r"(\s*\+\s*"
        + term_patt
        + r")+)\]\s*$"
    ).match(combination)

    if m:
        terms = [t.strip() for t in m.group("terms").split("+") if t.strip()]
        codes = [c.strip() for c in m.group("codes").split("+") if c.strip()]
        if len(terms) == len(codes):
            result = []
            for term, code in zip(terms, codes):
                if term.lower() == code.lower():
                    result.append(term)
                else:
                    result.append(f"{term} [{code}]")
            return " + ".join(result)
    return combination


def generate_generic_pathway_children(drug_name: str) -> list[tuple[str, str]]:
    """Return parent-to-child edges linking pathway therapies to component targets."""
    # logging.debug(f"generate_generic_pathway_children: {drug_name}")
    # make generic relationships for pathway inhibitors
    agent_regex = r"(" + "|".join(AGENT_TYPES) + r")"
    m = _compile_pattern(
        r"^(?P<genes>[a-zA-Z0-9-]+(/[a-zA-Z0-9-]+)+) (?P<suffix>(pathway|signaling|signaling pathway) ("
        + agent_regex
        + r"|targeted (agents?|therapy|therapies)))$",
        flags=re.IGNORECASE,
    ).match(drug_name)
    if m:
        edges = []

        for gene in m.group("genes").split("/"):
            child = f"{gene} {m.group('suffix')}"
            edges.append((drug_name, child))
            edges.extend(generate_generic_pathway_children(child))
        return edges

    # m = _compile_pattern(r'.*(pathway|)')
    if drug_name.casefold().endswith(" regimen"):
        child = drug_name[: -len(" regimen")]
        edges = [(drug_name, child)]
        edges.extend(generate_generic_pathway_children(child))
        return edges

    m = _compile_pattern(
        r"^(?P<gene>[a-zA-Z0-9-]+) (pathway|signaling|signaling pathway) (?P<suffix>("
        + agent_regex
        + r"|targeted (agents?|therapy|therapies)))$",
        flags=re.IGNORECASE,
    ).match(drug_name)
    if m:
        edges = []
        child = m.group("gene") + " " + m.group("suffix")
        edges.append((drug_name, child))
        edges.extend(generate_generic_pathway_children(child))

        for target in PATHWAY_TARGETS.get(m.group("gene").lower(), []):
            child = target + " " + m.group("suffix")
            edges.append((drug_name, child))
            edges.extend(generate_generic_pathway_children(child))

        return edges

    return []


def generate_generic_inhibitor_ancestors(name) -> list[tuple[str, str]]:
    """Return parent-to-child edges linking named agents to broader therapy classes."""
    logging.debug(f"generate_generic_inhibitor_ancestors: {name}")

    # make generic for GENE inhbitor CODENAME
    agent_regex = r"(?P<drug_type>" + "|".join(AGENT_TYPES) + r")"
    edges = []
    m = _compile_pattern(
        r"^(?P<gene>.*) (?P<kinase>kinase )?" + agent_regex + r" (?P<id>[a-z][a-z0-9-]+[0-9])$",
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        parent = f"{m.group('gene')}{m.group('kinase') or ''} {m.group('drug_type')}"
        edges.append((parent, name))
        edges.extend(generate_generic_inhibitor_ancestors(parent))

    # # HER2 kinase inhibitor
    # m = _compile_pattern(
    #     r"^(?P<gene>.*) (?P<kinase>kinase) " + agent_regex + r"$",
    #     flags=re.IGNORECASE,
    # ).match(name)
    # if m:
    #     parent = f"{m.group('gene')} {m.group('drug_type')}"
    #     edges.append((parent, name))
    #     edges.extend(generate_generic_inhibitor_ancestors(parent))

    if name.startswith("pan-"):
        parent = name[len("pan-") :]
        edges.append((parent, name))
        edges.extend(generate_generic_inhibitor_ancestors(parent))

    parent = _compile_pattern(r"^mutant[- ](specific|selective)\s+", flags=re.IGNORECASE).sub(
        "", name
    )
    if parent != name:
        edges.append((parent, name))
        edges.extend(generate_generic_inhibitor_ancestors(parent))

    # depending on the prefix, these may also be valid alias terms instead of ancestor terms
    rtk_suffix_terms = ["receptor", "tyrosine", "kinase", "inhibitor"]
    for i in range(len(rtk_suffix_terms) - 1):
        suffix = " ".join(rtk_suffix_terms[i:])
        new_suffix = " ".join(rtk_suffix_terms[i + 1 :])
        if name.casefold().endswith(suffix):
            parent = name[: -len(suffix)] + new_suffix
            edges.append((parent, name))
            edges.append((suffix, name))
            edges.extend(generate_generic_inhibitor_ancestors(parent))
            break

    # ex. Gene1/2/3 inhibitor -> gene1 inhibitor, gene2 inhibitor
    suffix_regex = r"(?P<suffix>(kinase )?" + agent_regex + r")$"
    m = _compile_pattern(
        r"^(dual )?(?P<gene_prefix>[a-z0-9][a-z0-9-]*[a-z])-?(?P<gene_numbers>[0-9](/[0-9])+) "
        + suffix_regex,
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        gene_prefix = m.group("gene_prefix")
        drug_suffix = m.group("suffix")
        for gene_suffix in m.group("gene_numbers").split("/"):
            parent = f"{gene_prefix}{gene_suffix} {drug_suffix}"
            edges.append((parent, name))
            edges.extend(generate_generic_inhibitor_ancestors(parent))

    # ex. GeneA/B inhibitor -> geneA inhibitor, geneB inhibitor
    m = _compile_pattern(
        r"^(dual )?(?P<gene_prefix>[a-z0-9][a-z0-9-]*gfr?)-?(?P<gene_numbers>[abc](/[abc])+) "
        + suffix_regex,
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        gene_prefix = m.group("gene_prefix")
        drug_suffix = m.group("suffix")
        for gene_suffix in m.group("gene_numbers").split("/"):
            parent = f"{gene_prefix}{gene_suffix} {drug_suffix}"
            edges.append((parent, name))
            edges.extend(generate_generic_inhibitor_ancestors(parent))

    # ex. dual Gene1/Gene2 inhibitor -> gene1 inhibitor, gene2 inhibitor
    m = _compile_pattern(
        r"^dual (?P<genes>[a-z0-9][a-z0-9-]*(/[a-z0-9][a-z0-9-]*)+) " + suffix_regex,
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        drug_suffix = m.group("suffix")
        for gene in m.group("genes").split("/"):
            parent = f"{gene} {drug_suffix}"
            edges.append((parent, name))
            edges.extend(generate_generic_inhibitor_ancestors(parent))

    #  gene3 inhibitor -> gene inhibitor
    m = _compile_pattern(
        r"^(?P<gene_prefix>[a-z0-9][a-z0-9-]*[a-z])-?(?P<gene_numbers>[0-9]) " + suffix_regex,
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        gene_prefix = m.group("gene_prefix")
        drug_suffix = m.group("suffix")
        parent = f"{gene_prefix} {drug_suffix}"
        edges.extend(generate_generic_inhibitor_ancestors(parent))
        edges.append((parent, name))

    #  gene3 inhibitor -> gene inhibitor
    m = _compile_pattern(
        r"^(?P<gene_prefix>[a-z0-9][a-z0-9-]*gfr?)-?(?P<gene_numbers>[abc]) " + suffix_regex,
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        gene_prefix = m.group("gene_prefix")
        drug_suffix = m.group("suffix")
        parent = f"{gene_prefix} {drug_suffix}"
        edges.extend(generate_generic_inhibitor_ancestors(parent))
        edges.append((parent, name))

    m = _compile_pattern(r"^(?P<name>.+) " + agent_regex + r"$", flags=re.IGNORECASE).match(name)
    if m:
        if (
            "targeted" not in name.casefold()
            and "directed" not in name.casefold()
            and "inhibitor" not in name.casefold()
        ):
            parent = m.group("name") + " targeted agent"
            edges.append((parent, name))

    m = _compile_pattern(
        r"^(?P<gene>[a-z][a-z0-9-]*[a-z0-9-]) (?P<mutation>[a-z]\d+[a-z])(?P<suffix>-(directed|targeted).*(agents?|therapy|therapies))$"
    ).match(name.casefold())
    if m:
        parent = f"{m.group('gene')} {m.group('mutation')} inhibitor"
        edges.extend(generate_generic_inhibitor_ancestors(parent))
        edges.append((parent, name))
        if not m.group("mutation").endswith("x"):
            grandparent = f"{m.group('gene')} {m.group('mutation')[:-1]}x inhibitor"
            edges.append((grandparent, parent))

    # if edges:
    #     logging.debug(f"generate_generic_inhibitor_ancestors({name}) -> {edges}")
    return edges


def generate_vax_ancestors(name) -> list[tuple[str, str]]:
    """Return parent-to-child edges for vaccine platform, viral target, and therapeutic classes."""
    edges = []
    # vaccine -> vaccine CODE
    m = _compile_pattern(
        r"^(?P<name>[EH]PV.*vaccine) (?P<code>(\S{3,}))$", flags=re.IGNORECASE
    ).match(name)
    if m:
        parent = m.group("name")
        edges.append((parent, name))
        edges.extend(generate_vax_ancestors(parent))

    # vaccinne -> therapeutic vaccine
    parent = _compile_pattern(r"\b((therapeutic )?vaccine)(\b|$)", flags=re.IGNORECASE).sub(
        "vaccine", name
    )
    child = _compile_pattern(r"\b((therapeutic )?vaccine)(\b|$)", flags=re.IGNORECASE).sub(
        "therapeutic vaccine", name
    )
    if parent != child:
        edges.append((parent, child))

    # HPV E6/7 vaccinne -> HPV vaccine
    m = _compile_pattern(
        r"^(?P<prefix>HPV\d*)( E[E67/]+)(?P<suffix> ((m?RNA|DNA|protein) )?((therapeutic )?vaccine))$",
        flags=re.IGNORECASE,
    ).match(name)
    if m:
        parent = m.group("prefix") + m.group("suffix")
        edges.append((parent, name))
        edges.extend(generate_vax_ancestors(parent))

    # RNA -> mRNA
    m = _compile_pattern(r"\bmrna vaccine", flags=re.IGNORECASE).search(name)
    if m:
        new_name = name.replace(m.group(0), "RNA vaccine")
        assert new_name != name
        edges.append((new_name, name))
        edges.extend(generate_vax_ancestors(new_name))

    # HPV16 -> HPV
    m = _compile_pattern(r"^(hpv)\d+(( \w+) vaccines?)$", flags=re.IGNORECASE).match(name)
    if m:
        parent = f"{m.group(1)}{m.group(2)}"
        edges.extend(generate_vax_ancestors(parent))
        edges.append((parent, name))

    # HPV DNA vaccine -> HPV vaccine
    m = _compile_pattern(
        r"^(hpv\d*) (m?RNA|DNA|protein)( (therapeutic )?vaccines?)$", flags=re.IGNORECASE
    ).match(name)
    if m:
        parent = f"{m.group(1)}{m.group(3)}"
        edges.extend(generate_vax_ancestors(parent))
        edges.append((parent, name))
    # if edges:
    #     logging.debug(f"generate_vax_ancestors({name}) -> {edges}")
    return edges


def generate_antibody_ancestors(name) -> list[tuple[str, str]]:
    # now make anti-GENEX mAb -> anti-GENEX Ab | GENEX Ab -> GENEX Inhibitor rules
    """Return parent-to-child edges linking monoclonal antibodies to generic target therapies."""
    edges = []
    m = _compile_pattern(r"^(anti-)?(.+) monoclonal antibody$", flags=re.IGNORECASE).match(name)
    if not m:
        return []

    gene = m.group(2).casefold()
    grandparent_term = f"{gene} inhibitor"
    edges.append((grandparent_term, f"{gene} targeted therapy"))
    for parent_term in [f"anti-{gene} antibody", f"{gene} antibody", f"anti-{gene}"]:
        edges.append((parent_term, name))
        edges.append((grandparent_term, parent_term))
    # if edges:
    #     logging.debug(f"generate_antibody_ancestors({name}) -> {edges}")
    return edges


def generate_ancestors(term):
    # logging.debug(f"generate_ancestors: {term}")
    """Return broader therapy terms generated by antibody, vaccine, and inhibitor rules."""
    edges = (
        generate_antibody_ancestors(term)
        + generate_vax_ancestors(term)
        + generate_generic_inhibitor_ancestors(term)
    )
    terms = set()
    for term1, _ in edges:
        terms.add(term1)
    return terms


def generate_generic_children(name) -> list[tuple[str, str]]:
    """Return parent-to-child edges for targeted therapies and single-agent regimens."""
    m = _compile_pattern(
        r"^(?P<name>.+) (targeted|directed) (therapy|agent)$", flags=re.IGNORECASE
    ).match(name)

    edges = []
    if m:
        for agent in AGENT_TYPES:
            edges.append((name, m.group("name") + " " + agent))

    m = _compile_pattern(r"^([^+]+) regimen").match(name.casefold())
    if m:
        child = name.rsplit(" ", 1)[0].casefold()
        if " and " not in child and " or " not in child:
            edges.append((name, child))

    return edges


def generate_children(term):
    """Return narrower therapy terms generated by pathway and generic therapy rules."""
    edges = generate_generic_pathway_children(term)
    terms = set()
    for _, term2 in edges:
        terms.add(term2)
    for term in list(terms):
        for parent, child in generate_generic_children(term):
            terms.add(parent)
            terms.add(child)
    return terms
