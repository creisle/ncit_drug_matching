"""
https://evsexplore.semantics.cancer.gov/evsexplore/evsapi
REST endpoint example: https://api-evsrest.nci.nih.gov/api/v1/concept/search?terminology=ncit&term=c66940&type=contains&include=synonyms&fromRecord=0&pageSize=10
"""

import logging
import os

import pandas as pd
from rdflib import Graph

from .util import dump_jsonl, read_jsonl


def dedup_list(series):
    """Combine non-missing list values into a deduplicated list."""
    series = series.dropna()
    if len(series) == 0:
        return []
    if len(series) == 1:
        return series.tolist()[0]
    # dedup and preserve order
    return list(set().union(*series.tolist()))


def parse_complex_relationships(df):
    # somevalues object (as subject) -> mech.object (as predicate) -> subclass.subject (as object)
    """Resolve selected OWL restrictions into subject, predicate, and object relationships."""
    mech_df = df[df["object"].str.split("#").str[-1].isin({"R124", "R54", "R123", "R125"})][
        ["subject", "object"]
    ].rename(columns={"subject": "instance", "object": "predicate"})[["instance", "predicate"]]
    subclass_df = df[df["predicate"].str.endswith("subClassOf")][["subject", "object"]].rename(
        columns={"object": "instance"}
    )[["instance", "subject"]]
    somevalues_df = df[df["predicate"].str.endswith("someValuesFrom")][
        ["subject", "object"]
    ].rename(columns={"subject": "instance"})[["instance", "object"]]
    return mech_df.merge(subclass_df).merge(somevalues_df)


def simplify_ncit(owl, flat, output):
    """Merge OWL relationships and FLAT concept records into simplified NCIT JSONL.

    Args:
        owl: Path to the NCIT OWL source.
        flat: Path to the tab-delimited NCIT FLAT source.
        output: Destination JSONL filename, optionally ending in .gz.

    The parsed OWL triples are cached beside the OWL file.
    """
    owl, flat, output = str(owl), str(flat), str(output)
    # 	code <tab> concept IRI <tab> parents <tab> synonyms <tab> definition <tab> display name <tab> concept status <tab> semantic type <tab> concept in subset <EOL>
    logging.info(f"reading: {flat}")
    flat_df = pd.read_csv(
        flat,
        sep="\t",
        header=None,
        names=[
            "id",
            "iri",
            "parents",
            "synonyms",
            "definition",
            "name",
            "status",
            "type",
            "subset",
        ],
    )

    flat_df["synonyms"] = flat_df.synonyms.str.split("|", regex=False)
    flat_df["parents"] = flat_df.parents.str.split("|", regex=False)
    flat_df["type"] = flat_df["type"].str.split("|", regex=False)

    TRIPLES_INT_FILE = owl + ".triples.jsonl.gz"
    if not os.path.exists(TRIPLES_INT_FILE):
        logging.info(f"reading: {owl}")
        # Load the ontology file
        g = Graph()
        g.parse(owl, format="xml")  # Adjust format if needed

        triples = []
        for s, p, o in g.triples((None, None, None)):
            if str(s).startswith("http") or str(o).startswith("http"):
                triples.append((str(s), str(p), str(o)))

        df = pd.DataFrame(triples, columns=["subject", "predicate", "object"])
        dump_jsonl(df, TRIPLES_INT_FILE)
    else:
        logging.warning(f"Triples files exists, reading cached triples file: {TRIPLES_INT_FILE}")
        df = read_jsonl(TRIPLES_INT_FILE)
    labels_df = df[df.predicate == "http://www.w3.org/2000/01/rdf-schema#label"].copy()
    labels_df = labels_df.rename(columns={"object": "subject_label"}).drop(columns=["predicate"])
    # df = df[df.predicate != "http://www.w3.org/2000/01/rdf-schema#label"].copy()
    df = pd.concat([df, parse_complex_relationships(df)])

    df = (
        df.merge(labels_df, how="left")
        .merge(
            labels_df.rename(columns={"subject": "object", "subject_label": "object_label"}),
            how="left",
        )
        .merge(
            labels_df.rename(columns={"subject": "predicate", "subject_label": "predicate_label"}),
            how="left",
        )
    )
    df.loc[
        (df.object_label.isna()) & (~df.object.fillna("").str.startswith("http")), "object_label"
    ] = df[(df.object_label.isna()) & (~df.object.fillna("").str.startswith("http"))].object
    df["subject_code"] = df.subject.str.extract(r".*#(C\d+)$")
    df["object_code"] = df.object.str.extract(r".*#(C\d+)$")
    df.loc[df.predicate_label.isna(), "predicate_label"] = df.predicate.str.split("#").str[-1]
    df.loc[df.object_label.isna(), "object_label"] = df.object.str.split("#").str[-1]

    count_df = (
        df[["predicate", "predicate_label"]].value_counts(dropna=False).reset_index(name="freq")
    )
    for _, row in count_df.sort_values(["freq"]).iterrows():
        print(row["freq"], row["predicate"], row["predicate_label"])

    print()

    NON_PROPERTY_LINKS = [
        "Gene_Product_Encoded_By_Gene",
        "parents",
        "Has_Target",
        "Has_Salt_Or_Ester_Form",
        "Gene_Encodes_Product",
        "Chemotherapy_Regimen_Has_Component",
        "Has Component",
        "Chemical_Or_Drug_Has_Mechanism_Of_Action",
        "Chemical_Or_Drug_Has_Physiologic_Effect",
    ]

    RELATIONSHIPS = [
        "Display_Name",
        "Maps_To",
        "Semantic_Type",
        "subClassOf",
        "FDA_UNII_Code",
        "FULL_SYN",
        "label",
        "Preferred_Name",
        "Legacy Concept Name",
    ] + NON_PROPERTY_LINKS

    print(df[df.object_code == "C40704"][["subject_code", "predicate_label", "object_label"]])

    pred_df = df.predicate_label.value_counts(normalize=True).reset_index(name="freq")
    df = df[df.predicate_label.isin(RELATIONSHIPS)]

    pred_df = df.predicate_label.value_counts(normalize=True).reset_index(name="freq")

    xref_names = ["FDA_UNII_Code", "Maps_To"]
    syn_names = ["FULL_SYN", "Legacy Concept Name", "label"]
    df.loc[df["predicate_label"].isin(syn_names), "predicate_label"] = "synonyms"
    df.loc[df["predicate_label"].isin(xref_names), "predicate_label"] = "xrefs"
    df.loc[df["predicate_label"] == "subClassOf", "predicate_label"] = "parents"
    df.loc[df["predicate_label"].isin(NON_PROPERTY_LINKS), "object_label"] = df[
        df["predicate_label"].isin(NON_PROPERTY_LINKS)
    ].object_code

    df = pd.pivot_table(
        df,
        index="subject_code",
        columns=["predicate_label"],
        values=["object_label"],
        aggfunc=lambda ser: ser.dropna().unique().tolist(),
    ).reset_index()
    print(df.columns.tolist())
    df.columns = [c[-1] if c[-1] else c[0] for c in df.columns]
    print(df.columns.tolist())
    df["name"] = df["Preferred_Name"].str[0]
    df.loc[df.name.isna(), "name"] = df["Display_Name"].str[0]

    for list_col in [c for c in df.columns if c not in ["id", "name"]]:
        df.loc[df[list_col].isna(), list_col] = df[df[list_col].isna()][list_col].apply(
            lambda _: []
        )

    def group_names(row):
        """Combine a concept record's synonyms, display names, and preferred names."""
        return set(row["synonyms"]) | set(row["Display_Name"]) | set(row["Preferred_Name"])

    df["synonyms"] = df.apply(group_names, axis=1)

    df["type"] = df.Semantic_Type
    df["id"] = df.subject_code
    for list_col in [c for c in df.columns if c not in ["id", "name"]]:
        df.loc[df[list_col].isna(), list_col] = df[df[list_col].isna()][list_col].apply(
            lambda _: []
        )

    # now merge the flat file and the OWL file

    df = pd.concat([df, flat_df[["id", "name", "synonyms", "parents", "type", "definition"]]])

    print(df[df["id"] == "C1844"][["parents"]])

    df = (
        df.groupby(["id"])
        .agg(
            {
                **{
                    c: "first" for c in NON_PROPERTY_LINKS if c in df.columns
                },  # only exist in OWL anyway
                "xrefs": dedup_list,
                "parents": dedup_list,
                "synonyms": dedup_list,
                "type": dedup_list,
                "name": "first",
                "definition": "first",
            }
        )
        .reset_index()
    )

    print(df[df["id"] == "C1844"][["parents"]])

    dump_jsonl(df, output)
