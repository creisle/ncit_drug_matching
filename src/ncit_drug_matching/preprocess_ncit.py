"""
Map NCIT target relationships to genes and prepare drug records for graph construction.
"""

from .util import dump_jsonl, read_jsonl

DRUG_TYPES = {
    # "Amino Acid, Peptide, or Protein",
    "Antibiotic",
    "Biological Agent",
    "Biologically Active Substance",
    "Biomedical or Dental Material",
    "Chemical Viewed Functionally",
    "Chemical Viewed Structurally",
    "Chemical",
    "Clinical Drug",
    "Drug Delivery Device",
    "Element, Ion, or Isotope",
    "Food",
    "Hazardous or Poisonous Substance",
    "Hormone",
    "Immunologic Factor",
    "Indicator, Reagent, or Diagnostic Aid",
    "Inorganic Chemical",
    "Medical Device",
    "Nucleotide Sequence",
    "Organic Chemical",
    "Pharmacologic Substance",
    "Plant",
    "Steroid",
    "Substance",
    "Therapeutic or Preventive Procedure",
    "Vitamin",
    "Virus",
}


def convert_mechanism_to_agent(mechanism):
    """Convert mechanism suffixes ion or ing into agent suffixes or or er when supported."""
    if mechanism.endswith("ion"):
        return mechanism[:-3] + "or"
    if mechanism.endswith("ing"):
        return mechanism[:-3] + "er"
    return None


def add_mechanism_parent(df, rel_column_name, filter_mechanisms=lambda _: True):
    """Add parent links to agent classes derived from filtered mechanism relationships."""
    parent_df = df[df[rel_column_name].str.len() > 0].explode(rel_column_name)
    parent_df = parent_df.merge(
        df[["id", "name"]].rename(
            columns={"id": rel_column_name, "name": f"{rel_column_name}.name"}
        )
    )
    parent_df = parent_df[parent_df[f"{rel_column_name}.name"].apply(filter_mechanisms)]
    parent_df[f"{rel_column_name}.name"] = parent_df[f"{rel_column_name}.name"].map(
        convert_mechanism_to_agent
    )
    parent_df = parent_df[~parent_df[f"{rel_column_name}.name"].isna()]
    parent_df = parent_df.merge(
        df[["id", "name"]].rename(columns={"id": "parent.code", "name": f"{rel_column_name}.name"}),
        how="left",
    )
    parent_df["parent.code"] = parent_df["parent.code"].fillna(parent_df[f"{rel_column_name}.name"])

    mapping = {}
    for _, row in parent_df.iterrows():
        mapping.setdefault(row["id"], set()).add(row["parent.code"])

    df["parents"] = df.apply(
        lambda row: set(row["parents"]) | mapping.get(row["id"], set()), axis=1
    )
    return df


def preprocess_ncit(input, output):
    """Filter simplified NCIT records to drug types and map target proteins to gene symbols.

    Args:
        input: Simplified NCIT JSONL filename.
        output: Destination preprocessed JSONL filename, optionally ending in .gz.
    """
    input, output = str(input), str(output)
    rows_by_id = {}

    df = read_jsonl(input)

    df = add_mechanism_parent(df, "Chemical_Or_Drug_Has_Mechanism_Of_Action")
    df = add_mechanism_parent(
        df,
        "Chemical_Or_Drug_Has_Physiologic_Effect",
        lambda parent: parent.lower().endswith(" inhibition"),
    )

    genes_df = df[df.type.map(lambda types: "Gene or Genome" in types)].copy()
    genes_df["symbol"] = genes_df.name.str.extract(r"^(\S+) Gene$")

    targets_df = df.explode("Has_Target")
    targets_df = targets_df[~targets_df.Has_Target.isna()]
    targets_df = df[df["id"].isin(targets_df.Has_Target.unique())]
    targets_df = targets_df[["id", "name", "synonyms", "xrefs", "type"]]
    targets_df = targets_df.explode(["synonyms"])

    targets_df = targets_df.merge(
        genes_df[["id", "synonyms", "xrefs", "symbol"]].rename(
            columns={c: f"gene_{c}" for c in genes_df.columns}
        ),
        left_on=["synonyms"],
        right_on=["gene_symbol"],
    ).rename(columns={"id": "Has_Target"})[["Has_Target", "gene_symbol"]]

    df = df.explode("Has_Target")
    df = df.explode("type")
    df = df[df.type.isin(DRUG_TYPES)]

    # exclude genes that are natural inhibitors
    df["drop"] = False
    df.loc[
        (df["type"] == "Amino Acid, Peptide, or Protein") & (df["name"].str.contains("Inhibitor")),
        "drop",
    ] = True
    print("Drop Gene Inhibitor proteins")
    print(df[df["drop"] == True][["id", "name", "type"]])
    df = df[df["drop"] == False]

    df = df.merge(targets_df, how="left")

    child_dfs = []

    relationship = "Has_Salt_Or_Ester_Form"
    child_df = df.explode(relationship)
    child_df = child_df[~child_df[relationship].isna()]
    child_df = child_df.rename(columns={relationship: "id", "id": relationship.lower()})
    child_df = child_df.groupby("id").agg({relationship.lower(): "unique"}).reset_index()
    child_dfs.append(child_df)

    df = (
        df.groupby(["id"])
        .agg(
            {
                "name": "first",
                **({"definition": "first"} if "definition" in df.columns else {}),
                "synonyms": "first",
                "xrefs": "first",
                "type": "unique",
                "gene_symbol": lambda s: s.dropna().unique(),
                "parents": "first",
                "Chemotherapy_Regimen_Has_Component": "first",
            }
        )
        .reset_index()
    )

    for child_df in child_dfs:
        df = df.merge(child_df, how="left")

    df = df.rename(
        columns={
            "gene_symbol": "has_gene_target",
            "Chemotherapy_Regimen_Has_Component": "chemotherapy_regimen_has_component",
        }
    )
    dump_jsonl(df, output)
