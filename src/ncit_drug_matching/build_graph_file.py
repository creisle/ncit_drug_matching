import itertools
import logging
import re
from collections.abc import Sequence

import networkx as nx
import pandas as pd

from .parse_therapy import (
    PATHWAY_TARGETS,
    expand_therapy_aliases,
    generate_antibody_ancestors,
    generate_generic_inhibitor_ancestors,
    generate_generic_pathway_children,
    generate_vax_ancestors,
)
from .util import compile_pattern, read_jsonl

CUSTOM_EDGES: list[Sequence[Sequence[str]]] = [
    # node, parent
    (["c2167"], ["c116534"]),
    (["c133878"], ["c122777"]),
    (["c116939"], ["c155727"]),
    (["c163760"], ["c190730"]),
    (["c155711"], ["c129670"]),  # Her2 mAb -> Her2 Ab
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC10541190/
    (["Lapatinib", "Sapitinib", "Ibrutinib"], ["Pan-ErbB Inhibitor"]),
    # https://www.esmoopen.com/article/S2059-7029(25)00004-3/fulltext
    (["C49094"], ["C191770"]),
    # https://aacrjournals.org/cancerres/article/67/24/11924/534003/PF00299804-an-Irreversible-Pan-ERBB-Inhibitor-Is
    (["C53398"], ["C191770"]),
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC4741788/
    (["C66940"], ["C191770"]),
    (
        ["Immunotherapeutic Agent"],
        ["Immunotherapy"],
    ),  # drugs/agents and the application of drugs/agents (therapy) are treated differently but we actually mean the drug always in our case tho either is ok for what we mean
    (["C155711"], ["c129670"]),  # Anti-HER2 Monoclonal Antibody -> anti-her-2 antibody
    (["Antiestrogen"], ["Antiestrogen therapy"]),
    # https://ipr.bcgsc.ca/report/a9d7a2fb-4da5-45ff-93c0-4d7c93d79b23/analyst-comments
    (
        ["C187048", "C185417", "HSK41959", "ABSK131", "CTS3497"],
        ["PRMT5-MTA complex inhibitor"],
        ["C163968"],
    ),  # https://ascopubs.org/doi/10.1200/JCO.2026.44.16_suppl.e15097 https://aacrjournals.org/cancerres/article/85/8_Supplement_2/LB427/761505/Abstract-LB427-The-MTA-cooperative-PRMT5-inhibitor https://www.annalsofoncology.org/article/S0923-7534(25)02492-5/fulltext
    # https://ipr.bcgsc.ca/report/ce73e9dd-8306-4dba-8b6a-ec416131f697/analyst-comments
    (
        ["C166138", "C192822"],
        ["SOS1:KRAS interaction inhibitor"],
        ["SOS1 Inhibitor", "KRAS Inhibitor"],
    ),
    (["C80060"], ["dual raf/mek inhibitor"], ["C69145"]),
    # https://ipr.bcgsc.ca/report/cde84be4-39a5-4d5c-a125-c804af28c073/analyst-comments
    (["C188048"], ["KRAS:p.G12X inhibitor"]),
    # https://ipr.bcgsc.ca/report/c41daf6b-e65f-4ef8-9b34-7d2315a368cc/analyst-comments
    (["C107684", "C106261"], ["PI3Kbeta Inhibitor"], ["C2152"]),
    # https://ipr.bcgsc.ca/report/cde84be4-39a5-4d5c-a125-c804af28c073/analyst-comments
    (["C180331"], ["ULK1/2 inhibitor"]),
    # in description on ncit itself
    (["C87736"], ["IGF1R Inhibitor"], ["C1967"]),
    # from names on NCIt
    (["C90574", "C178400"], ["SMAC Mimetic"]),
    # https://ipr.bcgsc.ca/report/f23ddc2f-dad2-40d5-b543-8771a8b82b2d/analyst-comments
    (["C191205"], ["KRAS:p.G12D degrader"], ["C207236"]),
    # https://ipr.bcgsc.ca/report/b71a355b-4ff9-48e0-be43-7d73f859eda2/analyst-comments
    (["C85465"], ["TP53 refolding agent"], ["C213716"]),
    # https://ipr.bcgsc.ca/report/7beff07c-fcc0-4004-bac8-8d3f4370c447/analyst-comments TODO
    # ('C200809')
    # https://ipr.bcgsc.ca/report/106e695b-0f53-4fe4-b7cb-3218739bb8be/therapeutic-targets
    (["C132166"], ["mutant-specific PIK3CA inhibitor"], ["C2152"]),
    # https://clinicaltrials.gov/study/NCT02465060?tab=researcher
    # unclear if C96796 has activity on mutant forms from this but the trial recs it for mutants so for now we are making the assumption
    (["C96796"], ["mutant-specific PIK3CA inhibitor"]),
    # https://www.imrpress.com/journal/FBL/26/12/10.52586/5035
    (["C1014"], ["YAP1 Inhibitor"]),
    # https://www.nature.com/articles/s41598-019-41182-5 and https://evsexplore.semantics.cancer.gov/evsexplore/concept/ncit/C102746
    (["XAV939"], ["tankyrase inhibitor"], ["PARP inhibitor", "WNT Signaling pathway inhibitor"]),
    # https://evsexplore.semantics.cancer.gov/evsexplore/concept/ncit/C318
    # https://ipr.bcgsc.ca/report/87d4d257-706c-4061-857a-58dc5578e7aa/analyst-comments
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC6264245/
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC10982975/
    (["C318", "C905"], ["thymidine analogue"], ["C1557"]),
    # from names
    (["C122836", "C205376"], ["mTORC1/2 inhibitor"]),
    # https://ipr.bcgsc.ca/report/2cea4bc1-6d6c-4d96-9c1f-bd42ffdf9494/analyst-comments
    # https://ipr.bcgsc.ca/report/653481a5-9dfc-453f-83e7-eefb25b4a181/analyst-comments
    (["C123919", "C102787"], ["hpv16/18 e6/e7 dna vaccine"]),  # MEDI0457
    (
        [
            "HPV16 E6/E7 mRNA Vaccine",
            "HPV16 E6/E7 RNA Vaccine",
            "HPV16 E6/E7 DNA Vaccine",
            "HPV16 E6/E7 Peptide Vaccine",
        ],
        ["HPV16 E6/E7 Vaccine", "HPV16 E6/E7 therapeutic Vaccine"],
        ["HPV16 Vaccine", "HPV16 therapeutic Vaccine", "HPV therapeutic Vaccine"],
        ["HPV Vaccine"],
        ["Antiviral Agent"],
    ),
    (["C178403"], ["HPV16 E6/E7 mRNA Vaccine"]),  # HPV16 E6/7 mRNA Vaccine BNT113
    (["MEDI0457"], ["HPV16 E6/E7 DNA Vaccine"]),
    (["ISA101"], ["HPV16 E6/E7 Peptide Vaccine"]),
    # https://ipr.bcgsc.ca/report/be9f0ddf-692d-42a0-9c08-32b4f4fc407e/analyst-comments
    (["C165514", "C165515"], ["Neoantigen-based Therapeutic Cancer Vaccine"]),
    # https://ipr.bcgsc.ca/report/40328d52-ed3b-4c91-87fe-27ed2d78cdac/analyst-comments
    (["C82683"], ["IGF1/2 Inhibitor"], ["IGF-targeted therapy"]),
    # https://ipr.bcgsc.ca/report/816db551-6bac-4557-bffb-457763370c9a/analyst-comments
    (["Troglitazone", "rosiglitazone"], ["PPARG agonist"]),
    # https://www.medchemexpress.com/AZD5582.html?gad_source=1&gad_campaignid=23203642493&gbraid=0AAAAApdGtXkFwZrvUA6BR-2VEXOzr0nys&gclid=Cj0KCQiA4pvMBhDYARIsAGfgwvzKVqcPbo-JZbYoZiXk7rBxFfFXZ_lHndrTaahjtCEtKoacFbaUt7AaApuEEALw_wcB
    (["AZD5582"], ["IAP antagonist"]),
    # https://ipr.bcgsc.ca/report/57ca3d1f-b86e-4dd0-825b-4b31a75ca46b/analyst-comments
    (["C114984"], ["NTRK Inhibitor"], ["C155765"]),
    (["BCL6 Degrader", "BCL6 Inhibitor", "BCL6 Antibody"], ["BCL6 targeted therapy"]),
    (["ulixertinib"], ["ERK1/2 Inhibitor"], ["ERK Inhibitor"]),
    (["mFOLFIRI"], ["C63593"]),
    (["RMC-6236"], ["Pan-Ras Inhibitor"], ["C1902"]),  # Ras Inhibitor
    (["C62502"], ["AURKB Inhibitor"], ["C62556"]),
    (["C116872", "RO4929097"], ["NOTCH signalling inhibtor"]),
    (["C185869"], ["EBV mRNA Vaccine"], ["Antiviral Agent"]),
    # https://clinicaltrials.gov/study/NCT07341360
    (["PseudoVax peptide vaccine"], ["C1752", "C1663"]),
    # https://aacrjournals.org/mct/article/12/1/16/91440/Antitumor-Activity-of-Saracatinib-AZD0530-a-c-Src
    (["C48378"], ["Fyn Inhibitor"], ["SRC Family Kinase Inhibitor"]),
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC7649750/
    (["lonidamine", "2-DG", "POMHEX"], ["Glycolysis Inhibitor"]),
    # https://pubmed.ncbi.nlm.nih.gov/33536467/
    (["NSC207895"], ["MDM4 Inhibitor"]),
    (["ATSP-7041"], ["MDM2 Inhibitor", "MDM4 Inhibitor", "MDM2/4 Inhibitor"], ["MDMX Inhibitor"]),
    (
        ["Selective ER Covalent Antagonist", "Complete ER Antagonist"],
        ["ER Antagonist"],
        ["ER-targeting Agent"],
        ["Hormone Therapy"],
    ),
    (["mFOLFIRI"], ["FOLFIRI Regimen"]),
    (
        ["FGFR1 Inhibitor", "FGFR2 Inhibitor", "FGFR3 Inhibitor", "FGFR4 Inhibitor"],
        ["FGFR Inhibitor"],
    ),
    (
        ["C179231"],
        [
            f"KRAS:p.{mut} targeted therapy"
            for mut in ["G12D", "G12R", "G12V", "G12A", "G12C", "G12S", "G13D"]
        ],  # https://evsexplore.semantics.cancer.gov/evsexplore/concept/ncit/C179231 ELI-002 (ELI-002 7P) contains seven KRAS mutated Amph-peptides (Amph-Peptide 7), including G12D, G12R, G12V, G12A, G12C, G12S and G13D.
        ["C228631"],  # C228631: KRAS targeting agent
    ),
    (["PI3K-beta Inhibitor"], ["PI3K Inhibitor"]),
    (
        ["pi3k inhibitor"],
        ["pi3k pathway inhibitor"],
        ["pi3k/akt pathway inhibitor", "pi3k/mtor pathway inhibitor"],
        ["pi3k/akt/mTOR pathway inhibitor"],
    ),
    (
        ["akt inhibitor"],
        ["akt pathway inhibitor"],
        ["pi3k/akt pathway inhibitor", "akt/mtor pathway inhibitor"],
        ["pi3k/akt/mTOR pathway inhibitor"],
    ),
    (
        ["mtor inhibitor"],
        ["mtor pathway inhibitor"],
        ["pi3k/mtor pathway inhibitor", "akt/mtor pathway inhibitor"],
        ["pi3k/akt/mTOR pathway inhibitor"],
    ),
    (
        ["EGFR inhibitor", "HER2 Inhibitor", "ERBB3 Inhibitor", "ERBB4 Inhibitor"],
        ["ErbB Inhibitor"],
    ),
    (["Lucitanib"], ["FGFR Inhibitor"]),  # already directly linked to VEGFR Inhibitor
    (["Smoothened Antagonist"], ["SMO targeted agent"], ["Hedgehog Pathway Inhibitor"]),
    (["folr1 antibody"], ["FOLR1-targeting Agent"]),
    (["Nucleoside analogues"], ["C1557"]),  # Pyrimidine Antagonist
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC11149917/#sec2
    (
        ["C188048"],
        ["KRAS:p.G12D inhibitor", "KRAS:p.G12V inhibitor"],
        ["KRAS:p.G12X inhibitor"],
        ["KRAS inhibitor"],
        ["C228631"],
    ),  # RMC-6236. C228631: KRAS targeting agent
    (
        ["C1663"],
        ["therapeutic vaccine"],
        ["C923"],
    ),  # Antineoplastic Vaccine - therapeutic vaccine - Vaccine
    (["mTORC inhibitor"], ["mTOR inhibitor"]),
    (["c106250"], ["anti-PD-L1 checkpoint inhibitor"]),  # Atezolizumab
    (
        ["C61612"],
        ["IGF1R inhibitor"],
        [
            "insulin signaling pathway inhibitor",
            "IGF pathway inhibitor",
            "IGF1R pathway inhibitor",
            "IGF receptor signaling pathway inhibitor",
        ],
    ),  # metformin https://www.nature.com/articles/srep23665
    # TODO: find spot for pathway member lists and gene name long forms
    (
        ["IGF2 inhibitor", "IGF1 inhibitor"],
        ["IGF inhibitor"],
        [
            "insulin signaling pathway inhibitor",
            "IGF pathway inhibitor",
            "IGF1R pathway inhibitor",
            "IGF receptor signaling pathway inhibitor",
        ],
    ),
    (
        ["IGF1R inhibitor"],
        [
            "insulin signaling pathway inhibitor",
            "IGF pathway inhibitor",
            "IGF1R pathway inhibitor",
            "IGF receptor signaling pathway inhibitor",
        ],
    ),
    (["CDK4 inhibitor", "CDK6 inhibitor"], ["cell-cycle pathway inhibitor"]),
    (
        ["C62554"],
        ["Base Excision Repair Pathway inhibitor", "Double Strand Break Repair pathway inhibitor"],
    ),  # parp inhibitor
    (
        [
            "Base Excision Repair Pathway inhibitor",
            "Double Strand Break Repair pathway inhibitor",
            "Homologous Recombination Repair pathway inhibitor",
        ],
        ["DNA repair pathway inhibitor"],
    ),
    (
        [
            "Base Excision Repair Pathway targeted agent",
            "Double Strand Break Repair pathway targeted agent",
            "Homologous Recombination Repair pathway targeted agent",
            "DNA Damage Inducer",  # b/c synthetic lethal targeting mechanisms
        ],
        ["DNA repair pathway targeted agent"],
    ),
    (["EGFR inhibitor"], ["ERBB inhibitor"], ["growth-factor signalling inhibitor"]),
    (
        ["C2167"],
        ["Receptor Tyrosine Kinase Inhibitor"],
        ["C1967"],
    ),  # EGFR Tyrosine Kinase Inhibitor -> Tyrosine Kinase Inhibitor
    (["MEK inhibitor", "RAS Inhibitor", "RAF Inhibitor"], ["MAPK pathway inhibitor"]),
    (
        [
            "ROS1 Inhibitor",
            "RET Inhibitor",
            "IGF1R Inhibitor",
            "KDR Inhibitor",
            "VEGFR Inhibitor",
            "KIT inhibitor",
            "ERBB2 Inhibitor",
            "ERBB3 Inhibitor",
            "ERBB4 Inhibitor",
            "C155765",  # TRK Inhibitor
            "MET Inhibitor",
        ],
        ["Receptor Tyrosine Kinase Inhibitor"],
    ),  # https://www.nature.com/articles/s41598-024-71687-7 https://pubmed.ncbi.nlm.nih.gov/10331988/ https://pmc.ncbi.nlm.nih.gov/articles/PMC4055838/ https://pubmed.ncbi.nlm.nih.gov/1656371/ https://pubmed.ncbi.nlm.nih.gov/15625120/
    (
        ["C185454"],
        ["YAP/TEAD Interaction Inhibitor"],
        ["HIPPO YAP/TAZ inhibitor"],
        ["HIPPO pathway inhibitor"],
    ),
    (["C259"], ["C258"]),  # Antineoplastic Antibiotic, 'Antibiotic
    (["Topoisomerase inhibitor", "platinum agent [C1450]"], ["DNA Damage Inducer"]),
    (["c150216"], ["APE1 Inhibitor", "REF1 Inhibitor"]),
    (["BRD4 inhibitor"], ["C128462"]),  # BRD2/3 already covered by targets
    (["C1946", "C223203", "C132686", "C128462", "C1748"], ["Epigenetic regulation targeted agent"]),
    (["VEGF Inhibitor", "VEGFR Inhibitor"], ["VEGF pathway inhibitor"]),
    (
        ["C1590"],
        ["C1590"],
        ["C223"],
        ["DNA Damage Inducer"],
        ["DNA repair pathway targeted agent"],
    ),  # https://go.drugbank.com/drugs/DB00515 Cisplatin -> Antineoplastic Alkylating Agent -> Alkylating Agent
    (
        ["AKT1 Inhibitor", "AKT2 Inhibitor", "AKT3 Inhibitor"],
        ["C155764"],  # AKT# inhibtor -> AKT inhibtor
    ),
    (["C147908"], ["c15445"]),  # Hormone therapy agent -> endocrine therapy
    (
        ["c152716"],
        ["c129670"],
    ),  # Tras-dex conojugate -> HER2 antibody  TODO: ask cam/melissa to review this as a match
    (["c131060"], ["c143250"]),
    (
        ["NVP-AEW54"],
        ["IGF-1R Inhibitor", "IGF1R Inhibitor"],
    ),  # https://pubmed.ncbi.nlm.nih.gov/15050915/
    (["C1557", "C1748", "C223", "C1661"], ["DNA Synthesis Inhibitor"]),
    (["HER2 antibody regimen"], ["HER2 inhibitor regimen"]),
    (["XS-03"], ["C177899"], ["PLK1 modulator"]),
    (["WEF-001"], ["C213143"]),  # C129823: anti-neoplastic ADC
    (["MK-4716"], ["C272"]),
    (["MPD-1"], ["C67502"]),
    (["bpi-572270", "ASKC189"], ["Pan-RAS Inhibitor"], ["C1902"]),  # C1902: Ras Inhibitor
    (["ABO2102"], ["C1663"]),  # C1663: Antienoplastic Vaccine
    (["ABSK211"], ["C217488"]),  # C217488: Pan-KRAS Inhibitor
    (["BG-85738"], ["Pan-RAS Inhibitor"]),
    (
        ["IX001 TCR-T", "KRAS TCR-transduced PBL"],
        ["C138180"],
    ),  # C138180: T-cell Receptor-engineered T-cells
    (["VB15010"], ["C62554"]),  # C62554: PARP inhibitor
    (["DAT-2645"], ["C224846"]),  # C224846: PARG inhibitor
    (["NW-101C"], ["PRAME-targeted TCR-T"], ["TCR-T"]),
    (["GSK3178022"], ["LRP6 bispecific antibody"], ["C202064"]),  # C202064: Wnt pathway inhibitor
    (["KSH01"], ["TCR-T"]),
    (["IPN01195"], ["C2336"]),  # C2336: Raf Kinase Inhibitor
    (
        ["HSK46256", "VB15010"],
        ["C220623"],
    ),  # C220623: PARP1 Inhibitor https://aacrjournals.org/cancerres/article/85/8_Supplement_2/LB014/761407/Abstract-LB014-HSK46256-a-highly-selective-and https://clinicaltrials.gov/study/NCT06819215
    (
        ["HSK42360", "C170951", "C92591", "C134967"],
        ["BRAF-V600 Inhibitor"],
        ["C155322"],
    ),  # https://ascopubs.org/doi/10.1200/JCO.2025.43.16_suppl.3109
    (
        ["ABSK211"],
        ["C217488"],
    ),  # C217488: Pan-KRAS Inhibitor https://www.abbisko.com/newsDetail/253.html
    (
        ["ABO2102"],
        ["KRAS mRNA vaccine"],
        ["C228631"],  # C228631: KRAS-targetinga agent
    ),
    (
        ["CLSP-5282"],
        ["C203828", "KRAS:p.G12V targeted agent"],
    ),  # https://www.clasptx.com/press-release-publications/clasp-therapeutics-unveils-first-in-class-kras-t-cell-engager-clsp-5282-at-aacr-2026
    (
        ["HB0045", "HB0038", "HB0039"],
        ["C203020"],
    ),  # https://pubmed.ncbi.nlm.nih.gov/39738003/ C203020: CD73 inhibitor
    (
        ["ASN-3186"],
        ["C212986"],
    ),  # C212986: USP1 inhibitor https://aacrjournals.org/cancerres/article/84/6_Supplement/7147/738930/Abstract-7147-ASN-3186-is-a-potent-and-selective
]

# non-specific nodes that tend to cause overmatching when using the graph traversal for matching
# EXCLUDE_NODES = {"c15542", "c308"}
EXCLUDE_NODES = {"c15262", "c15542"}
EXCLUDE_PARENTS = {"c20401": ["c308"]}


CUSTOM_SYNONYMS = {
    "c2336": ["Raf Inhibitor"],
    "FXS4640": ["XS-03"],
    "HER2 antibody regimen": [
        "HER2 dual-antibody therapy"
    ],  # there isn't a prefect fit here but this is the closest to a std term we get for this
    "MPD-1": [
        "Maleimide-KGDEVD-Doxorubicin"
    ],  # https://aacrjournals.org/cancerres/article/86/7_Supplement/1320/776983/Abstract-1320-Interim-results-of-clinical-trial
    "Pooled Mutant KRAS-Targeted Long Peptide Vaccine ": ["kras long peptide vaccine"],
    "C138180": ["TCR-T"],
    "ErBB Inhibitor": ["ErBB-family Inhibitor"],
    "C227669": ["212Pb therapy"],
    "S241656": ["BDTX-4933"],
}


def load_custom_paths_to_graph(
    graph: nx.DiGraph,
    name2code: dict[str, set[str]],
    preffered_names: dict[str, str],
    paths: list[set[str]],
):
    """Add custom child-to-parent paths after resolving names to codes and registering new terms."""
    for child_nodes, parent_nodes in zip(paths, paths[1:]):
        assert not isinstance(child_nodes, str)
        assert not isinstance(parent_nodes, str)
        # first map to ncit codes where possible
        mapped_child_nodes = set()
        for node in child_nodes:
            node = node.casefold()
            mapped_child_nodes.update(name2code.get(node, [node]))

        mapped_parent_nodes = set()
        for node in parent_nodes:
            node = node.casefold()
            mapped_parent_nodes.update(name2code.get(node, [node]))

        # for names not in codes, add to name2code
        for name in child_nodes + parent_nodes:
            name = name.casefold()
            if not compile_pattern(r"^c\d+$").match(name) and name not in name2code:
                name2code[name] = set([name])
                preffered_names[name] = name

        # now make every edge combination
        for child_node in mapped_child_nodes:
            for parent_node in mapped_parent_nodes:
                graph.add_edge(parent_node, child_node)


def load_drug_graph(ncit_file, custom_edges=[]):
    """Build grouped drug graph records from preprocessed NCIT data and optional custom paths.

    Returns:
        A dataframe containing group_id, codes, names, preferred_name, parent codes,
        and definitions keyed by the original term codes.
    """
    df = read_jsonl(ncit_file)
    df["id"] = df["id"].str.casefold()
    df = df[~df["id"].isin(EXCLUDE_NODES)]
    assert df["id"].isna().sum() == 0

    # Keep definitions attached to original codes even when graph nodes are collapsed.
    definitions = {
        row["id"]: row["definition"]
        for _, row in df.iterrows()
        if isinstance(row.get("definition"), str) and row["definition"].strip()
    }
    g = nx.DiGraph()

    def add_edge(src, tgt):
        """Add a parent-to-child graph edge unless both endpoints are the same."""
        if src == tgt:
            return
        g.add_edge(src, tgt)

    name2code: dict[str, set[str]] = {}

    preferred_names = {}

    for _, row in df.iterrows():
        g.add_node(row["id"])
        if row["name"] is not None:
            name = compile_pattern(r"\s\s+", flags=re.IGNORECASE).sub(" ", row["name"]).casefold()
            name2code[name] = {row["id"]}
            preferred_names[row["id"]] = name

            for name in set(row["synonyms"]) | set(row["xrefs"]):
                name2code.setdefault(name, set()).add(row["id"])

    def getadd_code(term) -> set[str]:
        """Resolve a term to codes, registering generated aliases and new terms when necessary."""
        term = term.casefold()
        if term not in name2code:
            if not compile_pattern(r"^c\d+$").match(term):
                if term not in preferred_names:
                    preferred_names[term] = term
                codes = set()
                alias_terms = expand_therapy_aliases([term])
                if "inhibition" in alias_terms:
                    print("getaddcode", term)
                for alias in alias_terms:
                    codes.update(name2code.get(alias, set()))
                if not codes:
                    codes.add(term)

                for alias in alias_terms:
                    name2code.setdefault(alias, set()).update(codes)
                return codes
            name2code[term] = set([term])
        return set(name2code[term])

    for _, row in df.iterrows():
        for parent in row["parents"]:
            parent = parent.casefold()
            if parent in EXCLUDE_PARENTS.get(row["id"], []):
                continue
            if g.has_node(parent):
                add_edge(parent, row["id"])
        for name in row["synonyms"] + [row["name"]] + row["xrefs"]:
            name = compile_pattern(r"\s\s+", flags=re.IGNORECASE).sub(" ", name).casefold()
            name2code.setdefault(name, set()).add(row["id"])

        if hasattr(row["has_salt_or_ester_form"], "__iter__"):
            for child in row["has_salt_or_ester_form"]:
                add_edge(row["id"], child.casefold())

    for _, row in df.iterrows():
        if hasattr(row["chemotherapy_regimen_has_component"], "__iter__"):
            if len(row["chemotherapy_regimen_has_component"]) == 1 and any(
                [
                    "monotherapy" in name.casefold()
                    for name in row["synonyms"] + [row["name"]] + row["xrefs"]
                ]
            ):
                child = row["chemotherapy_regimen_has_component"][0]
                add_edge(row["id"], child.casefold())
                add_edge(child.casefold(), row["id"])

    for _, row in df.iterrows():
        agent_types = set()
        for name in row["synonyms"] + [row["name"]] + row["xrefs"]:
            m = compile_pattern(
                r"(inhibitor|antagonist|agonist|((targeted|directed)[\s-]agents?|therap(ies|y)))",
                flags=re.IGNORECASE,
            ).search(name)
            if m:
                agent_types.add(m.group(1))
        if not agent_types:
            agent_types.add("targeted agent")

        for agent_type in agent_types:
            for gene in row["has_gene_target"]:
                parent = f"{gene} {agent_type}"
                parent_codes = getadd_code(parent)
                for parent_code in parent_codes:
                    add_edge(parent_code, row["id"])

    for path_group in custom_edges:
        load_custom_paths_to_graph(g, name2code, preferred_names, path_group)

    # now make anti-GENEX mAb -> anti-GENEX Ab | GENEX Ab -> GENEX Inhibitor rules
    new_edges = []
    for name in sorted(name2code):
        new_edges.extend(generate_antibody_ancestors(name))
        new_edges.extend(generate_vax_ancestors(name))

    for src_term, tgt_term in new_edges:
        for src in getadd_code(src_term):
            for tgt in getadd_code(tgt_term):
                add_edge(src, tgt)

    for name in list(name2code):
        for parent, child in generate_generic_inhibitor_ancestors(name):
            for parent_code in getadd_code(parent):
                for child_code in getadd_code(child):
                    add_edge(parent_code, child_code)

    for name, codes in list(name2code.items()):
        combined_codes = set() | codes
        alias_terms = expand_therapy_aliases([name])

        for alias in alias_terms:
            combined_codes.update(name2code.get(alias, set()))
        for alias in alias_terms | {name}:
            name2code[alias] = combined_codes

    # # for our purposes: the following are used interchangeably
    for name in list(name2code):
        # inhibitor == inhibition
        m = compile_pattern(r"\b(inhibit((ors?|ion)\s*))$", flags=re.IGNORECASE).search(name)
        if m:
            prefix = name[: len(name) - len(m.group(1))].strip()
            names = [prefix + " inhibit" + suffix for suffix in ["or", "ors", "ion"]]
            combined_codes = set().union(*[name2code.get(name, set()) for name in names])
            for name in names:
                name2code[name] = combined_codes
            parent_term = prefix + " targeted agent"
            for parent_code in getadd_code(parent_term):
                for child_code in combined_codes:
                    add_edge(parent_code, child_code)

    # make custom pathway edges based on pathway members
    pathway_edges = []
    for pathway_name, members in PATHWAY_TARGETS.items():
        pathway_edges.append((f"{pathway_name} pathway inhibitor", f"{pathway_name} inhibitor"))
        for member in members:
            pathway_edges.append((f"{pathway_name} pathway inhibitor", f"{member} inhibitor"))

    for parent_name, child_name in pathway_edges:
        for code in getadd_code(parent_name):
            for child_code in getadd_code(child_name):
                if not g.has_edge(code, child_code):
                    add_edge(code, child_code)

    # make generic relationships for pathway inhibitors based on existing pathway drugs
    for name in list(name2code):
        pathway_edges.extend(generate_generic_pathway_children(name))

    for parent_name, child_name in pathway_edges:
        for code in getadd_code(parent_name):
            for child_code in getadd_code(child_name):
                if not g.has_edge(code, child_code):
                    add_edge(code, child_code)

    # expand all synynoms
    for name, codes in list(name2code.items()):
        combined = codes
        synonyms = expand_therapy_aliases({name})

        for code in codes:
            for name in CUSTOM_SYNONYMS.get(code, []):
                name2code.setdefault(name.casefold(), set()).add(code)
        for syn in synonyms:
            combined |= name2code.get(syn, set([syn]))

        for syn in synonyms | {name}:
            name2code[syn] = combined

    code2name = {}
    for name, codes in name2code.items():
        for code in codes:
            code2name.setdefault(code, set()).add(name)

    # for each regimen, make ancestor regimens based on the first part of the name
    # queue = [n for n in list(name2code) if compile_pattern(r"^\w+ regimen$").match(n)]
    # names_seen = set()
    # new_edges = []
    # while queue:
    #     name = queue.pop(0)
    #     prefix = name[: -len(" regimen")]
    #     names_seen.add(name)

    #     for parent_code, _ in g.in_edges(name2code.get(prefix, [])):
    #         if parent_code in preferred_names:
    #             parent_name = preferred_names[parent_code]
    #             if (
    #                 "regimen" not in parent_name
    #                 and "combination" not in parent_name
    #                 and " + " not in parent_name
    #                 and parent_name.count("/") < 2
    #             ):
    #                 new_name = parent_name + " regimen"
    #                 if new_name not in names_seen:
    #                     new_edges.append((new_name, name))
    #                     queue.append(new_name)

    # for parent_name, child_name in new_edges:

    #     for code in getadd_code(parent_name):
    #         for child_code in getadd_code(child_name):
    #             if not g.has_edge(code, child_code):
    #                 add_edge(code, child_code)

    logging.info("finished loading NCIt Graph")

    # for name, codes in name2code.items():
    #     if len(codes) > 1:
    #         codes = [code for code in codes if compile_pattern(r"^c\d+$").match(code)]
    #         if len(codes) > 1:
    #             for code1, code2 in itertools.permutations(codes, 2):
    #                 add_edge(code1, code2)

    logging.info("converting graph to dataframe")
    rows = []
    for node in g.nodes:
        parents = []
        for parent, _ in g.in_edges(node):
            parents.append(parent)
        if node not in code2name:
            # likely not a drug
            continue
        names = code2name[node]
        preferred_name = preferred_names[node]
        rows.append(
            {
                "parents": parents,
                "names": names,
                "preferred_name": preferred_name,
                "codes": node,
                "definitions": {node: definitions[node]} if node in definitions else {},
            }
        )

    result_df = pd.DataFrame.from_records(rows)
    result_df["group_id"] = result_df["codes"].apply(lambda code: {code})
    # squash circle nodes or nodes with overlapping names
    logging.info("collapsing cliques")
    for component in nx.strongly_connected_components(g):
        component = set(component)
        result_df["group_id"] = result_df["group_id"].apply(
            lambda group: group if len(group & component) == 0 else group | component
        )
    result_df["group_id"] = result_df.group_id.apply(lambda group: "-".join(sorted(group)))

    def agg_lists(list_of_lists):
        """Combine non-missing collections into a sorted list of unique values."""
        return sorted(set(itertools.chain.from_iterable(list_of_lists.dropna())))

    def agg_definitions(mappings):
        """Preserve each original code's definition in a collapsed graph record."""
        return {code: definition for mapping in mappings for code, definition in mapping.items()}

    result_df = (
        result_df.sort_values(["codes"])
        .groupby("group_id")
        .agg(
            {
                "parents": agg_lists,
                "names": agg_lists,
                "codes": "unique",
                "preferred_name": "first",
                "definitions": agg_definitions,
            }
        )
        .reset_index()
    )

    return result_df
