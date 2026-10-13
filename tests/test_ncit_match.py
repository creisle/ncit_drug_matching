import pandas as pd
import pytest

from ncit_drug_matching.match import check_ncit_code_error, match_drugs


class MockNCItGraph:
    def more_specific(self, *pos, **kwargs):
        return []

    def less_specific(self, *pos, **kwargs):
        return []

    def expand_terms(self, terms):
        return terms


TEST_CASE_MATCHES = [
    ("Platinum Doublet [c162261]", "Platinum Doublet [c162261]"),
    ("anti–PD-1/PD-L1 checkpoint inhibitor", "Atezolizumab [c106250]"),
    ("Fisogatinib [c123826]", "FGFR4 inhibitor fisogatinib"),
    ("Medroxyprogesterone Acetate [c1155]", "endocrine therapy [c15445]"),  # ?
    ("PI3K Inhibitor [c2152]", "PI3K-beta Inhibitor AZD8186"),
    ("Raf Kinase Inhibitor [c2336]", "raf/mek inhibitor vs-6766 [c80060]"),
    ("Raf Kinase Inhibitor [c2336]", "dual raf/mek inhibitor"),
    ("raf kinase inhibitors", "VS-6766 (dual RAF/MEK inhibitor)"),
    ("braf inhibitor (broad)", "pan-RAF Kinase Inhibitor TAK-580 [c106254]"),
    ("mtor inhibitor", "mTORC1/2 inhibitor"),
    ("temsirolimus", "PI3K/MTOR pathway (targeted therapy)"),
    ("IGF inhibitor", "IGF signaling (targeted therapy)"),
    ("IGF inhibitor", "insulin signaling pathway (targeted therapy)"),
    ("IGF inhibitor", "IGF1R/PI3K/mTOR pathway (targeted therapy)"),
    ("IGF inhibitor", "IGF receptor signaling (targeted therapy)"),
    ("mTOR inhibitor", "AKT-mTOR pathway (targeted therapy)"),
    ("MTOR inhibitor", "mTOR pathway (targeted therapy)"),
    ("AR inhibitor", "AR (targeted therapy)"),
    ("JAK/STAT inhibitor", "JAK-STAT (targeted therapy)"),
    ("HPV RNA vaccines", "HPV16 E6/7 mRNA Vaccine BNT113 [c178403]"),
    ("Metformin", "IGF receptor signaling (targeted therapy)"),
    ("metformin", "IGF1R signaling (targeted therapy)"),
    ("metformin", "IGF pathway (targeted therapy)"),
    ("metformin", "IGF1R inhibitor"),
    ("CDK4/6 inhibitor", "cell-cycle pathway targeted agent"),
    ("growth-factor signalling (targeted therapy)", "ERBB inhibitor"),
    ("EGFR inhibitor", "Receptor Tyrosine Kinase Inhibitor"),
    ("PARP inhibitor", "DNA repair pathway (targeted therapy)"),
    ("immune checkpoint inhibitor", "Immune checkpoint inhibition"),
    ("immune checkpoint inhibitor", "immunotherapy"),
    ("immune checkpoint inhibitor", "immunotherapy (targeted therapy)"),
    ("immune checkpoint inhibitor", "CD274 (targeted therapy)"),
    ("HDAC inhibitor", "Epigenetic regulation targeted agent"),
    ("MEK inhibitor", "MAPK pathway (targeted therapy)"),
    ("immune checkpoint inhibitor", "Immunotherapy [c15262]"),
    ("immune checkpoint inhibitor", "Immune Checkpoint Inhibitor [c143250]"),
    ("mTOR inhibitor", "mtor kinase inhibitor"),
    ("immune checkpoint inhibitor", "Immunotherapeutic Agent [c308]"),
    ("Antibiotic", "anthracyclines"),
    ("ESR1 inhibitor", "endocrine therapy [c15445]"),
    ("fog-001 [c201235]", "Wnt pathway inhibitor"),
    ("KRAS p.G12C inhibitors", "KRAS G12C inhibitor"),
    ("VEGF pathway inhibitor", "vegfr inhibitor (broad)"),
    ("AKT/MTOR pathway targeted therapy", "AKT3 inhibitor"),
    ("SOS1:KRAS interaction inhibitor", "SOS1 Inhibitor"),
    pytest.param(
        "Immunotherapy",
        "Antiviral agent",
        marks=pytest.mark.skip(reason="TODO: should these match?"),
    ),
    ("Gemcitabine [C66876]", "DNA Synthesis Inhibitor"),
    ("Regorafenib [c78204]", "Tyrosine Kinase Inhibitor [c1967]"),
    pytest.param(
        "13-deoxydoxorubicin [1S9VO1DQG5]",
        "Doxorubicin",
        marks=pytest.mark.skip(reason="TODO: need additional data to match analogues"),
    ),
    pytest.param(
        "Hypomethylating agent",
        "Methylation (targeted therapy)",
        marks=pytest.mark.skip(reason="TODO"),
    ),
    ("anti egfr therapy", "anti-EGFR antibody"),
    ("anti egfr therapy", "Cetuximab"),
    ("anti egfr therapy", "panitumumab"),
    ("anti-egfr [c122777]", "Anti-EGFR Monoclonal Antibody"),
    ("anti-egfr [c122777]", "Cetuximab"),
    ("anti-egfr [c122777]", "panitumumab"),
    ("anti-her-2 antibody [c129670]", "Trastuzumab"),
    ("c122777", "c133878"),
    ("egfr-targeting agent [c163952]", "anti-EGFR therapy"),
    ("egfr-targeting agent", "mobocertinib"),
    ("egfr-targeting agent", "anti-EGFR therapy"),
    ("fam-trastuzumab deruxtecan-nxki [c128799]", "fam-trastuzumab deruxtecan-nxki"),
    ("Immune Checkpoint Inhibitor [c143250]", "PD-L1 inhibitor"),
    ("Immune Checkpoint Inhibitor [c143250]", "PD-1 inhibitor"),
    ("raf inhibitor", "braf inhibitor"),
    ("ER antagonist", "Complete Estrogen Receptor Antagonist"),
    ("endocrine therapy", "Tamoxifen"),
    ("ER antagonist", "Fulvestrant"),
    ("endocrine therapy", "ER antagonist"),
    ("KRAS G12D-targeted therapy", "cancer vaccine ELI-002 7P"),
    ("fgfr inhibitor [c155727]", "lucitanib"),
    ("erbb inhibitors", "afatinib"),
    ("KRAS G12C Inhibitor", "adagrasib"),
    ("MEK Inhibitor", "IMM-1-104"),
    (
        "immune checkpoint inhibitor combination (anti–LAG-3 + anti–PD-1)",
        "Immune Checkpoint Inhibitor",
    ),
    ("IGF pathway-directed approaches", "IGF-targeted therapy"),
    ("Antiviral agent", "HPV16 E6/7 Vaccine"),
    ("HPV16 therapeutic vaccine strategies", "hpv16/18 e6/e7 dna vaccine"),
    ("HPV16 therapeutic vaccine strategies", "HPV16 E6/7 mRNA Vaccine BNT113"),
    ("anti-HER2 therapy (broad)", "erbb2 inhibitor"),
    ("anti-HER2 therapy (e.g., trastuzumab-based)", "erbb2 inhibitor"),
    ("FGFR4 inhibitor (fisogatinib/BLU-554 class)", "Fisogatinib [c123826]"),
    ("epha3 targeted agent", "Ifabotuzumab"),
    ("epha3 inhibitor", "Ifabotuzumab"),
    ("topoisomerase inhibitor", "camptothecin"),
    ("topoisomerase inhibitor", "camptothecins"),
    ("KRAS G12D targeted therapy", "RMC-6236"),
    ("EGFR-targeting Agent [C163952]", "Anti-EGFR antibody therapy"),
    (
        "EGFR-targeting Agent [C163952]",
        "Anti-EGFR antibody therapy (Cetuximab [c1723], Panitumumab [c1857])",
    ),
    ("pkmyt1 inhibitor +/- atr inhibitor", "PKMYT1 inhibitor"),
    (
        "RMC-6236 (RAS(ON) multi-selective inhibitor)",
        "RAS(ON) multi-selective inhibitor (e.g., RMC-6236)",
    ),
    ("platinum or taxane chemotherapy", "paclitaxel [DB01229]"),
    pytest.param(
        "adp-a2m4cd8 [c162804]",
        "MAGEA4-directed TCR-T cell therapy",
        marks=pytest.mark.skip(reason="TODO"),
    ),
    ("Checkpoint Blockade Immunotherapy [c131060]", "Immune Checkpoint Inhibitor [c143250]"),
    ("anti-EGFR monoclonal antibody therapy", "EGFR-targeting antibodies / EGFR inhibitors"),
    ("Platinum Compound [c1450]", "Platinum chemotherapy"),
    ("Pembrolizumab [c106432]", "Immunotherapy [c15262]"),
    ("PD-1/PD-L1 inhibitor monotherapy", "Immune Checkpoint Inhibitor [c143250]"),
    ("PD-1 inhibitor monotherapy", "Immune Checkpoint Inhibitor [c143250]"),
    ("PD-1/PD-L1 inhibitors", "Immune Checkpoint Inhibitor [c143250]"),
    ("Pembrolizumab [c106432] / Atezolizumab [c106250]", "Immune Checkpoint Inhibitor [c143250]"),
    ("talazoparib regimen [c160120]", "parp inhibitor regimen"),
    ("olaparib regimen", "parp inhibitor regimen"),
    ("SHP2 Inhibitor [C185612]", "Wnt/β-catenin pathway inhibitor (investigational)"),
    ("HER2 inhibitor regimen", "trastuzumab + cisplatin"),
    ("Cetuximab [c1723]", "Anti-EGFR monoclonal antibody therapy"),
    pytest.param(
        "HER2 dual-antibody therapy",
        "ERBB2 Antibody [c129670]",
        marks=pytest.mark.skip(
            reason="Uncertain whether dual-antibody therapy should match a general HER2 antibody class"
        ),
    ),
    (
        "Tyrosine Kinase Inhibitor [c1967]",
        "Pan-ERBB tyrosine kinase inhibitor / exon 20 inhibitor strategies",
    ),
    ("Tyrosine Kinase Inhibitor [c1967]", "HER2 tyrosine kinase inhibitor"),
    ("Tyrosine Kinase Inhibitor [c1967]", "HER2-directed antibody therapy"),
    ("Poly(ADP-ribose) polymerase inhibitor (PARP inhibitor)", "PARP Inhibitor [c62554]"),
    ("Oxaliplatin", "Platinum Compound [c1450]"),
    (
        "KRAS G12V–directed adoptive T-cell therapy (TCR-T / engineered T cells)",
        "KRAS G12X inhibitor",
    ),
    ("EGFR-targeting Agent [C163952]", "Receptor Tyrosine Kinase Inhibitor"),
    ("TRK inhibitor (class)", "Receptor Tyrosine Kinase Inhibitor"),
    ("Raf Kinase Inhibitor [c2336]", "MAPK-pathway inhibition trial strategies"),
    ("MAPK-pathway inhibition trial strategies", "mek inhibitor"),
    ("KRAS G12V–directed adoptive cellular therapy (TCR/T-cell)", "KRAS G12X inhibitor"),
    ("MEK1/2 inhibitor", "RAS/MAPK pathway inhibition strategies"),
    (
        "RAS/MAPK pathway inhibitor strategy (SHP2/SOS1/pan-RAS(ON)/RAF/MEK/dual RAF-MEK classes)",
        "Raf Kinase Inhibitor [c2336]",
    ),
    (
        "RAS/MAPK pathway inhibitor strategy (SHP2/SOS1/pan-RAS(ON)/RAF/MEK/dual RAF-MEK classes)",
        "SOS1:KRAS interaction inhibitor",
    ),
    (
        "RAS/MAPK pathway inhibitor strategy (SHP2/SOS1/pan-RAS(ON)/RAF/MEK/dual RAF-MEK classes)",
        "mek inhibitor",
    ),
    ("Antibody Therapy", "Antibody"),
    ("PEMBROLIZUMAB", "PD-1 inhibitor monotherapy"),
    ("PEMBROLIZUMAB", "PD1 Inhibitor [c124946]"),
    ("PEMBROLIZUMAB", "PD-1/PD-L1 inhibitor class"),
]


@pytest.mark.parametrize("drug1,drug2", TEST_CASE_MATCHES)
def test_match_drugs(drug1, drug2, ncit_graph):
    df = pd.DataFrame.from_records([{"col1": drug1, "col2": drug2}])
    df["drug_match"] = match_drugs(df, "col1", "col2", ncit_graph)

    assert df["drug_match"].all()

    df["drug_match"] = match_drugs(df, "col2", "col1", ncit_graph)

    assert df["drug_match"].all()


DIRECTIONAL_MATCHES = [("mTOR Inhibitor [C2201]", "temsirolimus [c1844]")]


@pytest.mark.parametrize("drug1,drug2", DIRECTIONAL_MATCHES)
def test_match_drugs_directional(drug1, drug2, ncit_graph):
    df = pd.DataFrame.from_records([{"col1": drug1, "col2": drug2}])
    df["drug_match"] = match_drugs(df, "col1", "col2", ncit_graph, directional=True)

    assert df["drug_match"].all()

    df = pd.DataFrame.from_records([{"col1": drug2, "col2": drug1}])
    df["drug_match"] = match_drugs(df, "col1", "col2", ncit_graph, directional=True)

    assert not df["drug_match"].any()


DIRECT_MATCHES = [("temsirolimus [c1844]", "temsirolimus regimen [c160123]")]


@pytest.mark.parametrize("drug1,drug2", DIRECT_MATCHES)
def test_match_drugs_direct(drug1, drug2, ncit_graph):
    df = pd.DataFrame.from_records([{"col1": drug1, "col2": drug2}])
    df["drug_match"] = match_drugs(df, "col1", "col2", ncit_graph, no_tree=True)

    assert df["drug_match"].all()


# will need to decide if we want to try matching these kinds.
# collecting these for if we do a less-specific matching algorithm later
PARTIAL_MATCHES = [
    ("b-raf inhibitor [c155322]", "dual raf/mek inhibitor"),
    ("b-raf inhibitor [c155322]", "raf/mek inhibitor vs-6766 [c80060]"),
    ("Regorafenib [c184955]", "raf/mek inhibitor vs-6766 [c80060]"),
]

NOMATCH_TEST_CASES = [
    ("ribociclib + letrozole", "CDK4/6 inhibitor (e.g., palbociclib)"),
    pytest.param(
        "ribociclib + letrozole",
        "endocrine therapy (e.g., letrozole, tamoxifen, fulvestrant)",
        marks=pytest.mark.skip(reason="TODO: problem with NCIt heirarchy"),
    ),
    ("Immunotherapy [c15262]", "BRAF Inhibitor"),
    ("Immunotherapy", "CDK4/6 inhibitor"),
    ("CDK4/6 inhibitor", "CDK9 inhibitor"),
    ("Immunotherapy [c15262]", "Trastuzumab [c1647]"),
    ("Immunotherapy [c15262]", "Antibody"),
    ("Immunotherapy [c15262]", "Cetuximab"),
    ("Immune Checkpoint Inhibitor [c15262]", "Trastuzumab [c1647]"),
    (
        "HER2 dual-antibody therapy",
        "Tyrosine Kinase Inhibitor [c1967]",
    ),  # TKI is a small molecule inhibitor, should not match Ab
    (
        "Pan-HER inhibitors (neratinib-class)",
        "anti her3 mabs",
    ),  # neratinib is a TKI is a small molecule inhibitor, should not match Ab
] + PARTIAL_MATCHES


@pytest.mark.parametrize("drug1,drug2", NOMATCH_TEST_CASES)
def test_nomatch_drugs(drug1, drug2, ncit_graph):
    df = pd.DataFrame.from_records([{"col1": drug1, "col2": drug2}])
    df["drug_match"] = match_drugs(df, "col1", "col2", ncit_graph)

    assert not df["drug_match"].any()


# test cases that do not require NCIt/GraphKB knowledge but can be matched based on parsing the input names
NAME_TEST_CASE_MATCHES = [
    ("PARP inhibitor", "PARP1 (targeted therapy)"),
    ("FGFR1 inhibitor", "fgfr inhibitor (targeted)"),
    ("mutant-specific PIK3CA inhibitor", "PIK3CA inhibitor"),
    ("BRAF inhibitor", "BRAF (targeted therapy)"),
    ("mTOR inhibitor", "mtor kinase inhibitor"),
    ("PIK3CA inhibitor", "mutant-specific PIK3CA inhibitor"),
    ("VEGF inhibitor", "VEGFA (targeted therapy)"),
    ("PDGFR inhibitor", "PDGFRB (targeted therapy)"),
    ("KRAS G12D Inhibitor [c207236]", "KRAS:p.G12D inhibitor"),
    ("TIM3 antibody", "anti-tim-3 monoclonal antibody [c141146]"),
    ("pan-HER kinase inhibitor", "HER inhibitor"),
    ("cannabinoid receptor targeted agent", "cannabinoid receptor agonist"),
    ("ROR1 targeted agent", "ROR1 Antibody [c113510]"),
    ("RAF kinase targeted agent", "RAF inhibitor"),
    ("RAF kinase targeted agent", "RAF targeted agent"),
    pytest.param(
        "PRMT5-MTA complex inhibitor",
        "Cooperative MTA-PRMT5 Inhibitor(s)",
        marks=pytest.mark.skip(reason="TODO"),
    ),
]


@pytest.mark.parametrize("drug1,drug2", NAME_TEST_CASE_MATCHES)
def test_name_match_drugs(drug1, drug2):
    ncit = MockNCItGraph()
    df = pd.DataFrame.from_records([{"col1": drug1, "col2": drug2}])
    df["drug_match"] = match_drugs(df, "col1", "col2", ncit)

    assert df["drug_match"].all()


@pytest.mark.parametrize(
    "drug1,drug2",
    [
        pytest.param(
            "Alpelisib", "alpelisib-fulvestrant [c165843]", marks=pytest.mark.skip(reason="TODO")
        ),
        ("PEMBROLIZUMAB [CHEMBL3137343]", "Immune Checkpoint inhibitor + TIM3 antibody"),
    ],
)
def test_match_drugs_non_enforce(drug1, drug2, ncit_graph):
    df = pd.DataFrame.from_records([{"col1": drug1, "col2": drug2}])
    df["drug_match"] = match_drugs(df, "col1", "col2", ncit_graph, enforce_combinations=False)

    assert df["drug_match"].all()


@pytest.mark.parametrize(
    "drug_name,error",
    [
        ("Decitabine and Cedazuridine [c115102]", set()),
        ("Immune checkpoint inhibitor [C143250]", set()),
        ("BET inhibitor + Immune checkpoint inhibitor [C143250]", set()),
        ("gemcitabine + HDAC Inhibitor [C1946] + ganciclovir", set()),
        ("thc and cbd mixture [c71037]", set()),
        ("carboplatin/pemetrexed [c136284]", set()),
        ("ramucirumab/docetaxel [c136285]", set()),
        ("bevacizumab/erlotinib [c37557]", set()),
        (
            "Autologous HLA-A*11:01 KRASG12V-specific TCR-expressing CD8- and CD4-positive T-lymphocytes AFNT-211 [c204799]",
            set(),
        ),
        ("mTOR inhibitor [c94703]", {"c94703"}),
        ("mirvetuximab soravtansine [c118690]", {"c118690"}),
        ("PI3K Inhibitor [c162070] / mTOR inhibitor", {"c162070"}),
        ("Immune Checkpoint Inhibitor [c15262]", {"c15262"}),
        ("Radiation Therapy [c15382]", {"c15382"}),
        ("XPO1 inhibitor [c90568]", {"c90568"}),
        ("AMG 193 [c200253]", {"c200253"}),
        ("Checkpoint Kinase Inhibitor [c66961]", {"c66961"}),
        ("PI3K inhibitor [c115111]", {"c115111"}),
        (
            "AKT inhibitor [c98306] / PI3K inhibitor [c115111] / mTOR inhibitor [c2201]",
            {"c115111", "c98306"},
        ),
        ("avapritinib [c124910]", {"c124910"}),
        ("RP-6306 [c190235]", {"c190235"}),
        ("EGFR inhibitor [c66940]", {"c66940"}),
        ("platinum agent [c1450]", set()),
        ("mTOR inhibitor [c2201]", set()),
        ("CDK4/6 inhibitor [c49176]", {"c49176"}),
        ("endocrine therapy [c15797]", {"c15797"}),
        ("MEK inhibitor [c66939]", {"c66939"}),
        ("poziotinib [c118289]", {"c118289"}),  # siblings
        ("Taletrectinib [c141720]", {"c141720"}),
        ("hedgehog pathway inhibitor [c82385]", {"c82385"}),
    ],
)
def test_check_ncit_code_error(drug_name, error, ncit_graph):
    has_error = check_ncit_code_error(drug_name, ncit_graph)
    assert error == has_error


@pytest.mark.parametrize(
    "combination,regimen",
    [
        ("trastuzumab + cisplatin", "trastuzumab regimen"),
        ("trastuzumab + cisplatin", "cisplatin regimen"),
        ("cisplatin + trastuzumab", "trastuzumab regimen"),
        ("trastuzumab + cisplatin + cetuximab", "cisplatin regimen"),
    ],
)
def test_combination_matches_component_regimen(combination, regimen):
    """A broad regimen may contain either named component of a combination."""
    graph = MockNCItGraph()
    df = pd.DataFrame([{"first": combination, "second": regimen}])
    assert match_drugs(df, "first", "second", graph) == [True]
    assert match_drugs(df, "second", "first", graph) == [True]
    assert match_drugs(df, "second", "first", graph, directional=True) == [True]
    assert match_drugs(df, "first", "second", graph, directional=True) == [False]


@pytest.mark.parametrize("single", ["trastuzumab", "cisplatin", "cetuximab regimen"])
def test_regimen_matching_preserves_required_components(single):
    """A combination must not match a single agent or an unrelated regimen."""
    graph = MockNCItGraph()
    df = pd.DataFrame([{"first": "trastuzumab + cisplatin", "second": single}])
    assert match_drugs(df, "first", "second", graph) == [False]
    assert match_drugs(df, "second", "first", graph) == [False]


def test_explicit_regimen_components_remain_required():
    """Naming an explicit regimen does not waive its listed components."""
    graph = MockNCItGraph()
    df = pd.DataFrame(
        [
            {
                "first": "trastuzumab regimen (trastuzumab + cisplatin)",
                "second": "trastuzumab + cetuximab",
            }
        ]
    )
    assert match_drugs(df, "first", "second", graph) == [False]
    assert match_drugs(df, "second", "first", graph) == [False]


@pytest.mark.parametrize(
    "other,expected",
    [
        ("trastuzumab", True),
        ("cisplatin", False),
        ("trastuzumab + cisplatin", True),
        ("cetuximab", False),
    ],
)
def test_optional_component_does_not_replace_required_drug(other, expected):
    """Optional inclusion permits either full or base therapy, while preserving its required drug."""
    graph = MockNCItGraph()
    df = pd.DataFrame([{"first": "trastuzumab (± cisplatin)", "second": other}])
    assert match_drugs(df, "first", "second", graph) == [expected]
    assert match_drugs(df, "second", "first", graph) == [expected]


def test_relaxed_matching_still_includes_optional_components():
    """Disabling combination enforcement retains matching through an optional component."""
    graph = MockNCItGraph()
    df = pd.DataFrame([{"first": "trastuzumab (± cisplatin)", "second": "cisplatin"}])
    assert match_drugs(df, "first", "second", graph, enforce_combinations=False) == [True]
    assert match_drugs(df, "second", "first", graph, enforce_combinations=False) == [True]


def test_matching_accepts_intent_and_dosage_form_labels():
    """The text-column API matches qualified drug descriptions to the same drug."""
    df = pd.DataFrame([{"first": "palliative capecitabine tablets", "second": "capecitabine"}])
    graph = MockNCItGraph()
    assert match_drugs(df, "first", "second", graph) == [True]
    assert match_drugs(df, "second", "first", graph) == [True]
