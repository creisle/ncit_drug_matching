import pytest

from ncit_drug_matching.parse_therapy import (
    expand_therapy_aliases,
    generate_ancestors,
    generate_children,
    generate_generic_inhibitor_ancestors,
    generate_generic_pathway_children,
    standardize_single_drug_name,
    standardize_therapy_name,
)

TEST_CASES = [
    [
        "PRMT5 inhibitor / MAT2A inhibitor (e.g., AMG 193, IDE397)",
        [{"PRMT5 inhibitor", "MAT2A inhibitor", "AMG 193", "IDE397"}],
    ],
    ["13-deoxydoxorubicin [1S9VO1DQG5]", [{"13-deoxydoxorubicin", "1S9VO1DQG5"}]],
    ["3-dimensional radiation therapy [c16035]", [["c16035", "3-dimensional radiation therapy"]]],
    ["ABL1 inhibitor + PLK1 inhibitor", [["ABL1 inhibitor"], ["PLK1 inhibitor"]]],
    ["ATR Kinase Inhibitor BAY1895344 [c146807]", [["ATR Kinase Inhibitor BAY1895344", "c146807"]]],
    [
        "Anti-HLA-A2-MAGE-A4/Anti-CD3 Bispecific Antibody RO7444973",
        [["Anti-HLA-A2-MAGE-A4/Anti-CD3 Bispecific Antibody RO7444973"]],
    ],
    ["Atezolizumab + Cobimetinib/Vemurafenib", [["Atezolizumab"], ["Cobimetinib", "Vemurafenib"]]],
    ["BAY 1895344 + niraparib", [["BAY 1895344"], ["niraparib"]]],
    [
        "CBP/beta-catenin Antagonist PRI-724 [c95894]",
        [["c95894", "CBP/beta-catenin Antagonist PRI-724"]],
    ],
    [
        "CDK4/6 inhibitor + PI3K/mTOR inhibitor",
        [
            ["CDK4/6 inhibitor", "CDK4 inhibitor", "CDK6 inhibitor"],
            ["PI3K/mTOR inhibitor", "PI3K inhibitor", "mTOR inhibitor"],
        ],
    ],
    [
        "DNA Plasmid-encoding Interleukin-12/HPV DNA Plasmids Therapeutic Vaccine MEDI0457 [c123919]",
        [
            [
                "DNA Plasmid-encoding Interleukin-12/HPV DNA Plasmids Therapeutic Vaccine MEDI0457",
                "c123919",
            ]
        ],
    ],
    [
        "PI3K inhibitor + MEK inhibitor + mTORC1/2 inhibitor",
        [
            ["PI3K inhibitor"],
            ["MEK inhibitor"],
            ["mTORC1/2 inhibitor", "mTORC1 inhibitor", "mTORC2 inhibitor"],
        ],
    ],
    ["abl kinase inhibitor (broad)", [["abl kinase inhibitor"]]],
    [
        "afatinib + rapamycin [DB08916 + RAPAMYCIN]",
        [["afatinib", "DB08916"], ["rapamycin", "RAPAMYCIN"]],
    ],
    [
        "amivantamab + lazertinib + carboplatin + pemetrexed",
        [["amivantamab"], ["lazertinib"], ["carboplatin"], ["pemetrexed"]],
    ],
    [
        "anti-TIM3/anti-PD-1 bispecific targeted therapies",
        [["anti-TIM3/anti-PD-1 bispecific inhibitor"]],
    ],
    [
        "bevacizumab + lapatinib + trastuzumab [DB00072 + DB00112 + DB01259]",
        [["bevacizumab", "DB00072"], ["lapatinib", "DB00112"], ["DB01259", "trastuzumab"]],
    ],
    [
        "BRAF inhibitor + MEK inhibitor (e.g., dabrafenib+trametinib)",
        [{"BRAF inhibitor", "dabrafenib"}, {"MEK inhibitor", "trametinib"}],
    ],
    ["dabrafenib+trametinib", [{"dabrafenib"}, {"trametinib"}]],
    ["CA9 inhibitor (e.g., SLC-0111 + gemcitabine)", [{"CA9 inhibitor"}]],
    [
        "EGFR inhibitor (pan-ERBB TKI; e.g., afatinib)",
        [{"EGFR inhibitor", "pan-ERBB TKI", "afatinib"}],
    ],
    [
        "mTORC1/2 inhibitor (e.g., sapanisertib/onatasertib)",
        [
            {
                "mTORC1/2 inhibitor",
                "sapanisertib",
                "onatasertib",
                "mTORC1 inhibitor",
                "mTORC2 inhibitor",
            }
        ],
    ],
    ["SMAC mimetic (e.g., GDC-0152 class)", [{"SMAC mimetic", "GDC-0152"}]],
    [
        "FGFR inhibitor (FGFR3-directed; e.g., LOXO-435 / LY3866288)",
        [["FGFR inhibitor", "FGFR3-directed", "LOXO-435", "LY3866288"]],
    ],
    [
        "EGFR TKI (gefitinib/erlotinib/afatinib)",
        [["EGFR TKI", "gefitinib", "erlotinib", "afatinib"]],
    ],
    ["alpha-1 adrenergic antagonist (class)", [["alpha-1 adrenergic antagonist"]]],
    [
        "anti-angiogenic therapy (VEGF/VEGFR targeting)",
        [["anti-angiogenic therapy", "VEGF/VEGFR inhibitor", "VEGFR inhibitor", "VEGF inhibitor"]],
    ],
    [
        "pan-RAF/RAF-MEK pathway inhibitor trial options",
        [
            [
                "pan-RAF/RAF-MEK pathway inhibitor regimen",
                "pan-RAF pathway inhibitor regimen",
                "pan-RAF-MEK pathway inhibitor regimen",
            ]
        ],
    ],
    ["CodeBreaK 101 (sotorasib combinations)", [["CodeBreaK 101", "sotorasib regimen"]]],
    ["MDM2 inhibitor strategies", [["MDM2 inhibitor regimen"]]],
    [
        "PI3K/AKT/mTOR pathway inhibition",
        [
            [
                "PI3K/AKT/mTOR pathway inhibitor",
                "PI3K pathway inhibitor",
                "AKT pathway inhibitor",
                "mTOR pathway inhibitor",
            ]
        ],
    ],
    [
        "MDM2/MDM4-pathway targeting (trial)",
        [["MDM2/MDM4-pathway inhibitor", "MDM2 pathway inhibitor", "MDM4 pathway inhibitor"]],
    ],
    [
        "PI3K/AKT/mTOR pathway inhibitor (class)",
        [
            [
                "PI3K/AKT/mTOR pathway inhibitor",
                "PI3K pathway inhibitor",
                "AKT pathway inhibitor",
                "mTOR pathway inhibitor",
            ]
        ],
    ],
    [
        "PD-1/PD-L1 inhibitor monotherapy",
        [["PD-1/PD-L1 inhibitor", "PD-1 inhibitor", "PD-L1 inhibitor"]],
    ],
    ["endocrine therapy [c15445] (general)", [["endocrine therapy", "c15445"]]],
    ["egfr/her2 inhibitor (broad)", [["egfr/her2 inhibitor", "egfr inhibitor", "her2 inhibitor"]]],
    [
        "anti–PD-1/PD-L1 checkpoint inhibitor",
        [
            {
                "anti-PD-1/PD-L1 checkpoint inhibitor",
                "anti-PD-L1 checkpoint inhibitor",
                "anti-PD-1 checkpoint inhibitor",
            }
        ],
    ],
    ["Docetaxel [c1526] + Verteporfin", [{"Docetaxel", "c1526"}, {"Verteporfin"}]],
    ["rasmutli(on) inhibitor rmc-6236 [c188048]", [{"rasmutli(on) inhibitor rmc-6236", "c188048"}]],
    ["hpv16 e7(12-20) peptide vaccine [c2419]", [{"hpv16 e7(12-20) peptide vaccine", "c2419"}]],
    ["carboplatin/pemetrexed [c136284]", [{"c136284", "pemetrexed", "carboplatin"}]],
    [
        "BRAF Inhibitor [c155322] (class) +- MEK inhibitor",
        [{"BRAF Inhibitor", "c155322"}, {"BRAF Inhibitor", "c155322", "MEK inhibitor"}],
    ],
    [
        "HER2-directed therapy (small molecule)",
        [
            {"HER2-directed therapy"}
        ],  # NCIt doesn't have a mapping we can exploit for this as of yet
    ],
    [
        "dabrafenib/trametinib regimen [c154325]",
        [
            {"dabrafenib/trametinib regimen", "c154325", "dabrafenib"},
            {"dabrafenib/trametinib regimen", "c154325", "trametinib"},
        ],
    ],
    (
        "immune checkpoint inhibitor combination (anti–LAG-3 + anti–PD-1)",
        [
            {"immune checkpoint inhibitor regimen", "anti-LAG-3"},
            {"immune checkpoint inhibitor regimen", "anti-PD-1"},
        ],
    ),
    (
        "CDK4/6 inhibitor-based combinations",
        [{"CDK4/6 inhibitor regimen", "CDK4 inhibitor regimen", "CDK6 inhibitor regimen"}],
    ),
    ("CDK4/6 inhibitor (broad)", [{"CDK4/6 inhibitor", "CDK4 inhibitor", "CDK6 inhibitor"}]),
    ("HPV16 therapeutic vaccine strategies", [{"HPV16 therapeutic vaccine regimen"}]),
    ("anti-HER2 therapy (e.g., trastuzumab-based)", [{"anti-HER2 therapy", "trastuzumab regimen"}]),
    (
        "hpv16/18 e6/e7 dna vaccine",
        [{"hpv16 e6/e7 dna vaccine", "hpv16/18 e6/e7 dna vaccine", "hpv18 e6/e7 dna vaccine"}],
    ),
    (
        "veliparib | doxorubicin | multiple chemotherapeutics",
        [{"veliparib", "doxorubicin", "chemotherapeutics"}],
    ),
    (
        "autologous cd8+ and cd4+ engineered t cell receptor",
        [{"autologous cd8+ and cd4+ engineered t cell receptor"}],
    ),
    (
        "her2-directed therapy - trastuzumab, pertuzumab, tucatinib, neratinib, trastuzumab-deruxtecan",
        [
            {
                "her2-directed therapy",
                "trastuzumab",
                "pertuzumab",
                "tucatinib",
                "neratinib",
                "trastuzumab-deruxtecan",
            }
        ],
    ),
    ("pd-1 blockade - pembrolizumab", [{"pd-1 blockade", "pembrolizumab"}]),
    (
        "FGFR4 inhibitor (fisogatinib/BLU-554 class)",
        [{"FGFR4 inhibitor", "fisogatinib", "BLU-554"}],
    ),
    (
        "pkmyt1 inhibitor +/- atr inhibitor",
        [{"pkmyt1 inhibitor"}, {"pkmyt1 inhibitor", "atr inhibitor"}],
    ),
    (
        "KRAS G12C inhibitor (adagrasib) + EGFR-targeting Agent [C163952]",
        [
            {
                "KRAS G12C inhibitor",
                "adagrasib",
                "KRAS G12C inhibitor (adagrasib) + EGFR-targeting Agent",
                "C163952",
            },
            {
                "EGFR-targeting Agent",
                "C163952",
                "KRAS G12C inhibitor (adagrasib) + EGFR-targeting Agent",
            },
        ],
    ),
    ("**cdk4/6 inhibitor**", [{"cdk4/6 inhibitor", "cdk6 inhibitor", "cdk4 inhibitor"}]),
    (
        "PI3K/MTOR pathway (targeted therapy)",
        [{"PI3K/MTOR pathway inhibitor", "PI3K pathway inhibitor", "MTOR pathway inhibitor"}],
    ),
    ("JAK-STAT (targeted therapy)", [{"JAK inhibitor", "STAT inhibitor", "JAK/STAT inhibitor"}]),
    ("fgfr inhibitor (targeted)", [{"fgfr inhibitor"}]),
    (
        "Decitabine and Cedazuridine [c115102]",
        [
            {"Decitabine + Cedazuridine", "Decitabine", "c115102"},
            {"Decitabine + Cedazuridine", "Cedazuridine", "c115102"},
        ],
    ),
    (
        "BET inhibitor + Immune checkpoint inhibitor [C143250]",
        [
            {"BET inhibitor", "BET inhibitor + Immune checkpoint inhibitor", "C143250"},
            {
                "BET inhibitor + Immune checkpoint inhibitor",
                "Immune checkpoint inhibitor",
                "C143250",
            },
        ],
    ),
    (
        "EGFR-targeting antibodies / EGFR inhibitors",
        [{"EGFR-targeting antibody", "EGFR inhibitor"}],
    ),
    (
        "platinum or taxane chemotherapy",
        [{"taxane chemotherapy", "platinum chemotherapy", "platinum or taxane chemotherapy"}],
    ),
    (
        "gemcitabine + HDAC Inhibitor [C1946] + ganciclovir",
        [
            {"gemcitabine", "gemcitabine + HDAC Inhibitor", "C1946"},
            {"HDAC Inhibitor", "C1946", "gemcitabine + HDAC Inhibitor"},
            {"ganciclovir"},
        ],
    ),
    ("Pertuzumab + Trastuzumab", [{"Pertuzumab"}, {"Trastuzumab"}]),
    (
        "anti-HER2 therapy (trastuzumab + pertuzumab; tucatinib + trastuzumab)",
        [
            {"anti-HER2 therapy", "trastuzumab", "tucatinib"},
            {"anti-HER2 therapy", "pertuzumab", "trastuzumab"},
        ],
    ),
    ("trastuzumab + pertuzumab", [{"trastuzumab"}, {"pertuzumab"}]),
    (
        "RMC-6236 (RAS(ON) multi-selective inhibitor)",
        [{"RMC-6236", "RAS(ON) multi-selective inhibitor"}],
    ),
    (
        "Wnt/\u03b2-catenin pathway inhibitor (investigational)",
        [
            {
                "Wnt/b-catenin pathway inhibitor",
                "Wnt pathway inhibitor",
                "b-catenin pathway inhibitor",
            }
        ],
    ),
    (
        "**Prexasertib-based strategies (e.g., cisplatin + olaparib + prexasertib)**",
        [
            {"Prexasertib regimen", "cisplatin"},
            {"Prexasertib regimen", "olaparib"},
            {"Prexasertib regimen", "prexasertib"},
        ],
    ),
    (
        "RAS/MAPK pathway inhibitor strategy (SHP2/SOS1/pan-RAS(ON)/RAF/MEK/dual RAF-MEK classes)",
        [
            {
                "RAS/MAPK pathway inhibitor regimen",
                "MAPK pathway inhibitor regimen",
                "RAS pathway inhibitor regimen",
                "SHP2/SOS1/pan-RAS(ON)/RAF/MEK/dual RAF-MEK classes",
            }
        ],
    ),
    ("Pan-HER inhibitors (neratinib-class)", [{"Pan-HER inhibitor", "neratinib"}]),
    (
        "Poly(ADP-ribose) polymerase inhibitor (PARP inhibitor)",
        [{"Poly(ADP-ribose) polymerase inhibitor", "PARP inhibitor"}],
    ),
    (
        "RAS/MAPK pathway inhibition strategies",
        [
            {
                "RAS/MAPK pathway inhibitor regimen",
                "MAPK pathway inhibitor regimen",
                "RAS pathway inhibitor regimen",
            }
        ],
    ),
    ("TRK inhibitor (class)", [{"TRK inhibitor"}]),
    (
        "Pan-ERBB tyrosine kinase inhibitor / exon 20 inhibitor strategies",
        [{"Pan-ERBB tyrosine kinase inhibitor", "exon 20 inhibitor regimen"}],
    ),
    ("[IGF pathway-directed approaches", [{"[IGF pathway inhibitor regimen"}]),
    ("HER2 tyrosine kinase inhibitor", [{"HER2 tyrosine kinase inhibitor"}]),
    (
        "HER2-Targeted Therapy (Tucatinib + Trastuzumab, Trastuzumab + Pertuzumab, Trastuzumab + Lapatinib, Trastuzumab Deruxtecan, Neratinib)",
        [
            {"HER2-inhibitor", "Tucatinib", "Trastuzumab", "Trastuzumab Deruxtecan", "Neratinib"},
            {
                "HER2-inhibitor",
                "Trastuzumab",
                "Pertuzumab",
                "Lapatinib",
                "Trastuzumab Deruxtecan",
                "Neratinib",
            },
        ],
    ),
    (
        "MEK inhibitor + CDK4/6 inhibitor (binimetinib + ribociclib)",
        [
            {"MEK inhibitor", "binimetinib"},
            {"CDK4/6 inhibitor", "CDK4 inhibitor", "CDK6 inhibitor", "ribociclib"},
        ],
    ),
    (
        "MEK inhibitor + CDK4/6 inhibitor (binimetinib [c1234] + ribociclib)",
        [
            {"MEK inhibitor", "binimetinib", "c1234"},
            {"CDK4/6 inhibitor", "CDK4 inhibitor", "CDK6 inhibitor", "ribociclib"},
        ],
    ),
]
TEST_CASES += [
    (
        f"RMC-6236 + cetuximab {suffix}",
        [{"RMC-6236"}, {"cetuximab"}, {"mFOLFOX6", "RMC-6236", "cetuximab"}],
    )
    for suffix in [
        "(+- mFOLFOX6)",
        "(+/- mFOLFOX6)",
        "( +/- mFOLFOX6 )",
        "± mFOLFOX6",
        "+- mFOLFOX6",
        "+/- mFOLFOX6",
    ]
]


@pytest.mark.parametrize("input,output", TEST_CASES)
def test_standardize_therapy_name(input, output):

    obs_output = standardize_therapy_name(input)
    print(output)
    print(obs_output)
    assert len(obs_output) == len(output), f"observed: {obs_output} vs expected: {output}"
    for term1, term2 in zip(obs_output, output):
        assert set(term1) == set(term2)


@pytest.mark.parametrize(
    "input,output",
    [
        ("PI3K pathway Inhibitor", [("PI3K pathway Inhibitor", "PI3K Inhibitor")]),
        (
            "PI3K/AKT pathway Inhibitor",
            [
                ("PI3K/AKT pathway Inhibitor", "PI3K pathway Inhibitor"),
                ("PI3K/AKT pathway Inhibitor", "AKT pathway Inhibitor"),
                ("PI3K pathway Inhibitor", "PI3K Inhibitor"),
                ("AKT pathway Inhibitor", "AKT Inhibitor"),
            ],
        ),
    ],
)
def test_generate_generic_pathway_children(input, output):
    obs_output = generate_generic_pathway_children(input)
    for exp_relationship in output:
        assert exp_relationship in obs_output


@pytest.mark.parametrize(
    "input,output",
    [
        (
            "FGFR1/2/3 Inhibitor TYRA-200",
            [
                ("FGFR1/2/3 Inhibitor", "FGFR1/2/3 Inhibitor TYRA-200"),
                ("FGFR1 Inhibitor", "FGFR1/2/3 Inhibitor"),
                ("FGFR2 Inhibitor", "FGFR1/2/3 Inhibitor"),
                ("FGFR3 Inhibitor", "FGFR1/2/3 Inhibitor"),
                ("FGFR Inhibitor", "FGFR1 Inhibitor"),
                ("FGFR Inhibitor", "FGFR2 Inhibitor"),
                ("FGFR Inhibitor", "FGFR3 Inhibitor"),
            ],
        ),
        (
            "parp-1/2 inhibitor",
            [
                ("parp1 inhibitor", "parp-1/2 inhibitor"),
                ("parp inhibitor", "parp1 inhibitor"),
                ("parp2 inhibitor", "parp-1/2 inhibitor"),
                ("parp inhibitor", "parp2 inhibitor"),
            ],
        ),
        ("RAF1 Inhibitor", [("RAF Inhibitor", "RAF1 Inhibitor")]),
        (
            "dual raf/mek inhibitor",
            [
                ("raf inhibitor", "dual raf/mek inhibitor"),
                ("mek inhibitor", "dual raf/mek inhibitor"),
            ],
        ),
        ("FGFR1 inhibitor", [("FGFR inhibitor", "FGFR1 inhibitor")]),
        (
            "mutant-selective PI3K-alpha inhibitor",
            [("PI3K-alpha inhibitor", "mutant-selective PI3K-alpha inhibitor")],
        ),
    ],
)
def test_generate_generic_inhibitor_ancestors(input, output):
    obs_output = generate_generic_inhibitor_ancestors(input)
    for element in output:
        assert element in obs_output


@pytest.mark.parametrize(
    "input,contains",
    [
        ("anti-HER2 therapy", {"anti-HER2 therapy", "HER2 targeted therapy"}),
        ("hpv18 e6/e7 dna vaccines", {"hpv18 e6/e7 dna vaccine"}),
        ("hpv18 e6/7 dna vaccine", {"hpv18 e6/e7 dna vaccine"}),
        ("anti-erbb3 antibodies", {"anti-erbb3 antibody", "anti-her3 antibody"}),
        (
            "pi3k-beta inhibitor azd8186",
            {"pi3kbeta inhibitor azd8186", "pi3k beta inhibitor azd8186"},
        ),
        ("MEK Inhibitor PD0325901", {"PD0325901"}),
        ("mutant-selective PIK3CA inhibitor", {"mutant-specific PI3K-alpha inhibitor"}),
        ("KRAS:p.G12D inhibitor", {"KRAS G12D inhibitor", "KRAS p.G12D inhibitor"}),
        pytest.param("PD-0325901", {"pd0325901"}, marks=pytest.mark.skip(reason="TODO")),
        pytest.param(
            "Anti-EGFR antibody therapy",
            {"anti-egfr antibody"},
            marks=pytest.mark.skip(reason="TODO"),
        ),
        ("kras g12d inhibitor vs-7375", {"vs-7375"}),
        ("kras g12d degrader arv-806", {"arv-806"}),
        ("anti-cd24 monoclonal antibody phst001", {"phst001"}),
        ("dgk alpha/zeta inhibitor bms-986408", {"bms-986408"}),
        ("zirconium zr 89 anti-taa monoclonal antibody bay3630942", {"bay3630942"}),
        ("IGF receptor pathway inhibitor", ["IGF pathway inhibitor"]),
    ],
)
def test_expand_therapy_aliases(input, contains):
    aliases = expand_therapy_aliases([input])
    print(aliases)
    for expected in contains:
        assert expected.casefold() in aliases


@pytest.mark.parametrize(
    "input,not_contains",
    [
        (
            "raf1 directed therapies",
            {"raf1  targeted therapies", "raf1 targeted targeting therapies"},
        ),
        ("braf targeted agent", {"braf targeting inhibitor"}),
        pytest.param(
            "interferon alpha/beta",
            {
                "interferon alpha/-beta",
                "interferon alpha/ beta",
                "interferonalpha/beta",
                "interferon-alpha/-beta",
            },
            marks=pytest.mark.skip(reason="TODO"),
        ),
        ("enzyme inhibitor", {"inhibition"}),
        ("Antibody Therapy", {"therapy"}),
    ],
)
def test_expand_therapy_aliases_exclude(input, not_contains):
    aliases = expand_therapy_aliases([input])
    print(aliases)
    for expected in not_contains:
        assert expected not in aliases


ANCESTOR_TEST_CASES = [
    ("mRNA vaccine", ["RNA vaccine"]),
    ("hpv16 dna vaccine", ["hpv dna vaccine", "hpv16 vaccine", "hpv vaccine"]),
    ("RAF kinase inhibitor", ["raf inhibitor"]),
    (
        "HPV16 E6/7 mRNA Vaccine BNT113",
        ["HPV16 E6/7 mRNA Vaccine", "HPV16 mRNA Vaccine", "HPV Vaccine"],
    ),
    ("mutant-specific PIK3CA inhibitor", ["PIK3CA inhibitor"]),
    ("PDGFRB inhibitor", ["PDGFR inhibitor"]),
    ("VEGFA inhibitor", ["VEGF inhibitor"]),
    ("anti-tim-3 monoclonal antibody", ["anti-tim-3 antibody", "tim-3 antibody"]),
    ("pan-HER kinase inhibitor", ["HER kinase inhibitor", "HER inhibitor"]),
    ("cannabinoid receptor agonist", ["cannabinoid receptor targeted agent"]),
    ("AKT3 inhibitor", ["AKT inhibitor"]),
    (
        "HER2 tyrosine kinase inhibitor",
        ["tyrosine kinase inhibitor", "HER2 kinase inhibitor", "HER2 inhibitor"],
    ),
]


@pytest.mark.parametrize("input,expected_ancestors", ANCESTOR_TEST_CASES)
def test_generate_ancestors(input, expected_ancestors):
    obs_output = expand_therapy_aliases(generate_ancestors(input))
    print(obs_output)

    for parent in expected_ancestors:
        assert parent.casefold() in obs_output


@pytest.mark.parametrize(
    "input,expected_children", [("AKT/MTOR pathway targeted therapy", ["AKT inhibitor"])]
)
def test_generate_children(input, expected_children):
    obs_output = expand_therapy_aliases(generate_children(input))
    print(obs_output)

    for child in expected_children:
        assert child.casefold() in obs_output


@pytest.mark.parametrize(
    "input,output",
    [("rasmutli(on) inhibitor rmc-6236 [c188048]", {"rasmutli(on) inhibitor rmc-6236", "c188048"})],
)
def test_standardize_single_drug_name(input, output):
    assert standardize_single_drug_name(input) == output
