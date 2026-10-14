import pytest

from ncit_drug_matching.parse_therapy import (
    StandardizedTherapy,
    TherapyComponent,
    expand_therapy_aliases,
    generate_ancestors,
    generate_children,
    generate_generic_inhibitor_ancestors,
    generate_generic_pathway_children,
    standardize_single_drug_name,
    standardize_therapy_name,
)

TEST_CASES = [
    (
        "PRMT5 inhibitor / MAT2A inhibitor (e.g., AMG 193, IDE397)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"AMG 193", "IDE397", "MAT2A inhibitor", "PRMT5 inhibitor"})
                ),
            )
        ),
    ),
    (
        "13-deoxydoxorubicin [1S9VO1DQG5]",
        StandardizedTherapy((TherapyComponent(frozenset({"13-deoxydoxorubicin", "1S9VO1DQG5"})),)),
    ),
    (
        "3-dimensional radiation therapy [c16035]",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"3-dimensional radiation therapy", "c16035"})),)
        ),
    ),
    (
        "ABL1 inhibitor + PLK1 inhibitor",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"ABL1 inhibitor"})),
                TherapyComponent(frozenset({"PLK1 inhibitor"})),
            )
        ),
    ),
    (
        "ATR Kinase Inhibitor BAY1895344 [c146807]",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"ATR Kinase Inhibitor BAY1895344", "c146807"})),)
        ),
    ),
    (
        "Anti-HLA-A2-MAGE-A4/Anti-CD3 Bispecific Antibody RO7444973",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"Anti-HLA-A2-MAGE-A4/Anti-CD3 Bispecific Antibody RO7444973"})
                ),
            )
        ),
    ),
    (
        "Atezolizumab + Cobimetinib/Vemurafenib",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"Atezolizumab"})),
                TherapyComponent(frozenset({"Cobimetinib", "Vemurafenib"})),
            )
        ),
    ),
    (
        "BAY 1895344 + niraparib",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"BAY 1895344"})),
                TherapyComponent(frozenset({"niraparib"})),
            )
        ),
    ),
    (
        "CBP/beta-catenin Antagonist PRI-724 [c95894]",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"CBP/beta-catenin Antagonist PRI-724", "c95894"})),)
        ),
    ),
    (
        "CDK4/6 inhibitor + PI3K/mTOR inhibitor",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"CDK4 inhibitor", "CDK4/6 inhibitor", "CDK6 inhibitor"})
                ),
                TherapyComponent(
                    frozenset({"PI3K inhibitor", "PI3K/mTOR inhibitor", "mTOR inhibitor"})
                ),
            )
        ),
    ),
    (
        "DNA Plasmid-encoding Interleukin-12/HPV DNA Plasmids Therapeutic Vaccine MEDI0457 [c123919]",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "DNA Plasmid-encoding Interleukin-12/HPV DNA Plasmids Therapeutic Vaccine MEDI0457",
                            "c123919",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "PI3K inhibitor + MEK inhibitor + mTORC1/2 inhibitor",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"PI3K inhibitor"})),
                TherapyComponent(frozenset({"MEK inhibitor"})),
                TherapyComponent(
                    frozenset({"mTORC1 inhibitor", "mTORC1/2 inhibitor", "mTORC2 inhibitor"})
                ),
            )
        ),
    ),
    (
        "abl kinase inhibitor (broad)",
        StandardizedTherapy((TherapyComponent(frozenset({"abl kinase inhibitor"})),)),
    ),
    (
        "afatinib + rapamycin [DB08916 + RAPAMYCIN]",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"DB08916", "afatinib"})),
                TherapyComponent(frozenset({"RAPAMYCIN", "rapamycin"})),
            )
        ),
    ),
    (
        "amivantamab + lazertinib + carboplatin + pemetrexed",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"amivantamab"})),
                TherapyComponent(frozenset({"lazertinib"})),
                TherapyComponent(frozenset({"carboplatin"})),
                TherapyComponent(frozenset({"pemetrexed"})),
            )
        ),
    ),
    (
        "anti-TIM3/anti-PD-1 bispecific targeted therapies",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"anti-TIM3/anti-PD-1 bispecific inhibitor"})),)
        ),
    ),
    (
        "bevacizumab + lapatinib + trastuzumab [DB00072 + DB00112 + DB01259]",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"DB00072", "bevacizumab"})),
                TherapyComponent(frozenset({"DB00112", "lapatinib"})),
                TherapyComponent(frozenset({"DB01259", "trastuzumab"})),
            )
        ),
    ),
    (
        "BRAF inhibitor + MEK inhibitor (e.g., dabrafenib+trametinib)",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"BRAF inhibitor", "dabrafenib"})),
                TherapyComponent(frozenset({"MEK inhibitor", "trametinib"})),
            )
        ),
    ),
    (
        "dabrafenib+trametinib",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"dabrafenib"})),
                TherapyComponent(frozenset({"trametinib"})),
            )
        ),
    ),
    (
        "CA9 inhibitor (e.g., SLC-0111 + gemcitabine)",
        StandardizedTherapy((TherapyComponent(frozenset({"CA9 inhibitor"})),)),
    ),
    (
        "EGFR inhibitor (pan-ERBB TKI; e.g., afatinib)",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"EGFR inhibitor", "afatinib", "pan-ERBB TKI"})),)
        ),
    ),
    (
        "mTORC1/2 inhibitor (e.g., sapanisertib/onatasertib)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "mTORC1 inhibitor",
                            "mTORC1/2 inhibitor",
                            "mTORC2 inhibitor",
                            "onatasertib",
                            "sapanisertib",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "SMAC mimetic (e.g., GDC-0152 class)",
        StandardizedTherapy((TherapyComponent(frozenset({"GDC-0152", "SMAC mimetic"})),)),
    ),
    (
        "FGFR inhibitor (FGFR3-directed; e.g., LOXO-435 / LY3866288)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"FGFR inhibitor", "FGFR3-directed", "LOXO-435", "LY3866288"})
                ),
            )
        ),
    ),
    (
        "EGFR TKI (gefitinib/erlotinib/afatinib)",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"EGFR TKI", "afatinib", "erlotinib", "gefitinib"})),)
        ),
    ),
    (
        "alpha-1 adrenergic antagonist (class)",
        StandardizedTherapy((TherapyComponent(frozenset({"alpha-1 adrenergic antagonist"})),)),
    ),
    (
        "anti-angiogenic therapy (VEGF/VEGFR targeting)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "VEGF inhibitor",
                            "VEGF/VEGFR inhibitor",
                            "VEGFR inhibitor",
                            "anti-angiogenic therapy",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "pan-RAF/RAF-MEK pathway inhibitor trial options",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "pan-RAF pathway inhibitor regimen",
                            "pan-RAF-MEK pathway inhibitor regimen",
                            "pan-RAF/RAF-MEK pathway inhibitor regimen",
                        }
                    )
                ),
            ),
            allow_additional_components=True,
        ),
    ),
    (
        "CodeBreaK 101 (sotorasib combinations)",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"CodeBreaK 101", "sotorasib regimen"})),),
            allow_additional_components=True,
        ),
    ),
    (
        "MDM2 inhibitor strategies",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"MDM2 inhibitor regimen"})),),
            allow_additional_components=True,
        ),
    ),
    (
        "PI3K/AKT/mTOR pathway inhibition",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "AKT pathway inhibitor",
                            "PI3K pathway inhibitor",
                            "PI3K/AKT/mTOR pathway inhibitor",
                            "mTOR pathway inhibitor",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "MDM2/MDM4-pathway targeting (trial)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "MDM2 pathway inhibitor",
                            "MDM2/MDM4-pathway inhibitor",
                            "MDM4 pathway inhibitor",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "PI3K/AKT/mTOR pathway inhibitor (class)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "AKT pathway inhibitor",
                            "PI3K pathway inhibitor",
                            "PI3K/AKT/mTOR pathway inhibitor",
                            "mTOR pathway inhibitor",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "PD-1/PD-L1 inhibitor monotherapy",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"PD-1 inhibitor", "PD-1/PD-L1 inhibitor", "PD-L1 inhibitor"})
                ),
            )
        ),
    ),
    (
        "endocrine therapy [c15445] (general)",
        StandardizedTherapy((TherapyComponent(frozenset({"c15445", "endocrine therapy"})),)),
    ),
    (
        "egfr/her2 inhibitor (broad)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"egfr inhibitor", "egfr/her2 inhibitor", "her2 inhibitor"})
                ),
            )
        ),
    ),
    (
        "anti–PD-1/PD-L1 checkpoint inhibitor",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "anti-PD-1 checkpoint inhibitor",
                            "anti-PD-1/PD-L1 checkpoint inhibitor",
                            "anti-PD-L1 checkpoint inhibitor",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "Docetaxel [c1526] + Verteporfin",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"Docetaxel", "c1526"})),
                TherapyComponent(frozenset({"Verteporfin"})),
            )
        ),
    ),
    (
        "rasmutli(on) inhibitor rmc-6236 [c188048]",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"c188048", "rasmutli(on) inhibitor rmc-6236"})),)
        ),
    ),
    (
        "hpv16 e7(12-20) peptide vaccine [c2419]",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"c2419", "hpv16 e7(12-20) peptide vaccine"})),)
        ),
    ),
    (
        "carboplatin/pemetrexed [c136284]",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"c136284", "carboplatin", "pemetrexed"})),)
        ),
    ),
    (
        "BRAF Inhibitor [c155322] (class) +- MEK inhibitor",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"BRAF Inhibitor", "c155322"})),
                TherapyComponent(frozenset({"MEK inhibitor"}), optional=True),
            )
        ),
    ),
    (
        "HER2-directed therapy (small molecule)",
        StandardizedTherapy((TherapyComponent(frozenset({"HER2-directed therapy"})),)),
    ),
    (
        "dabrafenib/trametinib regimen [c154325]",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"c154325", "dabrafenib", "dabrafenib/trametinib regimen"})
                ),
                TherapyComponent(
                    frozenset({"c154325", "dabrafenib/trametinib regimen", "trametinib"})
                ),
            )
        ),
    ),
    (
        "immune checkpoint inhibitor combination (anti–LAG-3 + anti–PD-1)",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"anti-LAG-3", "immune checkpoint inhibitor regimen"})),
                TherapyComponent(frozenset({"anti-PD-1", "immune checkpoint inhibitor regimen"})),
            )
        ),
    ),
    (
        "CDK4/6 inhibitor-based combinations",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "CDK4 inhibitor regimen",
                            "CDK4/6 inhibitor regimen",
                            "CDK6 inhibitor regimen",
                        }
                    )
                ),
            ),
            allow_additional_components=True,
        ),
    ),
    (
        "CDK4/6 inhibitor (broad)",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"CDK4 inhibitor", "CDK4/6 inhibitor", "CDK6 inhibitor"})),)
        ),
    ),
    (
        "HPV16 therapeutic vaccine strategies",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"HPV16 therapeutic vaccine regimen"})),),
            allow_additional_components=True,
        ),
    ),
    (
        "anti-HER2 therapy (e.g., trastuzumab-based)",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"anti-HER2 therapy", "trastuzumab regimen"})),),
            allow_additional_components=True,
        ),
    ),
    (
        "hpv16/18 e6/e7 dna vaccine",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "hpv16 e6/e7 dna vaccine",
                            "hpv16/18 e6/e7 dna vaccine",
                            "hpv18 e6/e7 dna vaccine",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "veliparib | doxorubicin | multiple chemotherapeutics",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"chemotherapeutics", "doxorubicin", "veliparib"})),)
        ),
    ),
    (
        "autologous cd8+ and cd4+ engineered t cell receptor",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"autologous cd8+ and cd4+ engineered t cell receptor"})),)
        ),
    ),
    (
        "her2-directed therapy - trastuzumab, pertuzumab, tucatinib, neratinib, trastuzumab-deruxtecan",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "her2-directed therapy",
                            "neratinib",
                            "pertuzumab",
                            "trastuzumab",
                            "trastuzumab-deruxtecan",
                            "tucatinib",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "pd-1 blockade - pembrolizumab",
        StandardizedTherapy((TherapyComponent(frozenset({"pd-1 blockade", "pembrolizumab"})),)),
    ),
    (
        "FGFR4 inhibitor (fisogatinib/BLU-554 class)",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"BLU-554", "FGFR4 inhibitor", "fisogatinib"})),)
        ),
    ),
    (
        "pkmyt1 inhibitor +/- atr inhibitor",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"pkmyt1 inhibitor"})),
                TherapyComponent(frozenset({"atr inhibitor"}), optional=True),
            )
        ),
    ),
    (
        "KRAS G12C inhibitor (adagrasib) + EGFR-targeting Agent [C163952]",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "C163952",
                            "KRAS G12C inhibitor",
                            "KRAS G12C inhibitor (adagrasib) + EGFR-targeting Agent",
                            "adagrasib",
                        }
                    )
                ),
                TherapyComponent(
                    frozenset(
                        {
                            "C163952",
                            "EGFR-targeting Agent",
                            "KRAS G12C inhibitor (adagrasib) + EGFR-targeting Agent",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "**cdk4/6 inhibitor**",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"cdk4 inhibitor", "cdk4/6 inhibitor", "cdk6 inhibitor"})),)
        ),
    ),
    (
        "PI3K/MTOR pathway (targeted therapy)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "MTOR pathway inhibitor",
                            "PI3K pathway inhibitor",
                            "PI3K/MTOR pathway inhibitor",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "JAK-STAT (targeted therapy)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"JAK inhibitor", "JAK/STAT inhibitor", "STAT inhibitor"})
                ),
            )
        ),
    ),
    (
        "fgfr inhibitor (targeted)",
        StandardizedTherapy((TherapyComponent(frozenset({"fgfr inhibitor"})),)),
    ),
    (
        "Decitabine and Cedazuridine [c115102]",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"Decitabine", "Decitabine + Cedazuridine", "c115102"})),
                TherapyComponent(
                    frozenset({"Cedazuridine", "Decitabine + Cedazuridine", "c115102"})
                ),
            )
        ),
    ),
    (
        "BET inhibitor + Immune checkpoint inhibitor [C143250]",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {"BET inhibitor", "BET inhibitor + Immune checkpoint inhibitor", "C143250"}
                    )
                ),
                TherapyComponent(
                    frozenset(
                        {
                            "BET inhibitor + Immune checkpoint inhibitor",
                            "C143250",
                            "Immune checkpoint inhibitor",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "EGFR-targeting antibodies / EGFR inhibitors",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"EGFR inhibitor", "EGFR-targeting antibody"})),)
        ),
    ),
    (
        "platinum or taxane chemotherapy",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "platinum chemotherapy",
                            "platinum or taxane chemotherapy",
                            "taxane chemotherapy",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "gemcitabine + HDAC Inhibitor [C1946] + ganciclovir",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"C1946", "gemcitabine", "gemcitabine + HDAC Inhibitor"})
                ),
                TherapyComponent(
                    frozenset({"C1946", "HDAC Inhibitor", "gemcitabine + HDAC Inhibitor"})
                ),
                TherapyComponent(frozenset({"ganciclovir"})),
            )
        ),
    ),
    (
        "Pertuzumab + Trastuzumab",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"Pertuzumab"})),
                TherapyComponent(frozenset({"Trastuzumab"})),
            )
        ),
    ),
    (
        "anti-HER2 therapy (trastuzumab + pertuzumab; tucatinib + trastuzumab)",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"anti-HER2 therapy", "trastuzumab", "tucatinib"})),
                TherapyComponent(frozenset({"anti-HER2 therapy", "pertuzumab", "trastuzumab"})),
            )
        ),
    ),
    (
        "trastuzumab + pertuzumab",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"trastuzumab"})),
                TherapyComponent(frozenset({"pertuzumab"})),
            )
        ),
    ),
    (
        "RMC-6236 (RAS(ON) multi-selective inhibitor)",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"RAS(ON) multi-selective inhibitor", "RMC-6236"})),)
        ),
    ),
    (
        "Wnt/β-catenin pathway inhibitor (investigational)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "Wnt pathway inhibitor",
                            "Wnt/b-catenin pathway inhibitor",
                            "b-catenin pathway inhibitor",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "**Prexasertib-based strategies (e.g., cisplatin + olaparib + prexasertib)**",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"Prexasertib regimen", "cisplatin"})),
                TherapyComponent(frozenset({"Prexasertib regimen", "olaparib"})),
                TherapyComponent(frozenset({"Prexasertib regimen", "prexasertib"})),
            )
        ),
    ),
    (
        "RAS/MAPK pathway inhibitor strategy (SHP2/SOS1/pan-RAS(ON)/RAF/MEK/dual RAF-MEK classes)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "MAPK pathway inhibitor regimen",
                            "RAS pathway inhibitor regimen",
                            "RAS/MAPK pathway inhibitor regimen",
                            "SHP2/SOS1/pan-RAS(ON)/RAF/MEK/dual RAF-MEK classes",
                        }
                    )
                ),
            ),
            allow_additional_components=True,
        ),
    ),
    (
        "Pan-HER inhibitors (neratinib-class)",
        StandardizedTherapy((TherapyComponent(frozenset({"Pan-HER inhibitor", "neratinib"})),)),
    ),
    (
        "Poly(ADP-ribose) polymerase inhibitor (PARP inhibitor)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"PARP inhibitor", "Poly(ADP-ribose) polymerase inhibitor"})
                ),
            )
        ),
    ),
    (
        "RAS/MAPK pathway inhibition strategies",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "MAPK pathway inhibitor regimen",
                            "RAS pathway inhibitor regimen",
                            "RAS/MAPK pathway inhibitor regimen",
                        }
                    )
                ),
            ),
            allow_additional_components=True,
        ),
    ),
    (
        "TRK inhibitor (class)",
        StandardizedTherapy((TherapyComponent(frozenset({"TRK inhibitor"})),)),
    ),
    (
        "Pan-ERBB tyrosine kinase inhibitor / exon 20 inhibitor strategies",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset({"Pan-ERBB tyrosine kinase inhibitor", "exon 20 inhibitor regimen"})
                ),
            ),
            allow_additional_components=True,
        ),
    ),
    (
        "[IGF pathway-directed approaches",
        StandardizedTherapy(
            (TherapyComponent(frozenset({"[IGF pathway inhibitor regimen"})),),
            allow_additional_components=True,
        ),
    ),
    (
        "HER2 tyrosine kinase inhibitor",
        StandardizedTherapy((TherapyComponent(frozenset({"HER2 tyrosine kinase inhibitor"})),)),
    ),
    (
        "HER2-Targeted Therapy (Tucatinib + Trastuzumab, Trastuzumab + Pertuzumab, Trastuzumab + Lapatinib, Trastuzumab Deruxtecan, Neratinib)",
        StandardizedTherapy(
            (
                TherapyComponent(
                    frozenset(
                        {
                            "HER2-inhibitor",
                            "Neratinib",
                            "Trastuzumab",
                            "Trastuzumab Deruxtecan",
                            "Tucatinib",
                        }
                    )
                ),
                TherapyComponent(
                    frozenset(
                        {
                            "HER2-inhibitor",
                            "Lapatinib",
                            "Neratinib",
                            "Pertuzumab",
                            "Trastuzumab",
                            "Trastuzumab Deruxtecan",
                        }
                    )
                ),
            )
        ),
    ),
    (
        "MEK inhibitor + CDK4/6 inhibitor (binimetinib + ribociclib)",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"MEK inhibitor", "binimetinib"})),
                TherapyComponent(
                    frozenset(
                        {"CDK4 inhibitor", "CDK4/6 inhibitor", "CDK6 inhibitor", "ribociclib"}
                    )
                ),
            )
        ),
    ),
    (
        "MEK inhibitor + CDK4/6 inhibitor (binimetinib [c1234] + ribociclib)",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"MEK inhibitor", "binimetinib", "c1234"})),
                TherapyComponent(
                    frozenset(
                        {"CDK4 inhibitor", "CDK4/6 inhibitor", "CDK6 inhibitor", "ribociclib"}
                    )
                ),
            )
        ),
    ),
    (
        "RMC-6236 + cetuximab (± mFOLFOX6)",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"RMC-6236"})),
                TherapyComponent(frozenset({"cetuximab"})),
                TherapyComponent(frozenset({"mFOLFOX6"}), optional=True),
            )
        ),
    ),
    (
        "RMC-6236 + cetuximab (+- mFOLFOX6)",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"RMC-6236"})),
                TherapyComponent(frozenset({"cetuximab"})),
                TherapyComponent(frozenset({"mFOLFOX6"}), optional=True),
            )
        ),
    ),
    (
        "RMC-6236 + cetuximab (+/- mFOLFOX6)",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"RMC-6236"})),
                TherapyComponent(frozenset({"cetuximab"})),
                TherapyComponent(frozenset({"mFOLFOX6"}), optional=True),
            )
        ),
    ),
    (
        "RMC-6236 + cetuximab ( +/- mFOLFOX6 )",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"RMC-6236"})),
                TherapyComponent(frozenset({"cetuximab"})),
                TherapyComponent(frozenset({"mFOLFOX6"}), optional=True),
            )
        ),
    ),
    (
        "RMC-6236 + cetuximab ± mFOLFOX6",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"RMC-6236"})),
                TherapyComponent(frozenset({"cetuximab"})),
                TherapyComponent(frozenset({"mFOLFOX6"}), optional=True),
            )
        ),
    ),
    (
        "RMC-6236 + cetuximab +- mFOLFOX6",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"RMC-6236"})),
                TherapyComponent(frozenset({"cetuximab"})),
                TherapyComponent(frozenset({"mFOLFOX6"}), optional=True),
            )
        ),
    ),
    (
        "RMC-6236 + cetuximab +/- mFOLFOX6",
        StandardizedTherapy(
            (
                TherapyComponent(frozenset({"RMC-6236"})),
                TherapyComponent(frozenset({"cetuximab"})),
                TherapyComponent(frozenset({"mFOLFOX6"}), optional=True),
            )
        ),
    ),
]


@pytest.mark.parametrize("input,output", TEST_CASES)
def test_standardize_therapy_name(input, output):
    """Assert aliases, component optionality, and regimen scope in parsed objects."""
    assert standardize_therapy_name(input) == output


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


def test_standardized_therapy_is_immutable():
    """A cached parse cannot be changed by a caller between matching operations."""
    from dataclasses import FrozenInstanceError

    parsed = standardize_therapy_name("trastuzumab + cisplatin")
    assert isinstance(parsed.components, tuple)
    assert isinstance(parsed.components[0].aliases, frozenset)
    with pytest.raises(FrozenInstanceError):
        parsed.allow_additional_components = True
    with pytest.raises(FrozenInstanceError):
        parsed.components[0].optional = True
    assert hash(parsed) == hash(standardize_therapy_name("trastuzumab + cisplatin"))


@pytest.mark.parametrize("value", [None, float("nan")])
def test_missing_therapy_returns_none(value):
    """Missing input remains missing rather than producing an empty parsed therapy."""
    assert standardize_therapy_name(value) is None


def test_regimen_scope_is_explicit():
    """A broad regimen accepts additional drugs, but a listed combination stays explicit."""
    assert standardize_therapy_name("trastuzumab regimen").allow_additional_components
    assert not standardize_therapy_name("trastuzumab + cisplatin").allow_additional_components
    explicit = standardize_therapy_name("trastuzumab regimen (trastuzumab + cisplatin)")
    assert not explicit.allow_additional_components
    assert len(explicit.components) == 2


@pytest.mark.parametrize(
    "description",
    [
        "palliative capecitabine",
        "PALLIATIVE capecitabine",
        "  palliative   capecitabine tablets  ",
        "capecitabine tablet",
        "capecitabine tablets",
        "capecitabine CAPSULES",
        "capecitabine capsule",
        "**palliative capecitabine tablets**",
    ],
)
def test_non_drug_qualifiers_are_removed(description):
    """Known intent and dosage-form labels do not change the represented drug."""
    expected = StandardizedTherapy((TherapyComponent(frozenset({"capecitabine"})),))
    assert standardize_therapy_name(description) == expected
    assert standardize_single_drug_name(description) == {"capecitabine"}


@pytest.mark.parametrize(
    "description",
    [
        "palliative capecitabine tablets [C1794]",
        "palliative capecitabine [C1794] tablets",
        "capecitabine capsules [C1794]",
        "e.g., palliative capecitabine tablets [C1794]",
    ],
)
def test_form_removal_preserves_identifiers(description):
    """Dosage-form labels are removable on either side of a terminal identifier."""
    assert standardize_therapy_name(description) == StandardizedTherapy(
        (TherapyComponent(frozenset({"capecitabine", "C1794"})),)
    )


def test_qualifiers_preserve_combination_and_optionality():
    """Required and optional components retain their roles after label cleanup."""
    assert standardize_therapy_name(
        "palliative RMC-6236 tablets + cetuximab (± mFOLFOX6 capsules)"
    ) == StandardizedTherapy(
        (
            TherapyComponent(frozenset({"RMC-6236"})),
            TherapyComponent(frozenset({"cetuximab"})),
            TherapyComponent(frozenset({"mFOLFOX6"}), optional=True),
        )
    )
    assert standardize_therapy_name("palliative trastuzumab regimen").allow_additional_components


@pytest.mark.parametrize(
    "name", ["Tabletinib", "Capsule inhibitor", "palliatively named drug", "palliative", "tablets"]
)
def test_qualifiers_are_not_removed_inside_names(name):
    """Only anchored labels with another name remaining are removed."""
    assert standardize_single_drug_name(name) == {name}


@pytest.mark.parametrize(
    "description",
    [
        "capecitabine trial",
        "capecitabine clinical trial",
        "capecitabine CLINICAL TRIAL",
        "capecitabine clinical   trial",
        "palliative capecitabine tablets clinical trial",
    ],
)
def test_trial_suffixes_are_removed(description):
    """Terminal trial labels do not alter the parsed therapy name."""
    assert standardize_therapy_name(description) == StandardizedTherapy(
        (TherapyComponent(frozenset({"capecitabine"})),)
    )
    assert standardize_single_drug_name(description) == {"capecitabine"}


@pytest.mark.parametrize(
    "description", ["capecitabine clinical trial [C1794]", "capecitabine [C1794] trial"]
)
def test_trial_suffixes_preserve_codes(description):
    """Trial suffixes can precede or follow a terminal drug identifier."""
    assert standardize_therapy_name(description) == StandardizedTherapy(
        (TherapyComponent(frozenset({"capecitabine", "C1794"})),)
    )


def test_trial_cleanup_preserves_component_flags():
    """Each required or optional component is cleaned without changing its role."""
    assert standardize_therapy_name(
        "RMC-6236 trial + cetuximab clinical trial (± mFOLFOX6 trial)"
    ) == StandardizedTherapy(
        (
            TherapyComponent(frozenset({"RMC-6236"})),
            TherapyComponent(frozenset({"cetuximab"})),
            TherapyComponent(frozenset({"mFOLFOX6"}), optional=True),
        )
    )


def test_trial_word_inside_name_is_preserved():
    """Cleanup must not remove a nonterminal word or a substring of a name."""
    assert standardize_single_drug_name("Trial inhibitor") == {"Trial inhibitor"}
    assert standardize_single_drug_name("Antitrial") == {"Antitrial"}


@pytest.mark.parametrize(
    "description,aliases",
    [
        ("Pan-RAS / RAS(ON) inhibitor", {"Pan-RAS inhibitor", "RAS(ON) inhibitor"}),
        (
            "Pan-RAS / RAS(ON) pathway inhibitor",
            {"Pan-RAS pathway inhibitor", "RAS(ON) pathway inhibitor"},
        ),
    ],
)
def test_spaced_slash_targets_share_therapy_suffix(description, aliases):
    """Each alternative target keeps the complete suffix and its state annotation."""
    assert standardize_therapy_name(description) == StandardizedTherapy(
        (TherapyComponent(frozenset(aliases)),)
    )


def test_parenthesized_target_alias_shares_inhibitor_suffix():
    """Both target names retain the inhibitor suffix following the parentheses."""
    assert standardize_single_drug_name("Pan-RAF (RAF-dimer) inhibitor") == {
        "Pan-RAF inhibitor",
        "RAF-dimer inhibitor",
    }


def test_combination_examples_allow_parenthesized_target_aliases():
    """Drug examples align with the two components despite an internal target alias."""
    assert standardize_therapy_name(
        "Pan-RAF (RAF-dimer) inhibitor + MEK inhibitor (naporafenib + trametinib)"
    ) == StandardizedTherapy(
        (
            TherapyComponent(
                frozenset({"Pan-RAF inhibitor", "RAF-dimer inhibitor", "naporafenib"})
            ),
            TherapyComponent(frozenset({"MEK inhibitor", "trametinib"})),
        )
    )
