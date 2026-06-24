# Per-class F1: fine-tune -> fine-tune + balanced

What the class-balanced loss rescues vs. sacrifices (test split).

## Mean delta-F1 by support bucket

| bucket | #classes | mean delta-F1 |
| --- | --- | --- |
| many | 52 | -0.066 |
| medium | 51 | +0.086 |
| few | 18 | +0.173 |

Rare-class (few bucket): 18 classes / 45 test images; recall 0.133 (fine-tune) -> 0.511 (balanced); 12 of 18 classes improve recall; aggregate gain +0.378 [+0.244, +0.511] (paired bootstrap), few-bucket McNemar p = 1.5e-05.

## Biggest tail rescues (top delta-F1)

| class | bucket | train n | F1 finetune | F1 balanced | delta-F1 |
| --- | --- | --- | --- | --- | --- |
| hydromedusae_typeE | few | 10 | 0.000 | 0.667 | +0.667 |
| fish_larvae_leptocephali | medium | 22 | 0.000 | 0.600 | +0.600 |
| hydromedusae_narco_dark | few | 16 | 0.400 | 0.889 | +0.489 |
| heteropod | few | 7 | 0.000 | 0.400 | +0.400 |
| acantharia_protist_big_center | few | 9 | 0.000 | 0.400 | +0.400 |
| echinoderm_larva_pluteus_brittlestar | medium | 25 | 0.000 | 0.364 | +0.364 |
| trichodesmium_multiple | medium | 38 | 0.222 | 0.571 | +0.349 |
| amphipods | medium | 34 | 0.000 | 0.348 | +0.348 |
| siphonophore_physonect_young | few | 15 | 0.000 | 0.333 | +0.333 |
| hydromedusae_liriope | few | 13 | 0.000 | 0.333 | +0.333 |
| siphonophore_partial | medium | 21 | 0.000 | 0.320 | +0.320 |
| shrimp_caridean | medium | 34 | 0.000 | 0.316 | +0.316 |

## Biggest head regressions (most negative delta-F1)

| class | bucket | train n | F1 finetune | F1 balanced | delta-F1 |
| --- | --- | --- | --- | --- | --- |
| shrimp_zoea | many | 122 | 0.557 | 0.167 | -0.391 |
| stomatopod | few | 17 | 0.500 | 0.200 | -0.300 |
| protist_dark_center | medium | 76 | 0.645 | 0.408 | -0.237 |
| tunicate_doliolid | many | 307 | 0.738 | 0.521 | -0.217 |
| tunicate_doliolid_nurse | many | 292 | 0.667 | 0.457 | -0.210 |
| acantharia_protist_halo | medium | 50 | 0.842 | 0.643 | -0.199 |
| ctenophore_lobate | medium | 27 | 0.714 | 0.556 | -0.159 |
| chaetognath_other | many | 1354 | 0.698 | 0.545 | -0.153 |
| siphonophore_calycophoran_sphaeronectes_young | many | 173 | 0.685 | 0.537 | -0.148 |
| copepod_calanoid | many | 477 | 0.682 | 0.539 | -0.143 |
| diatom_chain_tube | many | 350 | 0.700 | 0.559 | -0.141 |
| hydromedusae_partial_dark | many | 133 | 0.689 | 0.552 | -0.137 |
