# fine-tune + balanced: most-confused class pairs

Top 15 off-diagonal confusions on the test split (rate = count / true-class test support).

| true class | bucket | predicted as | count | rate | support |
| --- | --- | --- | --- | --- | --- |
| chaetognath_other | many | chaetognath_non_sagitta | 45 | 0.16 | 290 |
| protist_other | many | protist_noctiluca | 40 | 0.23 | 176 |
| chaetognath_sagitta | many | chaetognath_other | 37 | 0.36 | 104 |
| chaetognath_other | many | diatom_chain_tube | 29 | 0.10 | 290 |
| chaetognath_other | many | unknown_sticks | 27 | 0.09 | 290 |
| chaetognath_sagitta | many | chaetognath_non_sagitta | 21 | 0.20 | 104 |
| copepod_calanoid | many | copepod_calanoid_flatheads | 18 | 0.18 | 102 |
| detritus_blob | many | detritus_other | 15 | 0.27 | 55 |
| chaetognath_other | many | chaetognath_sagitta | 14 | 0.05 | 290 |
| trichodesmium_puff | many | trichodesmium_bowtie | 13 | 0.04 | 297 |
| protist_noctiluca | many | protist_other | 13 | 0.14 | 93 |
| trichodesmium_tuft | many | trichodesmium_bowtie | 12 | 0.12 | 101 |
| trichodesmium_bowtie | many | trichodesmium_tuft | 12 | 0.11 | 106 |
| detritus_other | many | detritus_blob | 12 | 0.09 | 137 |
| appendicularian_slight_curve | many | appendicularian_straight | 12 | 0.15 | 80 |
