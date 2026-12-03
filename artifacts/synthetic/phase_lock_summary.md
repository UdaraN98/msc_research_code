# Synthetic stride-aliasing study (P1)

steps=3000 n_series=200 n_cycles=60 seeds=[0, 1, 2]

|   period | regime   | cov   | in_trained   |   runs |   rel_rmse |   corr_shift0 |   shift_matches_pred |
|---------:|:---------|:------|:-------------|-------:|-----------:|--------------:|---------------------:|
|        7 | g=1      | False | True         |    252 |     0.0661 |        0.9965 |               1      |
|        7 | g=1      | True  | True         |    252 |     0.0606 |        0.9949 |               1      |
|        7 | g=P      | False | False        |     36 |     0.4529 |       -0.1198 |               1      |
|        7 | g=P      | False | True         |      6 |     0.0626 |        0.9984 |               1      |
|        7 | g=P      | True  | False        |     36 |     0.4847 |       -0.1445 |               1      |
|        7 | g=P      | True  | True         |      6 |     0.0494 |        0.9984 |               1      |
|       12 | 1<g<P    | False | False        |    126 |     0.2465 |        0.3855 |               0.4365 |
|       12 | 1<g<P    | False | True         |     54 |     0.0545 |        0.9963 |               1      |
|       12 | 1<g<P    | True  | False        |    126 |     0.3124 |       -0.0354 |               0.4048 |
|       12 | 1<g<P    | True  | True         |     54 |     0.0519 |        0.9958 |               1      |
|       12 | g=1      | False | True         |    180 |     0.0713 |        0.9941 |               1      |
|       12 | g=1      | True  | True         |    180 |     0.0571 |        0.9924 |               1      |
|       12 | g=P      | False | False        |     66 |     0.3622 |       -0.0822 |               1      |
|       12 | g=P      | False | True         |      6 |     0.0655 |        0.9973 |               1      |
|       12 | g=P      | True  | False        |     66 |     0.3562 |       -0.0745 |               1      |
|       12 | g=P      | True  | True         |      6 |     0.0512 |        0.9971 |               1      |
|       24 | 1<g<P    | False | False        |    327 |     0.2028 |        0.6164 |               0.4526 |
|       24 | 1<g<P    | False | True         |    105 |     0.0461 |        0.9965 |               1      |
|       24 | 1<g<P    | True  | False        |    327 |     0.3604 |        0.004  |               0.2508 |
|       24 | 1<g<P    | True  | True         |    105 |     0.0452 |        0.9947 |               1      |
|       24 | g=1      | False | True         |    360 |     0.0757 |        0.9839 |               1      |
|       24 | g=1      | True  | True         |    360 |     0.052  |        0.9915 |               1      |
|       24 | g=P      | False | False        |    138 |     0.3702 |       -0.0393 |               1      |
|       24 | g=P      | False | True         |      6 |     0.0487 |        0.9972 |               1      |
|       24 | g=P      | True  | False        |    138 |     0.405  |       -0.038  |               1      |
|       24 | g=P      | True  | True         |      6 |     0.0428 |        0.9966 |               1      |
