# Post-hoc vs trainable reconciliation (seed 42, 26-day window)

Base-forecast incoherence: 6108.4

| model               | arm      |   wrmsse |   mean_rmsse |   Level_1 |   Level_4 |   Level_5 |   Level_10 |
|:--------------------|:---------|---------:|-------------:|----------:|----------:|----------:|-----------:|
| posthoc_bu          | post-hoc |  0.50953 |      0.74258 |   0.35274 |   0.42793 |   0.48741 |    0.77004 |
| posthoc_wls_var     | post-hoc |  0.56765 |      0.74257 |   0.45353 |   0.496   |   0.54536 |    0.77571 |
| posthoc_wls_struct  | post-hoc |  1.78381 |      0.8154  |   2.22032 |   2.07074 |   2.00359 |    0.84059 |
| posthoc_mint_shrink | post-hoc |  1.99112 |      0.82831 |   2.49595 |   2.31668 |   2.1862  |    0.96566 |
| posthoc_ols         | post-hoc |  2.26645 |      0.85346 |   2.89583 |   2.69431 |   2.58341 |    0.89226 |
