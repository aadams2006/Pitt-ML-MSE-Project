# Table 2. Grouped OOF measured performance

126 readings, 36 conditions, five outer folds. RMSE/MAE weight conditions equally; R2 weights readings. Means over seeds 11/42/73; SD is optimization variability, not a confidence interval. B mobile errors equal bonded errors algebraically.

| Task | Procedure | Target | RMSE (nm) | Seed SD (nm) | MAE (nm) | Row R2 |
| --- | --- | --- | --- | --- | --- | --- |
| A | Recipe NN (clipped) | bonded | 0.09348 | 0.001027 | 0.07303 | 0.6245 |
| A | Recipe NN (clipped) | mobile | 0.7664 | 0.1316 | 0.3847 | 0.9087 |
| A | Recipe NN (clipped) | total | 0.7538 | 0.1252 | 0.3638 | 0.9151 |
| A | Simple selector | bonded | 0.1081 | 0.001724 | 0.08349 | 0.5577 |
| A | Simple selector | mobile | 0.3221 | 0 | 0.2384 | 0.978 |
| A | Simple selector | total | 0.3073 | 0.001702 | 0.2408 | 0.9804 |
| B | Conditional bounded NN | bonded | 0.1065 | 0.01385 | 0.08142 | 0.5863 |
| B | Conditional bounded NN | mobile | 0.1065 | 0.01385 | 0.08142 | 0.9974 |
| B | Conditional RF | bonded | 0.1018 | 0.0009458 | 0.07834 | 0.6118 |
| B | Conditional RF | mobile | 0.1018 | 0.0009458 | 0.07834 | 0.9975 |
