# Table 5. Grouped targetwise 80% interval diagnostics

Seed-42 calibration fits, 126 test readings/36 conditions pooled over five folds; 10-11 calibration groups per fold. Coverage requires every reading within each condition to be covered. Width averages readings. No joint multi-target guarantee.

| Task | Procedure | Target | Condition coverage | Mean width (nm) |
| --- | --- | --- | --- | --- |
| A | Recipe NN (clipped) | bonded | 0.8056 | 0.4425 |
| A | Recipe NN (clipped) | mobile | 0.7778 | 2.381 |
| A | Recipe NN (clipped) | total | 0.7778 | 2.502 |
| A | Simple selector | bonded | 0.8056 | 0.3488 |
| A | Simple selector | mobile | 0.7222 | 0.6548 |
| A | Simple selector | total | 0.6667 | 0.7572 |
| B | Conditional bounded NN | bonded | 0.7778 | 0.6747 |
| B | Conditional bounded NN | mobile | 0.7778 | 0.6747 |
| B | Conditional RF | bonded | 0.6667 | 0.353 |
| B | Conditional RF | mobile | 0.6667 | 0.353 |
