# Table 4. Final-output physical violations

Violation threshold is 1e-6 nm. A requires nonnegative components; B requires 0 <= bonded <= supplied total. Fraction averages seeds; maximum is over seeds and readings. B excess produces negative derived mobile thickness. RF is not retroactively clipped.

| Task | Test | Procedure | Violation fraction | Max excess (nm) |
| --- | --- | --- | --- | --- |
| A | Grouped | Recipe NN (clipped) | 0 | 0 |
| A | Grouped | Simple selector | 0 | 0 |
| A | Solvent holdout | Recipe NN (clipped) | 0 | 0 |
| A | Solvent holdout | Simple selector | 0 | 0 |
| A | High c | Recipe NN (clipped) | 0 | 0 |
| A | High c | Simple selector | 0 | 0 |
| A | Low c | Recipe NN (clipped) | 0 | 0 |
| A | Low c | Simple selector | 0 | 0 |
| B | Grouped | Conditional bounded NN | 0 | 0 |
| B | Grouped | Conditional RF | 0 | 0 |
| B | Solvent holdout | Conditional bounded NN | 0 | 0 |
| B | Solvent holdout | Conditional RF | 0.05556 | 0.09165 |
| B | High c | Conditional bounded NN | 0 | 0 |
| B | High c | Conditional RF | 0 | 0 |
| B | Low c | Conditional bounded NN | 0 | 0 |
| B | Low c | Conditional RF | 0 | 0 |
