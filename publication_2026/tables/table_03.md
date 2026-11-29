# Table 3. Stress-test performance

A mobile and B bonded condition RMSE, averaged over three seeds. Each solvent is held out in full; concentration-edge holdouts are pooled. N counts readings and G counts conditions. Complete target-specific errors remain in the machine-readable Stage 5 tables.

| Task | Test | Procedure | N | G | RMSE (nm) |
| --- | --- | --- | --- | --- | --- |
| A | EA held out | Simple selector | 33 | 9 | 0.8577 |
| A | EA held out | Recipe NN (clipped) | 33 | 9 | 0.9781 |
| B | EA held out | Conditional RF | 33 | 9 | 0.2966 |
| B | EA held out | Conditional bounded NN | 33 | 9 | 0.3964 |
| A | Hexane held out | Simple selector | 58 | 16 | 4.144 |
| A | Hexane held out | Recipe NN (clipped) | 58 | 16 | 3.672 |
| B | Hexane held out | Conditional RF | 58 | 16 | 0.326 |
| B | Hexane held out | Conditional bounded NN | 58 | 16 | 1.494 |
| A | Toluene held out | Simple selector | 35 | 11 | 21.35 |
| A | Toluene held out | Recipe NN (clipped) | 35 | 11 | 2.255 |
| B | Toluene held out | Conditional RF | 35 | 11 | 0.1227 |
| B | Toluene held out | Conditional bounded NN | 35 | 11 | 0.2553 |
| A | Low c | Simple selector | 39 | 9 | 0.1418 |
| A | Low c | Recipe NN (clipped) | 39 | 9 | 0.3011 |
| B | Low c | Conditional RF | 39 | 9 | 0.1048 |
| B | Low c | Conditional bounded NN | 39 | 9 | 0.1476 |
| A | High c | Simple selector | 27 | 9 | 2.741 |
| A | High c | Recipe NN (clipped) | 27 | 9 | 3.988 |
| B | High c | Conditional RF | 27 | 9 | 0.1814 |
| B | High c | Conditional bounded NN | 27 | 9 | 0.424 |
