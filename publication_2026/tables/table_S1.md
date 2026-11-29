# Table S1. Inputs and target availability

A and B answer different scientific questions; there is no valid cross-task leaderboard.

| Field | Units | Role | Qualification |
| --- | --- | --- | --- |
| Concentration | g/L | A and B input | Source unit mapping; log transforms differ |
| Solvent descriptors | mixed | A NN input | Polarity; viscosity cP; boiling K; surface tension mN/m |
| Solvent identity | category | B input / selected A trees | Three observed solvents |
| Uncoated thickness | nm | B input only | Operational source label; metrology unverified |
| Total thickness | nm | A target; B input | Never supplied to A inference |
| Bonded thickness | nm | A and B target | Source label; operational protocol needs PI confirmation |
| Mobile thickness | nm | Derived target | Total minus bonded |
| Estimated solution properties | mixed | Not active physics loss | Hypotheses, not new measurements |
