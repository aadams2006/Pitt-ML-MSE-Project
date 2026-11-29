# Table S3. Summary-inclusion sensitivity

Seed 42. Both training arms use the same expanded-cohort group partitions and identical 126 primary test readings. Four summary-only conditions expand the split universe to 40; 15 summaries are training additions only. Do not compare either arm directly against Table 2.

| Task | Procedure | Target | Without (nm) | With (nm) | Change (%) |
| --- | --- | --- | --- | --- | --- |
| A | Recipe NN (clipped) | bonded | 0.09107 | 0.09762 | 7.194 |
| A | Recipe NN (clipped) | mobile | 0.5221 | 0.8012 | 53.46 |
| A | Recipe NN (clipped) | total | 0.5022 | 0.7871 | 56.73 |
| A | Simple selector | bonded | 0.1091 | 0.1173 | 7.509 |
| A | Simple selector | mobile | 0.3135 | 0.2553 | -18.58 |
| A | Simple selector | total | 0.3066 | 0.2716 | -11.41 |
| B | Conditional bounded NN | bonded | 0.1548 | 0.1551 | 0.2143 |
| B | Conditional bounded NN | mobile | 0.1548 | 0.1551 | 0.2143 |
| B | Conditional RF | bonded | 0.1069 | 0.1079 | 0.9672 |
| B | Conditional RF | mobile | 0.1069 | 0.1079 | 0.9672 |
