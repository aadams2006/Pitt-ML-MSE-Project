# Supplementary Information: Machine Learning for PDMS Thin-Film Thickness Prediction

Alexander Adams | Department of Mechanical Engineering and Materials Science, University of Pittsburgh

## Supplementary information

These input definitions and sensitivity diagnostics accompany measured test results. Legacy synthetic scores are historical development results, not primary evidence. Read reproduction/provenance notes before treating the package as submission-ready.

### Table S1. Inputs and target availability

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

## S1. Candidate specification and training budgets

The exact frozen grid is publication_2026/stage_03/search_space.json: 20 bonded tree candidates (12 forest/eight boosting) and four mobile families. Three inner grouped folds score condition MSE. NN architecture is fixed at 16/16 tanh; four curvature weights are compared. Stage 5 retains clipped recipe NN/simple selector for A and historical RF/bounded NN for B. Point seeds are 11/42/73, while calibration and summary sensitivity use 42. No architecture, optimizer or patience change follows stress results.

Fit memberships and preprocessing reside in timestamped runs. The selector refits on full development; neural fits and matched RF reserve validation. Calibration creates smaller proper-training fits, so interval centers can differ from primary point predictions. Table 5 compares practical procedures; Figure 5 supplies allocation-matched A controls.

## S2. Solvent errors and paired ranges

![Figure S1. Task A solvent-specific grouped errors](figures/figure_S1.png)

Figure S1. Task A solvent-specific grouped errors Task A grouped OOF condition RMSE by solvent and target, mean of three seed scores. EA means ethyl acetate. These are within-cohort grouped errors, not leave-solvent-out results. No seed SD is interpreted as a confidence interval.

### Table S2. Paired descriptive error ranges

A: NN minus simple selector. B: RF minus bounded NN. Seeds are collapsed within condition before 2,000 paired condition bootstrap draws. Negative favors the first model. Ranges are conditional on fitted folds, not population confidence intervals; no pooled three-solvent inference.

| Task | Target | Delta RMSE (nm) | 2.5% (nm) | 97.5% (nm) |
| --- | --- | --- | --- | --- |
| A | bonded | -0.0146 | -0.03942 | 0.00958 |
| A | mobile | 0.4518 | 0.037 | 0.7959 |
| A | total | 0.4534 | 0.04844 | 0.7865 |
| B | bonded | -0.005322 | -0.02904 | 0.0174 |
| B | mobile | -0.005322 | -0.02904 | 0.0174 |

Bootstrap draws share condition IDs across compared models. Grouped/edge draws preserve solvent composition; leave-solvent-out ranges are within each held solvent. Saved indices permit exact reconstruction. Model refitting and unknown batch covariance are omitted, so the ranges are descriptive rather than definitive significance tests.

## S3. Summary and perturbation sensitivity

### Table S3. Summary-inclusion sensitivity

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

Summary-only conditions change the split universe. Both arms use identical expanded-cohort folds and primary test records, rather than comparing incompatible partitions. The invalid record stays excluded. Input perturbations reuse paired training residuals only; they neither perturb targets nor supply new experimental observations.

### Table S4. Recipe-only mobile analytical and conventional baselines

Archived Stage 2 grouped OOF results, one seed per baseline as shown. Fitted baselines use outer development with equal condition weighting; fixed LLD is unfitted and unvalidated as a dry-film law. These are individual baselines, not post-test selected winners or three-seed NN ablations.

| Procedure | Seed | RMSE (nm) | MAE (nm) | N | G |
| --- | --- | --- | --- | --- | --- |
| fixed_lld | 42 | 15.21 | 4.525 | 126 | 36 |
| gb_balanced | 42 | 1.052 | 0.5655 | 126 | 36 |
| linear_local | 42 | 0.229 | 0.1561 | 126 | 36 |
| mean_pooled | 42 | 2.671 | 1.69 | 126 | 36 |
| rf_balanced_pooled | 42 | 0.9053 | 0.4813 | 126 | 36 |
| ridge_balanced | 42 | 2.547 | 1.523 | 126 | 36 |
| saturating_mobile_local | 42 | 0.4163 | 0.2878 | 126 | 36 |
| scaled_lld_local | 42 | 0.3644 | 0.2857 | 126 | 36 |

Table S4 retains the individual analytical and conventional recipe baselines, including the unfitted LLD reference. A calibrated shape can be useful within the sampled domain without identifying the hydrodynamic or dry-film mechanism. Baseline seeds and training allocations are stated to prevent conflation with three-seed matched neural ablations.

## S4. Learning curves and constructed paths

![Figure S2. One-fold learning-curve sensitivity](figures/figure_S2.png)

Figure S2. One-fold learning-curve sensitivity Re-rendering of the archived Task B learning-curve results, fold 1 only. Thin traces are optimization seeds; bold traces are seed means. Fractions refer to the original training allocation. This experiment does not estimate a universal sample-size requirement, learning asymptote or independent-batch learning curve.

![Figure S3. Constructed smoothness diagnostics](figures/figure_S3.png)

Figure S3. Constructed smoothness diagnostics Task B fold-1, seed-42 concentration sweeps within the training-supported range. Supplied total and uncoated inputs follow the archived constructed path; these are neither new observations nor evidence for a physical concentration law. Fold 1 selected zero curvature, so the two curves overlap. Selection is based on internal validation, not these sweeps.

Historical learning curves use one outer fold: seed variation is not split variation. Constructed sweeps follow saved supplied-thickness paths inside training-supported concentration limits. Their smoothness is not a measured concentration law. Neither diagnostic resolves independent-data generalization.

## S5. Historical synthetic work and provenance

The main text now reports the earlier synthetic benchmarks, Bayesian optimization, mobile-layer comparison and solvent-failure analysis alongside measured-data validation. Historical numbers retain their original populations and input requirements. Source paths and checksums for the restored comparisons are provided in the revision evidence manifest.

Stage 7 compares historical source hashes with current bytes, common newline normalizations and available Git versions. Eight source entries across Stages 2-4 remain unmatched (some share the same source file). Earlier checksum tests consequently remain red. Stage 5 source hashes are consistent with recorded sources. Incoming files remain unchanged except status. New figure/table manifests bind derived outputs to numerical inputs and plotting code. A representative checkpoint/refit smoke test does not certify every historical fit.

## S6. PI review items

Confirm bonded/mobile operational definitions, substrate preparation, thickness instrument/uncertainty, units, specimen/batch relationships, and record linkage to standard withdrawal/dwell. These are requests to interpret existing records, not collect new data. Confirm authorship/contributions, funding, release permissions and venue. Retain shift failures, undercoverage and provenance qualifications unless new evidence supports an explicit revision.

## References

[1] L. Landau and B. Levich. Dragging of a Liquid by a Moving Plate. Acta Physicochimica U.R.S.S. 17, 42-54 (1942). https://iypt.ru/wp-content/uploads/2021/09/Dragging-of-a-Liquid-by-a-Moving-Plate-1.pdf

[2] B. V. Derjaguin. On the thickness of the liquid film adhering to the walls of a vessel after emptying. Progress in Surface Science 43(1-4), 134-137 (1993), historical reprint. https://doi.org/10.1016/0079-6816(93)90022-N

[3] S. D. R. Wilson. The drag-out problem in film coating theory. Journal of Engineering Mathematics 16, 209-221 (1982). https://link.springer.com/article/10.1007/BF00042717

[4] Z. Zhang, F. Peng, and K. G. Kornev. The Thickness and Structure of Dip-Coated Polymer Films in the Liquid and Solid States. Micromachines 13(7), 982 (2022). https://www.mdpi.com/2072-666X/13/7/982

[5] A. G. Merzlikine, L. Li, P. M. Jones, and Y.-T. Hsia. Lubricant layer formation during the dip-coating process: influence of adsorption and viscous flow mechanisms. Tribology Letters 18, 279-286 (2005). https://link.springer.com/article/10.1007/s11249-004-2753-8

[6] M. Faustini, D. R. Ceratti, B. Louis, M. Boudot, P.-A. Albouy, C. Boissiere, and D. Grosso. Engineering functionality gradients by dip coating process in acceleration mode. ACS Applied Materials & Interfaces 6(19), 17102-17110 (2014). https://pubmed.ncbi.nlm.nih.gov/25145291/

[7] G. C. Cawley and N. L. C. Talbot. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. Journal of Machine Learning Research 11, 2079-2107 (2010). https://jmlr.org/papers/v11/cawley10a.html

[8] D. R. Roberts, V. Bahn, S. Ciuti, M. S. Boyce, J. Elith, G. Guillera-Arroita, S. Hauenstein, J. J. Lahoz-Monfort, B. Schroeder, W. Thuiller, D. I. Warton, B. A. Wintle, F. Hartig, and C. F. Dormann. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40(8), 913-929 (2017). https://nsojournals.onlinelibrary.wiley.com/doi/10.1111/ecog.02881

[9] L. Xu, M. Skoularidou, A. Cuesta-Infante, and K. Veeramachaneni. Modeling Tabular Data using Conditional GAN. Advances in Neural Information Processing Systems 32 (2019). https://arxiv.org/abs/1907.00503

[10] L. Breiman. Random Forests. Machine Learning 45, 5-32 (2001). https://link.springer.com/article/10.1023/A:1010933404324

[11] J. H. Friedman. Greedy function approximation: A gradient boosting machine. Annals of Statistics 29(5), 1189-1232 (2001). https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full

[12] J. Snoek, H. Larochelle, and R. P. Adams. Practical Bayesian Optimization of Machine Learning Algorithms. Advances in Neural Information Processing Systems 25 (2012). https://arxiv.org/abs/1206.2944

[13] D. P. Kingma and J. Ba. Adam: A Method for Stochastic Optimization. International Conference on Learning Representations (2015); arXiv:1412.6980. https://arxiv.org/abs/1412.6980

[14] C. M. Bishop. Training with noise is equivalent to Tikhonov regularization. Neural Computation 7(1), 108-116 (1995). https://www.microsoft.com/en-us/research/publication/training-with-noise-is-equivalent-to-tikhonov-regularization/

[15] M. Raissi, P. Perdikaris, and G. E. Karniadakis. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics 378, 686-707 (2019). https://doi.org/10.1016/j.jcp.2018.10.045

[16] J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman. Distribution-Free Predictive Inference for Regression. Journal of the American Statistical Association 113(523), 1094-1111 (2018). https://doi.org/10.1080/01621459.2017.1307116

[17] R. F. Barber, E. J. Candes, A. Ramdas, and R. J. Tibshirani. Conformal prediction beyond exchangeability. The Annals of Statistics 51(2), 816-845 (2023). https://doi.org/10.1214/23-AOS2276

[18] B. Efron. Bootstrap Methods: Another Look at the Jackknife. Annals of Statistics 7(1), 1-26 (1979). https://projecteuclid.org/journals/annals-of-statistics/volume-7/issue-1/Bootstrap-Methods-Another-Look-at-the-Jackknife/10.1214/aos/1176344552.full

[19] F. Pedregosa et al. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research 12, 2825-2830 (2011). https://jmlr.org/papers/v12/pedregosa11a.html

[20] A. Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems 32 (2019); arXiv:1912.01703. https://arxiv.org/abs/1912.01703
