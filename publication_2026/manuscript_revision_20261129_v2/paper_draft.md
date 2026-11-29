# Machine Learning and Physically Constrained Neural Networks for PDMS Thin-Film Thickness Prediction

Alexander Adams | Department of Mechanical Engineering and Materials Science, University of Pittsburgh

## Abstract

Predicting dry polymer-film thickness requires accounting for solvent-dependent deposition while learning from limited experimental data. This study integrates synthetic-data development, conventional machine learning, Bayesian optimization, analytical coating models, and physically constrained neural networks for bonded and mobile poly(dimethylsiloxane) (PDMS) layers in three solvents. Early benchmarks progressed from conditional generative modeling to bootstrap-based correlated synthesis, producing 3,000 synthetic records; Bayesian random forests achieved development R-squared values of 0.9734 for bonded and 0.9996 for mobile thickness, but these estimates do not establish independent experimental generalization. A subsequent audit retained 126 measured readings in 36 conditions and separated recipe-only prediction from inference using measured total thickness. In grouped evaluation, the recipe selector achieved mobile RMSE of 0.322 nm versus 0.766 nm for a clipped neural network, while conditional random forest and bounded neural inference achieved bonded RMSEs of 0.102 and 0.106 nm. Solvent transfer failures, physical violations and interval undercoverage demonstrate that high synthetic accuracy and admissible neural outputs must be evaluated separately from generalization to new coating conditions.

Keywords: machine learning; random forest; neural networks; synthetic data; dip coating; PDMS; physical constraints.

## 1. Introduction

Dip coating provides a simple route to polymer films whose thickness affects surface interactions and coating function. For PDMS, distinguishing the bonded fraction from the removable or mobile fraction is essential: an empirical model of one response need not describe the other. The practical objective is therefore to predict component thicknesses while identifying which measurements and processing conditions are needed to make those predictions.

The investigation began with a 58-reading hexane dataset and expanded through several connected modeling approaches. Initial experimental regressions motivated synthetic-data development, followed by solvent-property descriptors, five regression families, ensemble learning and Bayesian hyperparameter search. A target-separated analytical comparison then exposed large solvent-dependent errors, motivating measured-data auditing, grouped evaluation and physically constrained neural modeling. This paper reports that progression as one investigation, retaining earlier results while evaluating what each validation design can support.

Three questions organize the analysis. First, how do synthesis, feature construction and model selection affect the apparent accuracy of conventional regressors? Second, how does performance change when validation separates measured processing conditions and distinguishes recipe forecasting from measured-state inference? Third, do output bounds and smoothness regularization improve accuracy, physical admissibility and transfer together? These questions connect the original machine-learning development to the subsequent neural and out-of-fold studies.

Predicting a dry polymer coating requires distinguishing liquid entrained at withdrawal from polymer remaining after solvent loss and interfacial attachment. The Landau-Levich-Derjaguin (LLD) framework describes liquid-film entrainment in a restricted small-capillary-number regime [1, 2, 3]. Experiments on polyvinyl butyral in benzyl alcohol illustrate that agreement for liquid thickness need not extend to the solid film [4]. A useful predictor must identify both its target and the measurements available when a prediction is requested.

Prior lubricant-film work separates adsorption-associated bonded material from a mobile fraction produced by viscous entrainment [5]. This motivates target separation but does not establish the same microscopic mechanism in the present PDMS data. Evaporation and viscosity can alter deposited profiles, as demonstrated in acceleration-mode dip coating [6]. Without measured solution properties and a validated wet-to-dry conversion, an apparent hydrodynamic fit can instead be a fitted concentration response.

Small-data regression adds a validation problem. Finite-sample model selection can bias subsequent evaluation [7], and structured observations require a validation design matching the intended prediction domain [8]. Repeated readings at one solvent/concentration cannot be treated as independent new processing conditions. Synthetic rows are likewise not independent experimental confirmation when their measured parents are unknown. This study asks how accurately existing recipe inputs predict component thicknesses, how supplying measured total changes that problem, and whether bounds and curvature improve accuracy, physical validity or transfer. The analysis uses existing experimental and synthetic data and assesses transfer within the available solvent and concentration coverage.

## 2. Data and prediction tasks

## 2.1. Dataset development and synthetic augmentation

The initial table contained 58 hexane readings with concentration, uncoated-layer thickness, total thickness and bonded thickness. Linear regression, k-nearest neighbors, a backpropagation neural network (BPNN) and random forest were explored directly on these observations. The limited sample supported exploratory diagnostics but offered little basis for stable ranking of flexible regressors. Augmentation was investigated to construct a richer computational benchmark; it did not increase the number of independent experiments.

The first synthesis trial used the SDV implementation of a conditional tabular generative adversarial network (CTGAN), a framework designed for mixed tabular distributions [9]. The original project report described insufficient reproduction of the small source table and did not retain this trial as the primary benchmark. This observation concerns the present training sample and implementation, rather than a general assessment of CTGAN. No quantitative CTGAN-versus-bootstrap superiority estimate is inferred from the surviving artifacts.

The replacement generator resampled source rows and added perturbations correlated through a Cholesky factor of the empirical correlation matrix. In schematic form, a synthetic vector is a resampled source vector plus scaled correlated Gaussian noise, followed by range control. This preserved the intended dependence between concentration and measured thickness variables more directly than independently perturbing columns. Nevertheless, matching pairwise correlation does not preserve every nonlinear relation or enforce nonnegative concentration and mobile thickness.

A 1,000-row hexane benchmark was followed by three solvent-specific synthetic tables of 1,000 rows each. The combined 3,000-row corpus added four fixed solvent descriptors: polarity (XLogP3), viscosity, boiling point and surface tension. Together with concentration, uncoated thickness and total thickness, these formed seven inputs for bonded prediction. Descriptor values were historical solvent-property proxies rather than measured concentration-dependent solution properties. Legacy derived tables labeled concentration as g/mL although source workbook values were in g/L; the measured-data audit corrected the canonical schema while preserving originals.

Physical auditing later identified 113 synthetic rows with negative total-minus-bonded thickness; excluding these left 2,887 rows for the historical mobile model. A broader audit found 192 rows violating concentration or component constraints, so these counts describe different criteria. A subsequent training-only constrained bootstrap generated 300 audit rows with parent identifiers and no invalid records by perturbing nonnegative components and reconstructing total. That feasibility check was not an augmentation efficacy experiment, and its outputs were not inserted into measured-data validation.

## 2.2. Experimental records and audit

The source tables describe PDMS in hexane, toluene and ethyl acetate. Of 142 canonical records, 15 toluene rows are workbook summaries and one individual toluene record has bonded thickness 0.86 nm exceeding total thickness 0.85 nm. These 16 records are excluded from primary fitting and evaluation; original values remain preserved. The retained 126 readings form 36 solvent-by-numeric-concentration groups (Table 1 and Figure 1). Repeated readings remain within their condition, but source metadata do not establish specimen or batch independence. Unequal group sizes motivate condition-weighted reporting.

Concentration uses canonical g/L and thickness nm. Source headers and conversions are retained in the data dictionary; the canonical mapping is an audit convention, not a new measurement. Reported standard withdrawal of 1 mm/s and dwell of 20 s remain assumptions because record-level linkage is unavailable. The 65 cSt polymer specification does not establish diluted-solution viscosity. Solution viscosity, surface tension, density, temperature and wet-to-dry conversion are not measured in these modeling records. Estimated property scenarios do not activate hydrodynamic losses. The uncoated, bonded and total labels are retained from the source tables. The reported experimental sequence was solution dip coating and initial thickness measurement, followed by washing to isolate the bonded layer; the researcher recalls the washing solvent as "Vertrel". [PI confirmation: verify solvent product and grade, wash duration and procedure, drying conditions, substrate preparation, and thickness instrument/method. This protocol description is provisional.]

### Table 1. Primary experimental cohort

Conditions are solvent-by-concentration groups; batch independence is unknown. Concentration minima and maxima are in g/L and refer to retained primary readings.

| Solvent | Readings | Conditions | Min c (g/L) | Max c (g/L) |
| --- | --- | --- | --- | --- |
| Ethyl acetate | 33 | 9 | 0.1 | 10 |
| Hexane | 58 | 16 | 0.02 | 10 |
| Toluene | 35 | 11 | 0.0025 | 50 |

![Figure 1. Cohort and concentration coverage](figures/figure_01.png)

Figure 1. Cohort and concentration coverage (a) The 142 source records yield 126 primary readings after excluding 15 summary rows and one physically inconsistent record. Bars show successive categories, not independent sample sizes. (b) Primary readings (colored circles; overlapping replicates) and excluded summary rows (black crosses). Grouping uses solvent and numeric concentration. The retained cohort contains 36 conditions, not 126 independent coating batches.

## 2.3. Distinct input-availability problems

$$
h_M=h_T-h_B,\qquad h_T=h_B+h_M
$$

Mobile thickness is derived from paired total and bonded readings; it is not an independent assay.

Task A is recipe-only forecasting. Neural inputs are concentration and four fixed solvent descriptors: polarity, viscosity, boiling point and surface tension. Candidate trees also compare solvent-indicator encodings. Measured uncoated, total and bonded thickness are excluded at inference and from prediction bounds. Bonded and mobile outputs are fitted separately; predicted total is their sum. Descriptors encode only three solvent identities and cannot identify causal property effects.

Task B is conditional inference. It receives concentration, uncoated thickness, measured total and solvent indicators, predicts bonded thickness, and derives mobile thickness by subtraction. Its stronger scores are not improvements in recipe-only prediction. Bonded and mobile errors have equal magnitude; total reconstruction is an identity, not a predictive achievement. Table S1 lists input roles and units.

$$
\widehat h_B=h_T\sigma(f_\theta(x)),\qquad \widehat h_M=h_T-\widehat h_B
$$

Task B bounded neural output; sigma is the logistic function and total thickness h_T is supplied.

## 2.4. Physical interpretation of analytical comparators

$$
h_{\mathrm{wet}}\simeq0.94\sqrt{\frac{\gamma}{\rho g}}\left(\frac{\mu U}{\gamma}\right)^{2/3}
$$

Wet-film reference with dynamic viscosity mu, surface tension gamma, density rho, speed U and acceleration g, in consistent SI units.

Equation (3) describes wet liquid entrainment, not a validated dry mobile-layer law. Multiplication by polymer volume fraction additionally assumes a solids-retention and evaporation scenario. The fitted LLD-shaped and saturation comparators here are empirical recipe functions. Their scale factors may absorb missing effects and have no identified mechanistic meaning. Mobile comparators are never scored as bonded predictors. Missing solution measurements and fixed standard-speed assumptions prevent a meaningful velocity-dependence or LLD-residual test.

## 3. Models and evaluation methods

## 3.1. Conventional regression, ensembles and Bayesian optimization

Linear regression supplied an additive baseline; k-nearest neighbors represented local interpolation in standardized input space; the BPNN learned nonlinear combinations of the inputs. Random forests average randomized decision trees, whereas gradient boosting constructs trees sequentially to reduce residual error [10, 11]. Scaling was applied to distance-based and neural models in the historical workflow. Gradient boosting was added during the solvent-expanded study rather than the initial four-model hexane comparison.

The first synthetic benchmark used an 80/20 random split. A later deterministic split trained on rows 0-1999 of the combined corpus and evaluated rows 2000-2999, exposing a substantial distribution shift. Subsequent five-fold cross-validation stratified rows by target-quantile bins to balance response ranges. These experiments answer different questions: balancing the target distribution does not resolve the original transfer problem, and none of the synthetic protocols establishes separation of experimental parents across folds.

The ensemble study compared random forest and gradient boosting with a fixed equal-weight average, an adaptive blend whose forest weight was selected over 0.0 to 1.0 in increments of 0.1 using inner validation, and ridge stacking over out-of-fold base predictions. Bayesian optimization then allocated 32 evaluations to the forest hyperparameter space, varying tree count (100-450), depth (8-30), minimum split size (2-12), leaf size (1-6), feature sampling and bootstrap use. Bayesian search uses previous evaluations to guide subsequent parameter choices [12]; it does not make reuse of the selection folds an independent test.

The bonded search selected 323 bootstrapped trees, maximum depth 30, log2 feature sampling, leaf size 1 and split size 2. The mobile search selected 450 bootstrapped trees, depth 27, unrestricted feature sampling and the same minimum leaf/split sizes. Mobile targets were computed as total minus bonded, with total retained as an input. This explains why that historical problem is measured-state inference rather than prediction from a coating recipe alone. The later conditional baseline and recipe-only models use separately documented procedures and are not rebranded versions of this optimized synthetic estimator.

## 3.2. Candidate procedures and training allocations

The simple recipe selector uses three inner grouped folds to choose a bonded predictor among 20 frozen random-forest and gradient-boosting configurations [10, 11]. Mobile prediction is selected among local linear, scaled LLD-shaped, saturating and analytical-plus-ridge-residual procedures. Local models use solvent-specific training subsets when supported and a pooled training-only fallback for unseen solvents. Both hybrid components are fitted inside the same partition. Selected components use full outer development; exact grids and per-fold selections are archived.

$$
\widehat h_M(c)=\frac{a c}{k+c},\qquad a>0,\ k>0
$$

Saturating comparator: amplitude a has thickness units and k has concentration units. This is a phenomenological shape, not identified adsorption kinetics.

Neural models use two 16-unit tanh hidden layers, Adam with learning rate 0.001 and weight decay 0.0001, gradient clipping at 10, at most 1,500 epochs and patience 150 [13]. Task A uses log(1+c), training-only standardization and training-scale-normalized outputs. Unbounded outputs, nonnegative clipping, softplus outputs and softplus with selected curvature are compared. Task B follows the archived natural-log concentration and total-times-sigmoid architecture. Internal validation chooses checkpoints; outer tests never set scaling, epochs or penalty strength.

Matched neural ablations remain on their inner training subset instead of adding validation rows after checkpoint selection. Task A includes an RF on that same subset with condition weighting; its full-development selector is separately labeled as a larger-allocation reference (Figure 5). Retained B RF uses 300 trees, minimum leaf size 2 and the same subset as the historical row-weighted bounded NN. The later condition-balanced B experiment changes training/checkpoint weighting, so it is not a pure bounds-only comparison with the historical policy.

$$
\mathcal{L}=\frac{1}{NK}\sum_{i=1}^{N}w_i\sum_{t=1}^{K}\left(\frac{\widehat h_{it}-h_{it}}{s_t}\right)^2+\lambda\mathcal{R},\quad w_i\propto\frac{1}{n_{g(i)}}
$$

Weights have mean one; s_t is a training-only target scale and K counts fitted component outputs. Historical B uses w_i=1.

## 3.3. Bounds, smoothness and physics-informed terminology

$$
\mathcal{R}_A=\frac{1}{2N}\sum_{i=1}^{N}\sum_{t=1}^{2}\left[\frac{\partial^2(\widehat h_{it}/s_t)}{\partial z_c^2}\right]^2
$$

A uses standardized transformed concentration z_c. B averages analogous diagonal second derivatives over standardized concentration, uncoated and total thickness, differentiating the total envelope.

Derivative regularization must be distinguished from enforcement of a measured physical law [14]. Equation (6) is the empirical penalty, not the first-derivative form derived by Bishop. Four weights (0, 0.0001, 0.001, 0.01) are selected by internal validation at seed 42; final comparisons use seeds 11, 42 and 73. Hydrodynamic, velocity-curvature and monotonic-sign losses stay zero. Unlike PDE-residual physics-informed networks [15], these models impose admissibility and empirical smoothness. PINN is retained only to identify historical artifacts.

Finalists were retained after exploratory grouped results had been inspected. Their grouped scores are therefore not untouched confirmatory evidence of model choice. Stage 5 froze procedures before new stress/sensitivity fits, but some analytical stress predictions were reused from earlier analyses. Comparisons remain retrospective, with training-only parameter selection and no external validation. No failure was removed and no architecture/patience search followed test errors.

## 3.4. Condition-level validation and metrics

Five outer GroupKFold partitions assign whole solvent-concentration conditions to development or test; every primary reading receives one OOF prediction per procedure and seed. Internal grouped validation stays inside development. Three leave-one-solvent-out splits assess the three specific unseen solvents. Low/high tests hold out numeric concentration extremes using frozen baseline partitions. These tests change the prediction domain and are not interchangeable risk estimates [8].

$$
\mathrm{RMSE}_{\mathrm{cond}}=\left[\frac{1}{G}\sum_{g=1}^{G}\frac{1}{n_g}\sum_{i\in g}(\widehat h_i-h_i)^2\right]^{1/2}
$$

Each condition has equal weight. Condition MAE is analogous with absolute residuals; row R-squared is separately labeled.

Main tables average three seed-specific condition RMSEs. Seed SD is optimization variability, not a confidence interval. Final physical violations require nonnegative components for A and 0 <= bonded <= supplied total for B, with a 1e-6 nm tolerance. RF outputs are not clipped after test inspection. Conservation is checked separately from bound validity.

## 3.5. Intervals and paired descriptive ranges

For each outer split, 35% of development conditions are reserved for calibration at fixed seed 42. Fitting, internal neural validation and analytical selection use only the proper-training pool. Calibration scores are condition-maximum absolute residuals, separately for each target, adapting split-conformal ranking to conditions [16]. Exchangeability of scored conditions and their reading structures is not established here.

$$
S_g=\max_{i\in g}|h_i-\widehat h_i|,\quad k=\lceil(G_{\mathrm{cal}}+1)(1-\alpha)\rceil
$$

q is the kth score (infinite if unavailable), alpha=0.2. Intervals [prediction-q,prediction+q] intersect [0,infinity) for A or [0,supplied total] for B. Empty intersections count uncovered.

Interval centers come from proper-training models rather than larger point-prediction fits. Coverage requires every test reading in a condition to be covered; widths average readings. Intervals are targetwise, not joint multi-target guarantees. Physical intersection does not account for measurement error in total. Distribution shift can defeat exchangeability arguments [17]; no shift-robust guarantee or post-test adjustment of alpha is made.

Descriptive ranges use 2,000 paired bootstrap resamples of conditions [18]. Reading MSE is averaged within condition and then across seeds, preventing seed/fold pseudo-replication. Grouped/edge resampling preserves the solvent mixture; solvent-holdout ranges are within each named solvent. No population interval is inferred from three solvent identities. Ranges condition on fitted folds and omit refitting and unknown batch effects.

$$
\overline{e}_g=\frac{1}{S}\sum_{s=1}^{S}\frac{1}{n_g}\sum_{i\in g}(\widehat h_{is}-h_i)^2,\quad \Delta^*=\sqrt{\langle\overline{e}^A\rangle_*}-\sqrt{\langle\overline{e}^B\rangle_*}
$$

Both procedures share resampled condition IDs. The root of seed-averaged MSE differs from the mean seed RMSE in main tables.

## 3.6. Sensitivity, synthetic-data exclusion and software

Summary inclusion uses a common five-fold group partition over all 141 physically valid records in 40 conditions, including four conditions present only in summaries. With-summary and without-summary training arms are evaluated on identical primary test readings; each of the 126 readings appears once per arm. Internal selection remains within development and seed 42 is fixed. These different partitions preclude direct comparison against the primary grouped score.

Input sensitivity draws 100 paired total/uncoated residual vectors per test reading from within-condition deviations in training replicates. Same-solvent pools are used where available; solvent holdouts borrow other training-solvent pools and are flagged. Singletons do not provide residuals. Inputs are projected to numerical validity, targets remain unchanged, and source lineage is saved. This is a perturbation diagnostic, not measured instrument accuracy or new data. Concentration/property noise is not invented.

The legacy 3,000-row synthetic dataset lacks verified parent-condition lineage and is excluded from the measured-data fits and reported test populations. This decision does not establish that augmentation is ineffective. Synthetic-distribution scores remain historical development results. Conventional models use scikit-learn and neural models use PyTorch [19, 20]. Dependency versions, predictions, memberships, checkpoint histories and analysis code accompany the draft.

## 4. Results

## 4.1. Synthetic-data benchmarks and model development

On the 1,000-row synthetic hexane random split, optimized forest, BPNN, k-nearest neighbors and linear regression achieved R-squared values of 0.8082, 0.7984, 0.7972 and 0.7398, respectively (Table 2; Figure 2a). These results show that multiple families represented the generated distribution reasonably well; the modest differences did not establish a universal algorithm ranking.

### Table 2. Historical synthetic hexane benchmark

Optimized models on the 1,000-row synthetic hexane corpus with a random 80/20 split. These are development scores within a generated distribution, not independent experimental validation. RMSE and MAE are in nm.

| Model | R2 | RMSE (nm) | MAE (nm) |
| --- | --- | --- | --- |
| BPNN | 0.7984 | 0.04192 | 0.03112 |
| KNN | 0.7972 | 0.04204 | 0.02793 |
| Linear Regression | 0.7398 | 0.04762 | 0.03992 |
| Random Forest Regression | 0.8082 | 0.04088 | 0.02726 |

The original three-input sequential holdout produced negative R-squared values for every baseline, including approximately -332 for BPNN and -1.22 for random forest, as recorded in the earlier manuscript. Expanding the feature set and optimizing the holdout forest increased its reported R-squared to 0.3284. The recovery remained incomplete and cannot be attributed solely to chemistry descriptors because model configuration also changed. This failure was an early indication that the training and test populations differed materially.

Within the target-stratified synthetic corpus, the forest achieved pooled OOF R-squared of 0.971620. Stacking improved this to 0.972202, while Bayesian optimization reached 0.973424 with RMSE 0.029855 nm (Table 3; Figure 2b). The best mean search-fold score, 0.973392, differs from pooled OOF R-squared and should not be substituted for it. The small ensemble and tuning gains are development results conditional on the generator and selection procedure, not evidence that the coating process can be forecast at this precision.

### Table 3. Historical solvent-expanded ensemble comparison

Bonded-thickness predictions on 3,000 synthetic rows using target-quantile-stratified five-fold validation. The Bayesian search reused these folds; its OOF score is selection-conditioned. These scores cannot be compared directly with measured, condition-grouped results.

| Model | R2 | RMSE (nm) | MAE (nm) |
| --- | --- | --- | --- |
| Stacked Ridge | 0.9722 | 0.03053 | 0.01986 |
| Adaptive Blend | 0.9720 | 0.03065 | 0.01982 |
| Fixed Blend 50/50 | 0.9719 | 0.03069 | 0.02015 |
| Random Forest | 0.9716 | 0.03085 | 0.01966 |
| Gradient Boosting | 0.9698 | 0.0318 | 0.02152 |
| Bayesian RF | 0.9734 | 0.02985 | 0.01859 |

![Figure 2. Historical model-family and ensemble comparisons](figures/figure_H1.png)

Figure 2. Historical model-family and ensemble comparisons Historical development benchmarks: (a) optimized model families on the synthetic hexane random split; (b) ensembles and Bayesian optimization on the solvent-expanded synthetic corpus. The panels have different populations and validation protocols. Lower errors within either panel do not establish improvement on independent measured conditions.

The mobile forest improved from baseline OOF R-squared 0.999350 and RMSE 0.046171 nm to 0.999597 and 0.036338 nm after Bayesian search; optimized MAE was 0.020013 nm in the saved run record. These high scores are retained because they document substantial earlier model development. Their interpretation is limited by synthetic parent dependence, selection-fold reuse and the presence of total thickness in both the feature vector and the target definition.

## 4.2. Analytical comparison and solvent-specific failure

The historical analytical study multiplied wet LLD thickness by an approximate polymer volume fraction, c/(c+965), for concentration c in g/L and assumed PDMS density 0.965 g/mL. It used a withdrawal speed of 1 mm/s and fixed solvent-property estimates without fitting a retention factor. Its target was mobile thickness; LLD was excluded from bonded-thickness comparisons. The conversion assumes a particular solids-retention and drying scenario and is not a measured wet-to-dry relation.

On the source experimental tables, the fixed-property approximation gave mobile R-squared 0.990529 and RMSE 0.267725 nm for hexane. Toluene and ethyl acetate RMSEs were 30.529349 and 2.821235 nm (Table 4; Figure 3). The extreme negative toluene R-squared is accentuated by its narrow response range, but the large RMSE independently confirms the scale error. The synthetic-trained forest reproduced these source-related tables closely; because those experiments informed synthesis, this agreement is not an external validation result.

### Table 4. Historical mobile-layer comparison with source experiments

Archived source-table comparison after fitting the synthetic mobile model. The source experiments contributed to synthesis, so RF agreement is not an external test. Historical toluene includes summary rows and clips one negative mobile difference; the primary measured cohort instead excludes these records. RMSE and MAE are in nm.

| Solvent | Model | R2 | RMSE (nm) | MAE (nm) |
| --- | --- | --- | --- | --- |
| Hexane | LLD mobile | 0.990529 | 0.2677 | 0.2118 |
| Hexane | Bayesian RF | 0.999986 | 0.01039 | 0.006432 |
| Toluene | LLD mobile | -95254.722098 | 30.53 | 15.31 |
| Toluene | Bayesian RF | 0.930008 | 0.02617 | 0.01133 |
| Ethyl Acetate | LLD mobile | -18.186017 | 2.821 | 1.654 |
| Ethyl Acetate | Bayesian RF | 0.999790 | 0.009323 | 0.006729 |

![Figure 3. Historical analytical mobile-layer comparison](figures/figure_H2.png)

Figure 3. Historical analytical mobile-layer comparison Mobile-layer errors on the historical source experimental tables. The concentration-adjusted, fixed-property LLD approximation is strongly solvent-dependent. RF agreement measures reconstruction of source-related data, not independent generalization. The logarithmic axis displays the large scale difference without truncating the toluene error.

The subsequent solvent-specific analysis showed that the discrepancy was not simply an amplitude offset. The fixed concentration dependence has local log-log slope 965/(965+c), approximately 0.95-1.00 over the observed range, whereas descriptive condition-mean slopes were 0.784 for hexane, 0.301 for ethyl acetate and -0.014 for toluene. Constant changes in speed or fluid properties change amplitude without reproducing these distinct shapes. These slopes describe the observed cohort and do not identify evaporation, adsorption or solution rheology as a causal explanation.

Training-only scaled-LLD and saturation comparators were therefore evaluated alongside local empirical models. Their fitted scales can absorb missing transport and drying effects, so they should not be interpreted as identified physical parameters. The later nested comparisons retain this analytical work, while the neural study tests whether algebraic constraints and regularization supply additional predictive benefit without assuming unmeasured physics.

## 4.3. Recipe-only accuracy within the cohort

Table 5 reports grouped measured performance. The simple selector achieves mobile/derived-total condition RMSEs of 0.322/0.307 nm, compared with 0.766/0.754 nm for the clipped recipe NN. The NN has lower bonded RMSE (0.093 versus 0.108 nm). The fixed solvent-local linear mobile baseline reaches an even lower 0.229 nm in the single-seed archived baseline comparison (Table S4). It remains visible as a simpler benchmark; no stress/interval result from the selector is attributed to that separate linear model, and no post-test promotion is made. Figure 4 shows seed-42 parity/residuals and Figure S1 separates solvent-specific errors. These results support target-dependent choices within the cohort rather than a universally superior model.

### Table 5. Grouped OOF measured performance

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

![Figure 4. Recipe-only parity and residuals](figures/figure_02.png)

Figure 4. Recipe-only parity and residuals Task A grouped OOF predictions, seed 42, for bonded, mobile and derived total thickness. Every primary reading is predicted once per procedure. Circles denote the simple selector and triangles the clipped NN; colors identify solvent. Panels show readings, whereas headline error weights conditions equally. These are not predictions from an all-data model or a seed ensemble.

Under the matched neural allocation, recipe NN mobile error is lower than matched RF (1.325 nm), but this does not erase the larger-development simple reference advantage. Selected curvature changes mobile RMSE from 0.849 to 0.845 nm, a mean reduction of only 0.0033 nm. Clipping improves the unbounded NN from 0.778 to 0.766 nm. Figure 5 separates interventions and training budgets; Table S4 retains individual analytical and conventional mobile baselines. Neither a small curvature gain nor admissible outputs identify a physical mechanism.

![Figure 5. Task A model and physical-constraint comparisons](figures/figure_03.png)

Figure 5. Task A model and physical-constraint comparisons Task A grouped OOF condition RMSE. Dots are seeds 11, 42 and 73; black marks indicate their mean, not a confidence interval. Above the dotted separator all procedures use the same neural training subset and condition-balanced fits. The simple selector below the separator refits on the larger outer-development allocation after inner selection. It is a practical reference, not an allocation-matched ablation. Bounds, clipping and curvature are separate interventions; horizontal axes use linear scales. Both error axes start at zero; small numerical differences are not evidence of statistical or practical significance.

## 4.4. Conditional inference and retained neural failure

Task B historical RF and bounded NN bonded RMSEs are 0.102 and 0.106 nm; the archived curvature NN is similar at 0.106 nm. These conditional errors rely on supplied total thickness. Under the newer condition-balanced policy, bounds-only/selected-curvature errors rise to 0.290/0.288 nm. The selected-minus-zero curvature change is approximately -0.00194 nm and does not repair the failure (Figure 6).

Seed 73 in outer fold 3 selected epoch 1 and stopped after the patience budget; test RMSE was approximately 1.366 nm despite favorable internal loss. That run remains in all relevant means and seed displays. The balanced candidate was not promoted. Archived Stage 4 full-data experimental checkpoints have no independent deployment-fit score and are not used in OOF figures.

![Figure 6. Task B bounds and curvature ablations](figures/figure_04.png)

Figure 6. Task B bounds and curvature ablations Task B grouped OOF bonded error (mobile error has identical magnitude because total is supplied). (a) Archived row-weighted models appear above the separator; the newer condition-balanced neural ablations appear below. Same outer partitions do not make the weighting policies interchangeable. Dots show seeds; the large seed-73 balanced-model failure is retained. (b) Paired selected-curvature minus bounds-only differences under the new policy. Small curvature gains do not overcome checkpoint instability. No hydrodynamic residual was active. Panel (b) uses a symmetric -0.1 to 0.1 nm scale; annotations give the much smaller observed differences. This display range is a plotting convention, not a measured noise threshold.

## 4.5. Transfer, physical validity and uncertainty

Table 6 and Figure 7 show stress tests. Pooled descriptive solvent-holdout mobile RMSE is 12.129 nm for the simple recipe selector and 2.836 nm for the NN; each held solvent is shown separately to avoid treating three solvents as a sampled population. High-concentration mobile RMSE reaches 2.741 and 3.988 nm. Conditional RF bonded error is 0.272 nm under pooled solvent holdouts versus 1.032 nm for bounded NN. These findings weaken broad generalization claims based on grouped accuracy.

### Table 6. Stress-test performance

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

![Figure 7. Distribution shift and interval performance](figures/figure_05.png)

Figure 7. Distribution shift and interval performance Task A mobile and Task B bonded results. Point errors average condition RMSE over three seeds; intervals use separate seed-42 proper-training/calibration fits. EA means ethyl acetate. Solvent-holdout points each evaluate the named unseen solvent; edge tests hold out numeric concentration extremes. Coverage is the fraction of conditions with every reading covered by a targetwise interval. The dashed line is the nominal 80% level, not an achieved guarantee. Width is averaged across readings. Unconnected, horizontally offset dots compare categorical regimes without implying continuity.

Lower error does not ensure physical validity. Under solvent holdouts the conditional RF predicts bonded thickness above supplied total for 4.8-7.1% of readings across seeds, with maximum excess 0.0917 nm. Derived mobile thickness is then negative. Table 7 reports final-output violations. Bounded B and clipped A outputs meet their algebraic constraints, but those constraints do not establish mechanistic validity or remove measurement error in the total input.

### Table 7. Final-output physical violations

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

Grouped nominal 80% targetwise condition coverage ranges from 0.667 to 0.806 (Table 8). The simple recipe selector covers all readings in 72.2% of mobile conditions and 66.7% of total conditions; conditional RF reaches 66.7%. Recipe NN reaches 77.8% for mobile/total with wider intervals. These diagnostics do not establish nominal reliability. Small calibration populations, unequal reading structure and distribution shifts constrain interpretation. Table S2 reports paired descriptive ranges conditional on fitted procedures; those ranges do not quantify new batches, refitting or unseen solvent families.

### Table 8. Grouped targetwise 80% interval diagnostics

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

## 4.6. Sensitivity to summaries and measured inputs

On paired expanded-cohort partitions, adding summaries increases recipe-NN mobile error by 53.5% and total error by 56.7%; the simple selector improves mobile error by 18.6%. Conditional errors change by approximately 0.2% for bounded NN and 1.0% for RF (Table S3). These sensitivity results on common test records do not replace primary scores. The strong recipe response qualifies stability claims.

Recipe-only predictions are invariant to total/uncoated perturbations up to float32 rounding. Across conditional contexts, maximum perturbation shifts are 0.775 nm for bounded NN and 0.547 nm for RF. These maxima are not estimated measurement uncertainties, and borrowed residual pools may not represent an unseen solvent. Historical one-fold learning curves and constructed smoothness paths remain diagnostic supplements (Figures S2-S3), not independent validation.

## 5. Discussion and applicability

The full investigation shows why the development history matters. Synthesis enabled broad computational comparisons, descriptor expansion improved representation, and ensembles and Bayesian optimization extracted small additional gains from the generated corpus. The analytical comparison then exposed solvent-dependent behavior that aggregate ML scores concealed. The measured-data and neural studies extend these findings by changing the validation unit and input availability; they do not erase the earlier engineering work or demonstrate that synthetic augmentation is intrinsically ineffective.

Earlier importance and residual diagnostics emphasized concentration, total and uncoated thickness, with solvent descriptors contributing additional structure. Those rankings motivate predictive hypotheses but not causal attribution: several descriptors take only three solvent-specific values, and measured thickness inputs summarize the film state. Correlated features and the synthetic generator can redistribute apparent importance. The recipe-only task removes these measured-state shortcuts; its results therefore address a more demanding use case than historical seven-input inference.

Prediction claims depend on the input contract and validation population as much as algorithm choice. An analytical-shape procedure can outperform a NN within the observed mobile cohort yet fail badly in solvent transfer. A conditional forest can outperform a bounded NN numerically yet violate nonnegative mobile thickness. Accuracy, admissibility and generalization are distinct outcomes that must all appear in the comparison.

Bounds provide an admissible range and curvature regularizes flexible functions, but neither supplies missing rheology, evaporation history or adsorption measurements. Small curvature gains and the retained checkpoint failure do not show that a governing coating law was learned. Estimated fluid-property scenarios are hypotheses rather than observations. Prior lubricant/polymer literature motivates separating mechanisms [4, 5], not assuming equivalence across chemistries.

Unknown batches and correlated readings may leave dependence after condition grouping. Only three solvents are represented; fixed descriptors cannot identify independent property effects. Mobile thickness inherits covariance from subtraction. Instrument uncertainty and operational bonded-layer definitions are incomplete. Finalists were retained after exploration and no external cohort is available. Some earlier run-manifest source hashes do not match any recovered version in local Git history. Archived numerical outputs remain preserved and independently checked, but exact retrospective source certification is unresolved; the package records this rather than rewriting manifests.

The defensible domain is retrospective condition-level prediction within the observed solvent/concentration cohort, with explicit measured-input requirements for B. Unsupported applications include reliable unseen-solvent prediction, unqualified extrapolation, inverse design outside the supported range and guaranteed 80% coverage. No new experimental data are assumed. Existing lab records may clarify metadata but cannot create an independent test set.

## 6. Conclusions

This investigation developed and evaluated a sequence of machine-learning approaches for bonded and mobile PDMS thickness, from correlated synthetic-data generation and conventional regressors to Bayesian forest optimization and physically constrained neural networks. The historical synthetic benchmarks established strong within-corpus fits and small gains from ensembles and tuning, while the analytical mobile-layer study revealed substantial solvent-dependent departures from the fixed-property LLD approximation. Condition-grouped measured-data evaluation then showed that simple recipe models remain competitive and that supplied total thickness changes the prediction problem fundamentally. Output bounds preserve admissibility, but the tested curvature penalties yield only small average improvements and do not establish a transferable coating law. The combined evidence supports bounded claims about prediction within the observed cohort and identifies transfer, calibration and data provenance as the principal limitations.

## Data, code and declarations

Analysis code, source-data mappings, archived predictions, split memberships, model records and figure data are retained in the project repository. Data availability: [PI to confirm data-release permissions, access conditions and the final repository or archive link.]

## Funding

[PI to confirm funding organization(s), award or contract number(s), and required acknowledgment wording.]

## Author contributions

[PI to confirm author list/order and individual contributions, including experimental work, conceptualization, methodology, software, validation, analysis, supervision and writing.]

## Competing interests

[Authors and PI to provide the competing-interest declaration.]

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
