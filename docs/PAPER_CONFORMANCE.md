\# Paper–Companion Conformance Record



\## Scope



This document records computational conformance checks between the public

paper companion and the frozen historical results used in the manuscript:



\*\*Evaluating Domain Generalization in Agricultural Deep Learning through

Multi-Seed LOSO Validation and Explainable AI\*\*



The checks reported here do not represent new model training. They verify that

the public companion reconstructs the relevant experimental design and derives

the reported summary statistics from frozen historical seed-level results.



\## Experimental design



The historical deep-learning experiment consists of:



\- 4 held-out geographical domains: NSW, Tas, Vic, WA

\- 2 CNN architectures: ResNet50 and EfficientNet-B0

\- 3 random seeds: 42, 123, 2025

\- 24 total architecture × seed × held-out-state runs



The canonical dataset contains 357 unique images.



\## LOSO split conformance



The public data reconstruction and LOSO implementation were independently

compared with the frozen historical split manifest.



Result:



\- 36/36 state × seed × role membership comparisons passed

\- train, validation, and test membership matched the historical manifest

\- held-out-state isolation was preserved



Status: \*\*PASS\*\*



\## WRMSLE summary conformance



The public `architecture\_state\_summary.csv` was compared with the independently

reconstructed historical WRMSLE seed statistics for all eight

architecture × held-out-state combinations.



Maximum absolute differences:



\- mean WRMSLE: 0.0

\- SD across seeds: 1.1102230246251565e-16



Tolerance used for the audit: 1e-12.



Status: \*\*PASS\*\*



\## Dry\_Total\_g metric conformance



The public `paper\_dry\_total\_metrics.csv` was independently compared with the

historically reconstructed summaries for:



\- WRMSLE

\- MAE

\- RMSE

\- R²



For each metric, both the mean and sample standard deviation across the three

seeds were checked for all eight architecture × held-out-state combinations.



This corresponds to 64 numerical quantities.



Maximum absolute discrepancy across the comparison was approximately

3.55e-15, consistent with floating-point representation.



Status: \*\*PASS\*\*



## Manuscript Table 2

`paper_table2_loso_wrmsle.csv` reproduces the WRMSLE statistics reported in
Manuscript Table 2 from the frozen 24-run historical results.

For each architecture × held-out state combination, mean test WRMSLE and sample
standard deviation are calculated across the three historical random seeds
(42, 123, and 2025).

The confidence bounds have a different origin from the across-seed standard
deviation. For each individual model–seed–LOSO run, the historical pipeline
estimated a 95% bootstrap confidence interval for test WRMSLE by resampling the
held-out test samples. The seed-level lower and upper bounds are preserved in
`test_WRMSLE_CI95_low` and `test_WRMSLE_CI95_high`.

For each architecture × held-out state combination, the confidence bounds
reported in Table 2 are reproduced as:

    CI_low  = mean(test_WRMSLE_CI95_low across the three seeds)
    CI_high = mean(test_WRMSLE_CI95_high across the three seeds)

Accordingly, the sample standard deviation describes seed-to-seed variability
in model training under the fixed LOSO partition, whereas the reported
confidence bounds summarize bootstrap uncertainty within the fixed held-out
test domain and are aggregated across the three seed-level runs.

The reported confidence bounds are not Student-t confidence intervals across
the three seeds and must not be interpreted as population-level confidence
intervals for geographical domain generalization.

Direct numerical validation of all eight architecture × state combinations
showed agreement between the reproduced Table 2 values and the frozen
historical seed-level results to floating-point precision
(maximum absolute difference approximately 4.44e-16).

Status: **PASS**


\## Reproducibility interpretation



The historical experiments were originally executed under a GPU training

configuration that was not bitwise deterministic. Consequently, exact numerical

identity between a newly trained model and the historical run is not expected.



The public companion therefore distinguishes:



1\. exact protocol and split reconstruction;

2\. reproducible derivation of tables from frozen historical seed-level evidence;

3\. new model retraining, whose results may exhibit normal stochastic numerical

&#x20;  variation.



Historical results are preserved as evidence rather than silently replaced by

later workstation reruns.



\## Public/private boundary



This repository is a paper-specific reproducibility companion.



It does not contain the separate internal reconstruction, deterministic-audit,

large-scale XAI production, diagnostic, or release-freezing infrastructure used

during research verification.



The public package contains only the material required to document and

reproduce the scientific workflow associated with the manuscript.

