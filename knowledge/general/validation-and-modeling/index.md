<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Validation and modeling

- [Fit Preprocessing Inside Entity-Grouped and Time-Purged Splits to Eliminate Validation Leakage](leakage-free-split-first-validation-pipelines.md): Fitting scalers, imputers, target encoders, or feature selectors on the full dataset before splitting leaks validation labels and test distributions into training, manufacturing high validation accuracy even on pure random noise. Partitioning data first by causal entity groups or purged temporal horizons and fitting every learned transform strictly inside…
- [Common Random Numbers, Control Variates, and Tail-Aligned Metrics Cut Evaluation Variance Without Hiding P99 Regressions](paired-variance-reduction-and-tail-sensitive-metrics.md): Comparing system or model candidates on independent random request draws buries real 2% to 5% improvements beneath cross-input difficulty variance, while averaging ratios or ignoring P99 tail latency promotes batching tricks that degrade user-visible SLOs. Locking Common Random Numbers across paired evaluations, subtracting optimal zero-mean Control…
- [Strictly Proper Scoring Rules and Temperature Scaling Align Predicted Probabilities With Realized Frequencies](proper-scoring-rules-and-post-hoc-calibration.md): Thresholded accuracy and ROC-AUC ignore probability magnitude distortions, allowing overconfident neural networks or boosted trees to score high on ranking while bankrupting downstream expected-value routing, abstention, and speculative acceptance thresholds. Optimizing strictly proper scoring rules (Negative Log-Likelihood and Brier Score) and fitting…
