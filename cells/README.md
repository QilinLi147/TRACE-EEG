# Aggregate tables

Names encode the direction of transfer. For example, `modma_to_mum20` trains on MODMA and tests M20. `mum20_month_to_modma` restricts M20 training to months with both classes. It shares all 53 test participants with `mum20_to_modma`. The two Mumtaz configurations are evaluated separately. The short name `gh` denotes Gülhane and `hull` denotes TRACE.

| Results | CSV inputs | Interpretation |
|---|---|---|
| Table 2 and S1–S4 | classification | Four transfers, each with TRACE, five recent methods, six connectivity models and twelve feature models |
| Table 3 and S8, Figure 3 | factorial, contrasts | Spectral adjustment, boundary adjustment and joint forecast flags in that order. Compare arms 101 and 111 for the restricted boundary plot. |
| Table 4 and S13, Figure S1 | attribution/counts, scores, differences | Native TRACE, SHAP and IG on the same score. The half run uses 512 SHAP permutations. |
| Table 4 and S14–S15 | selection/scores, direction, changes, profiles, paired, calibration | Counts, paired differences, changes and forecast errors for each method |
| Table 5 and S5–S6 | explanation_H, explanation_best | Joint Brier loss and summaries for 32 core and 24 additional probability rules |
| Table 6, Figures 6–7 and S2–S3 | identity, contrast, summary, relative_beta, coords, bins, density | Within-person similarity, channel power and binned beta contributions |
| Table S7, Figure 4 | gain, boundary, joint | Aggregate simulation means and Monte Carlo errors |
| Tables S9–S10, Figure S4 | comparedata, gh_neural, xai, xai_summary, classification | Combine the first two files for all Gülhane classifiers. Figure S4 plots false positives against true positives. |

Classification rates are fractions. Accuracy is (TP + TN) / N. Balanced accuracy averages the case and control recall rates. AUC measures ranking and cannot be recovered from a single confusion matrix. Channel power is expressed in percent and channel differences in percentage points. Missing interval fields on M22 reflect its single case.

## Counting recurring terms

Classification uses all eligible early recordings. Recurrence requires two later epochs, leaving 29 of the 31 M20 recordings and all 53 MODMA, 23 M22 and 47 Gülhane recordings. Each method considers 69 contributions per person. In `selection/scores.csv`, R counts terms keeping their sign and H counts those that also support the recorded class. A counts early terms supporting that class and L counts losses among them, so H = A − L. The columns ending in `_rate` divide counts by three times the number of participants.

Magnitude (`mag`) and forecast (`prob`) reserve a place for each sign when available. Fixed (`fixed`) ranks by forecast within the sign counts from magnitude. Direction (`decision` in `direction.csv`) gives an extra place to the predicted class and ranks by magnitude. The decomposition script reports both the change in early class support and the reduction in losses. In these tables forecast selection allocates two places to the predicted class in every row. Hence A equals the number of participants plus the number of correct decisions among those with later EEG. This identity depends on the observed allocation.
