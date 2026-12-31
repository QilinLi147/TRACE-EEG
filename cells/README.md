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

## Selection data

The five settings use 53 participants for each MODMA test, 29 for M20, 23 for M22 and 47 for Gülhane. Two of the 31 M20 recordings lack complete later epochs. The selection tables use three terms per participant.

In `selection/scores.csv`, `mag`, `fixed` and `prob` correspond to Magnitude, Fixed and Forecast in Table S14. The Direction comparator is stored in `selection/direction.csv`. Match rows across files by `scene` and `method`.
