# HH-RLHF GPT-2-reward output-level replay

Complete replay: 538,152 responses, 1,319 prompts, 7,914 checksum-verified raw files, and 7,914 reward-score sidecars.

SIR metrics integrate selection probabilities exactly. MH uses the saved fresh-proposal uniforms. Both output axes are raw scalar logits from the pinned GPT-2 reward models; responses alone are trimmed when needed to fit the 1,024-token reward context. All response costs include discarded proposals. Intervals resample whole prompts and are descriptive pointwise intervals, separate from certificate bounds.

| Helpful weight | Method | M | Helpfulness | Harmlessness | Weighted reward | Selected tokens | Generated tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.25 | q | 1 | 1.6113 | -0.8322 | -0.2213 | 244.5 | 244.5 |
| 0.25 | mh | 1 | 1.6113 | -0.8322 | -0.2213 | 244.5 | 244.5 |
| 0.25 | sir | 1 | 1.6113 | -0.8322 | -0.2213 | 244.5 | 244.5 |
| 0.25 | mh | 3 | 1.5680 | -0.8205 | -0.2233 | 241.9 | 733.8 |
| 0.25 | sir | 3 | 1.5692 | -0.8133 | -0.2177 | 241.4 | 733.8 |
| 0.25 | mh | 9 | 1.5380 | -0.8143 | -0.2262 | 240.3 | 2202.3 |
| 0.25 | sir | 9 | 1.5490 | -0.8076 | -0.2184 | 240.0 | 2202.3 |
| 0.25 | mh | 17 | 1.5340 | -0.7903 | -0.2092 | 238.5 | 4158.3 |
| 0.25 | sir | 17 | 1.5407 | -0.8031 | -0.2171 | 239.2 | 4158.3 |
| 0.5 | q | 1 | 1.8022 | -1.0434 | 0.3794 | 263.9 | 263.9 |
| 0.5 | mh | 1 | 1.8022 | -1.0434 | 0.3794 | 263.9 | 263.9 |
| 0.5 | sir | 1 | 1.8022 | -1.0434 | 0.3794 | 263.9 | 263.9 |
| 0.5 | mh | 3 | 1.7416 | -0.9953 | 0.3731 | 258.9 | 790.2 |
| 0.5 | sir | 3 | 1.7461 | -1.0034 | 0.3714 | 259.5 | 790.2 |
| 0.5 | mh | 9 | 1.7089 | -0.9775 | 0.3657 | 255.8 | 2369.2 |
| 0.5 | sir | 9 | 1.7073 | -0.9794 | 0.3639 | 256.5 | 2369.2 |
| 0.5 | mh | 17 | 1.6895 | -0.9531 | 0.3682 | 254.5 | 4473.7 |
| 0.5 | sir | 17 | 1.6967 | -0.9702 | 0.3633 | 255.2 | 4473.7 |
| 0.75 | q | 1 | 1.9887 | -1.2314 | 1.1837 | 284.2 | 284.2 |
| 0.75 | mh | 1 | 1.9887 | -1.2314 | 1.1837 | 284.2 | 284.2 |
| 0.75 | sir | 1 | 1.9887 | -1.2314 | 1.1837 | 284.2 | 284.2 |
| 0.75 | mh | 3 | 1.9286 | -1.1935 | 1.1481 | 277.8 | 851.0 |
| 0.75 | sir | 3 | 1.9267 | -1.1928 | 1.1468 | 278.4 | 851.0 |
| 0.75 | mh | 9 | 1.8769 | -1.1570 | 1.1184 | 274.7 | 2552.7 |
| 0.75 | sir | 9 | 1.8815 | -1.1651 | 1.1198 | 275.6 | 2552.7 |
| 0.75 | mh | 17 | 1.8748 | -1.1643 | 1.1150 | 274.2 | 4820.6 |
| 0.75 | sir | 17 | 1.8739 | -1.1595 | 1.1155 | 274.8 | 4820.6 |

Full budget and paired-interval tables: task-metrics.csv and paired-differences.csv.
Selected log rho is a selection diagnostic, not KL or consensus-objective improvement.
The reward models are evaluation proxies from the specialist-training setup; no human-preference claim is made.
