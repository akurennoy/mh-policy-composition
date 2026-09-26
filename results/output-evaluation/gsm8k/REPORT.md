# GSM8K output-level replay

Complete replay: 538,152 responses, 1,319 prompts, 7,914 checksum-verified files.

SIR metrics integrate selection probabilities exactly. MH uses saved fresh-proposal uniforms. Voting uses parsed answers, with deterministic ties and all-invalid fallback. All response costs include discarded proposals. Intervals resample whole prompts and are descriptive pointwise intervals, not certificate bounds.

| w | Method | M | Accuracy | Selected tokens | Generated tokens |
|---|---|---:|---:|---:|---:|
| 0.25 | q | 1 | 0.8850 | 259.6 | 259.6 |
| 0.25 | mh | 1 | 0.8850 | 259.6 | 259.6 |
| 0.25 | sir | 1 | 0.8850 | 259.6 | 259.6 |
| 0.25 | vote | 1 | 0.8850 | 259.6 | 259.6 |
| 0.25 | mh | 3 | 0.8926 | 248.4 | 779.8 |
| 0.25 | sir | 3 | 0.8930 | 249.0 | 779.8 |
| 0.25 | vote | 3 | 0.9014 | 257.5 | 779.8 |
| 0.25 | mh | 9 | 0.8945 | 244.6 | 2339.6 |
| 0.25 | sir | 9 | 0.8958 | 245.1 | 2339.6 |
| 0.25 | vote | 9 | 0.9084 | 256.5 | 2339.6 |
| 0.25 | mh | 17 | 0.8968 | 243.6 | 4422.8 |
| 0.25 | sir | 17 | 0.8964 | 244.1 | 4422.8 |
| 0.25 | vote | 17 | 0.9124 | 255.7 | 4422.8 |
| 0.5 | q | 1 | 0.8888 | 291.6 | 291.6 |
| 0.5 | mh | 1 | 0.8888 | 291.6 | 291.6 |
| 0.5 | sir | 1 | 0.8888 | 291.6 | 291.6 |
| 0.5 | vote | 1 | 0.8888 | 291.6 | 291.6 |
| 0.5 | mh | 3 | 0.9009 | 272.3 | 874.0 |
| 0.5 | sir | 3 | 0.9003 | 272.8 | 874.0 |
| 0.5 | vote | 3 | 0.9037 | 288.5 | 874.0 |
| 0.5 | mh | 9 | 0.9009 | 265.4 | 2624.2 |
| 0.5 | sir | 9 | 0.9018 | 266.1 | 2624.2 |
| 0.5 | vote | 9 | 0.9104 | 287.4 | 2624.2 |
| 0.5 | mh | 17 | 0.9015 | 263.5 | 4955.8 |
| 0.5 | sir | 17 | 0.9017 | 263.9 | 4955.8 |
| 0.5 | vote | 17 | 0.9131 | 286.6 | 4955.8 |
| 0.75 | q | 1 | 0.8916 | 330.1 | 330.1 |
| 0.75 | mh | 1 | 0.8916 | 330.1 | 330.1 |
| 0.75 | sir | 1 | 0.8916 | 330.1 | 330.1 |
| 0.75 | vote | 1 | 0.8916 | 330.1 | 330.1 |
| 0.75 | mh | 3 | 0.9016 | 304.3 | 992.3 |
| 0.75 | sir | 3 | 0.9011 | 305.1 | 992.3 |
| 0.75 | vote | 3 | 0.9058 | 325.3 | 992.3 |
| 0.75 | mh | 9 | 0.9047 | 292.3 | 2976.6 |
| 0.75 | sir | 9 | 0.9035 | 293.6 | 2976.6 |
| 0.75 | vote | 9 | 0.9122 | 323.9 | 2976.6 |
| 0.75 | mh | 17 | 0.9029 | 288.4 | 5619.2 |
| 0.75 | sir | 17 | 0.9042 | 289.5 | 5619.2 |
| 0.75 | vote | 17 | 0.9148 | 323.9 | 5619.2 |

Full budget and paired-interval tables: task-metrics.csv and paired-differences.csv.
Selected log rho is not KL or consensus-objective improvement. No improved-frontier claim is made; only three fixed local decoder weights were tested.
Local raw artifacts were verified. External raw artifact publication/retrieval is not yet verified.
