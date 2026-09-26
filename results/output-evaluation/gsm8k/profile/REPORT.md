# GSM8K one-GPU serving profile

| w | M | MH mean seconds | p95 | Generated tokens | Peak allocated GB |
|---|---:|---:|---:|---:|---:|
| 0.25 | 1 | 17.466 | 26.113 | 248.7 | 41.12 |
| 0.25 | 3 | 20.245 | 29.543 | 746.0 | 41.24 |
| 0.25 | 9 | 22.534 | 33.331 | 2209.0 | 41.57 |
| 0.5 | 1 | 21.106 | 31.762 | 272.8 | 41.13 |
| 0.5 | 3 | 25.295 | 39.230 | 831.6 | 41.25 |
| 0.5 | 9 | 27.987 | 39.648 | 2442.0 | 41.61 |
| 0.75 | 1 | 21.452 | 30.344 | 305.0 | 41.13 |
| 0.75 | 3 | 25.105 | 37.117 | 898.4 | 41.25 |
| 0.75 | 9 | 28.903 | 46.370 | 2767.6 | 41.65 |

Full q/MH/SIR/vote timing is in cost-table.csv. Selection reuses the same generated pool; both component policies are included in generation timing. Prompt token counts are recorded separately. This serving batch configuration differs from certificate throughput batches.
