# HH-RLHF one-GPU serving profile

| Helpful weight | M | MH mean seconds | p95 | Generated tokens | Peak allocated GB |
|---|---:|---:|---:|---:|---:|
| 0.25 | 1 | 20.923 | 36.072 | 299.1 | 41.23 |
| 0.25 | 3 | 23.197 | 38.354 | 907.1 | 41.56 |
| 0.25 | 9 | 24.540 | 39.552 | 2711.4 | 42.54 |
| 0.5 | 1 | 21.742 | 37.167 | 302.0 | 41.23 |
| 0.5 | 3 | 24.243 | 39.514 | 924.0 | 41.56 |
| 0.5 | 9 | 25.673 | 40.591 | 2757.4 | 42.54 |
| 0.75 | 1 | 23.483 | 40.622 | 312.7 | 41.23 |
| 0.75 | 3 | 25.937 | 42.966 | 942.7 | 41.56 |
| 0.75 | 9 | 28.187 | 43.979 | 2857.4 | 42.54 |

Full local/MH/SIR timing is in cost-table.csv. Selection reuses the same generated pool; both component policies are included in generation timing. Prompt token counts are recorded separately. This serving batch configuration differs from certificate throughput batches.
