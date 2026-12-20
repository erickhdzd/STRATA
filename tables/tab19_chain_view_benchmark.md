**Header-only detector on held-out simulated chains, by the features a real data file provides. Recall and FPR are block-level at the detector's alarm threshold.**

| Features | Chains | Blocks | Attack blocks | ROC-AUC | PR-AUC | Recall | FPR | Normal chains with an alarm |
|---|---|---|---|---|---|---|---|---|
| headers | held-out test | 36,587 | 14,056 | 0.918 | 0.921 | 0.736 | 0.008 | 0.031 |
| headers | out of distribution | 25,672 | 8,396 | 0.925 | 0.908 | 0.705 | 0.011 | 0.000 |
| headers, no difficulty | held-out test | 36,587 | 14,056 | 0.915 | 0.919 | 0.736 | 0.009 | 0.094 |
| headers, no difficulty | out of distribution | 25,672 | 8,396 | 0.919 | 0.905 | 0.709 | 0.012 | 0.042 |
| headers + arrival times | held-out test | 36,587 | 14,056 | 0.959 | 0.961 | 0.795 | 0.008 | 0.000 |
| headers + arrival times | out of distribution | 25,672 | 8,396 | 0.955 | 0.945 | 0.758 | 0.007 | 0.000 |
| headers + stale blocks | held-out test | 36,587 | 14,056 | 0.964 | 0.964 | 0.819 | 0.009 | 0.031 |
| headers + stale blocks | out of distribution | 25,672 | 8,396 | 0.969 | 0.961 | 0.804 | 0.007 | 0.000 |
| headers + stale blocks, no miner identity | held-out test | 36,587 | 14,056 | 0.954 | 0.955 | 0.811 | 0.015 | 0.062 |
| headers + stale blocks, no miner identity | out of distribution | 25,672 | 8,396 | 0.961 | 0.954 | 0.803 | 0.010 | 0.000 |
| headers, no difficulty, no miner identity | held-out test | 36,587 | 14,056 | 0.817 | 0.831 | 0.598 | 0.011 | 0.062 |
| headers, no difficulty, no miner identity | out of distribution | 25,672 | 8,396 | 0.801 | 0.776 | 0.514 | 0.008 | 0.042 |
| headers + stale blocks, no difficulty, no miner identity | held-out test | 36,587 | 14,056 | 0.953 | 0.954 | 0.803 | 0.011 | 0.031 |
| headers + stale blocks, no difficulty, no miner identity | out of distribution | 25,672 | 8,396 | 0.962 | 0.955 | 0.795 | 0.008 | 0.000 |
