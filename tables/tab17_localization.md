**Localization of the affected monitors in eclipse, partition and delay windows: share of windows whose top-ranked monitor is affected (Hit@1) and average precision over monitors (AP). Heuristic = monitors ranked by height lag; STRATA = per-monitor head, mean over seeds; HGB = independent supervised localizer. Conditional on coverage.**

| Test set | Heuristic Hit@1 | Heuristic AP | STRATA Hit@1 | STRATA AP | HGB Hit@1 | HGB AP |
|---|---|---|---|---|---|---|
| In-distribution test | 0.842 | 0.822 | 0.961 | 0.968 | 0.964 | 0.969 |
| Unseen attack strength or policy | 0.799 | 0.740 | 0.905 | 0.914 | 0.928 | 0.928 |
| Stressed network | 0.834 | 0.845 | 0.939 | 0.950 | 0.928 | 0.945 |
| Unseen attack on a stressed network | 0.742 | 0.727 | 0.865 | 0.889 | 0.894 | 0.913 |
| Stealthier adversary | 0.721 | 0.671 | 0.955 | 0.947 | 0.958 | 0.943 |
| Unseen chain profile (Dogecoin) | 0.913 | 0.854 | 0.983 | 0.985 | 0.971 | 0.979 |
| ood_tail | 0.801 | 0.795 | 0.951 | 0.957 | 0.913 | 0.944 |
| 8 of 16 monitors | 0.770 | 0.793 | 0.944 | 0.961 | 0.945 | 0.963 |
| 4 of 16 monitors | 0.743 | 0.807 | 0.907 | 0.945 | 0.920 | 0.951 |
