**Leave-one-attack-out with no incident of the held-out attack in memory (mean over seeds). Flagged = classified as any attack; novelty AUROC separates the unseen attack from normal windows with each retrieval memory; KB = attribution from the knowledge base alone.**

| Held-out attack | Flagged as an attack | Macro-F1, known classes | Novelty AUROC vs all windows | Novelty AUROC vs normal, embedding | Novelty AUROC vs normal, hybrid | Novelty AUROC vs normal, dual | KB Hit@1 | KB Hit@3 | KB MRR |
|---|---|---|---|---|---|---|---|---|---|
| ECL | 0.760 | 0.761 | 0.690 | 0.715 | 0.616 | 0.681 | 0.156 | 0.969 | 0.441 |
| FAW | 0.303 | 0.798 | 0.729 | 0.751 | 0.752 | 0.776 | 0.031 | 0.031 | 0.255 |
| FLOOD | 0.152 | 0.734 | 0.637 | 0.689 | 0.979 | 0.886 | 1.000 | 1.000 | 1.000 |
| STUB | 0.924 | 0.806 | 0.766 | 0.781 | 0.348 | 0.569 | 0.000 | 0.875 | 0.346 |
| TW | 0.968 | 0.728 | 0.848 | 0.875 | 0.544 | 0.769 | 0.844 | 1.000 | 0.917 |
