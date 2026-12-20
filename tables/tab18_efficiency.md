**Model size, training time per seed and inference cost (early task, mean over seeds) on the machine of the run. Classical models train on the CPU; parameters are listed for the neural models only. STRATA+R shares the STRATA network and adds the retrieval memory.**

| Model | Macro-F1 | Train (s/seed) | Parameters | Inference (ms / 1k windows) |
|---|---|---|---|---|
| LR | 0.573 | 11.07 |  | 0.53 |
| RF | 0.681 | 0.86 |  | 3.77 |
| HGB | 0.682 | 5.14 |  | 5.52 |
| HGB-win | 0.755 | 21.31 |  | 11.03 |
| MLP | 0.665 | 0.79 | 13,835 | 0.32 |
| CNN1D | 0.727 | 0.96 | 28,491 | 0.53 |
| LSTM | 0.714 | 5.51 | 226,571 | 5.54 |
| GRU | 0.732 | 4.66 | 172,171 | 3.89 |
| CNN-LSTM | 0.718 | 6.48 | 247,563 | 5.77 |
| Transformer | 0.738 | 4.28 | 70,219 | 3.66 |
| GCN-GRU | 0.740 | 6.06 | 86,731 | 7.11 |
| STRATA | 0.759 | 53.13 | 129,351 | 40.88 |
| STRATA+R | 0.765 | 53.13 | 129,351 | 44.62 |
