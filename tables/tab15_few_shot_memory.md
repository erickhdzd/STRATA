**F1 on the unseen attack after adding labeled incidents to the retrieval memory, without retraining (mean over seeds). Embedding = learned representation; hybrid = embedding joined with raw window statistics; dual = both memories, votes averaged; statistics only = raw-window statistics.**

| Held-out attack | Memory | 0 incidents | 1 incident | 2 incidents | 5 incidents | 10 incidents |
|---|---|---|---|---|---|---|
| ECL | embedding | 0.000 | 0.009 | 0.043 | 0.150 | 0.347 |
| ECL | hybrid | 0.000 | 0.014 | 0.039 | 0.153 | 0.301 |
| ECL | dual | 0.000 | 0.009 | 0.020 | 0.130 | 0.287 |
| ECL | statistics only | 0.000 | 0.074 | 0.083 | 0.296 | 0.483 |
| FAW | embedding | 0.000 | 0.001 | 0.001 | 0.002 | 0.003 |
| FAW | hybrid | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 |
| FAW | dual | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 |
| FAW | statistics only | 0.000 | 0.000 | 0.000 | 0.000 | 0.003 |
| FLOOD | embedding | 0.000 | 0.000 | 0.000 | 0.001 | 0.034 |
| FLOOD | hybrid | 0.000 | 0.340 | 0.630 | 0.804 | 0.871 |
| FLOOD | dual | 0.000 | 0.001 | 0.008 | 0.028 | 0.084 |
| FLOOD | statistics only | 0.000 | 0.700 | 0.834 | 0.902 | 0.941 |
| STUB | embedding | 0.000 | 0.000 | 0.000 | 0.002 | 0.006 |
| STUB | hybrid | 0.000 | 0.001 | 0.001 | 0.003 | 0.007 |
| STUB | dual | 0.000 | 0.000 | 0.000 | 0.001 | 0.004 |
| STUB | statistics only | 0.000 | 0.001 | 0.009 | 0.023 | 0.056 |
| TW | embedding | 0.000 | 0.012 | 0.087 | 0.364 | 0.582 |
| TW | hybrid | 0.000 | 0.113 | 0.395 | 0.786 | 0.893 |
| TW | dual | 0.000 | 0.027 | 0.144 | 0.456 | 0.676 |
| TW | statistics only | 0.000 | 0.537 | 0.771 | 0.899 | 0.918 |
