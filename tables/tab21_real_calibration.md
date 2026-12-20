**Real network measurements next to the simulator (public datasets).**

| Quantity | Real | Simulated | Unit | Source | Real observations | Note |
|---|---|---|---|---|---|---|
| stale blocks per block, last 100,000 heights | 0.001550 | 0.000962 | fraction | bitcoin-data/stale-blocks | 155 | crowd-sourced: a lower bound |
| arrival spread between observers, median | 0.269000 | 0.656806 | s | bitcoin-data/block-arrival-times | 541259 | both max-min; count-matched sampling, 1063 simulated blocks; geography unmatched |
| arrival spread between observers, 90th percentile | 12.256200 | 1.853308 | s | bitcoin-data/block-arrival-times | 541259 | as above |
| coefficient of variation of block intervals | 1.001090 | 1.000000 | ratio | bitcoin-data/block-arrival-times | 560193 | simulated value is the exponential ideal |
| orphan blocks per main-chain block during the Qubic campaign | 0.053738 |  | fraction | Qubic selfish-mining study | 55938 | attack period, not normal operation |
