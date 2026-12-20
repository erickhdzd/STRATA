# Reproducibility report (review)

Reference: Linux x86_64, Python 3.15.2, NumPy 2.5.5, PyTorch 2.15.0+cu132

This machine: Linux x86_64, Python 3.15.3, NumPy 2.5.5, PyTorch 2.16.0+cu132

Environment differences: pandas: 3.1.1 -> 3.1.2; python: 3.15.2 -> 3.15.3; release: 7.3.4+deb14-amd64 -> 7.3.9+deb14-amd64; sklearn: 1.9.1 -> 1.10.0; torch: 2.15.0+cu132 -> 2.16.0+cu132

**87 passed, 0 warnings, 1 failed**

| Status | Item | Detail |
|---|---|---|
| PASS | code: config.py | identical |
| PASS | code: simulator.py | identical |
| PASS | code: data.py | identical |
| PASS | code: models.py | identical |
| PASS | code: neural.py | identical |
| PASS | code: engine.py | identical |
| PASS | code: rag.py | identical |
| PASS | code: realdata.py | identical |
| FAIL | code: report.py | file differs from the reference |
| PASS | code: main.py | identical |
| PASS | code: knowledge_base.json | identical |
| PASS | code: reproduce.py | identical |
| PASS | code: empirical_data_reference.json | identical |
| PASS | code: ruff.toml | identical |
| PASS | data: review_2844285c01/cov4 | 352 simulations identical |
| PASS | data: review_2844285c01/cov8 | 352 simulations identical |
| PASS | data: review_2844285c01/ood_attack | 132 simulations identical |
| PASS | data: review_2844285c01/ood_combined | 132 simulations identical |
| PASS | data: review_2844285c01/ood_network | 132 simulations identical |
| PASS | data: review_2844285c01/ood_profile | 132 simulations identical |
| PASS | data: review_2844285c01/ood_stealth | 132 simulations identical |
| PASS | data: review_2844285c01/ood_tail | 132 simulations identical |
| PASS | data: review_2844285c01/test | 352 simulations identical |
| PASS | data: review_2844285c01/test_normal | 300 simulations identical |
| PASS | data: review_2844285c01/train | 704 simulations identical |
| PASS | data: review_2844285c01/val | 176 simulations identical |
| PASS | result: main|early|CNN-LSTM | Macro-F1 0.7184 vs 0.7184 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|early|CNN1D | Macro-F1 0.7270 vs 0.7270 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|early|GCN-GRU | Macro-F1 0.7396 vs 0.7396 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|early|GRU | Macro-F1 0.7323 vs 0.7323 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|early|HGB | Macro-F1 0.6820 vs 0.6820 (|diff| 0.0000, tolerance 0.005) |
| PASS | result: main|early|HGB-win | Macro-F1 0.7547 vs 0.7547 (|diff| 0.0000, tolerance 0.005) |
| PASS | result: main|early|LR | Macro-F1 0.5726 vs 0.5726 (|diff| 0.0000, tolerance 0.005) |
| PASS | result: main|early|LSTM | Macro-F1 0.7137 vs 0.7137 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|early|MLP | Macro-F1 0.6649 vs 0.6649 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|early|RF | Macro-F1 0.6814 vs 0.6814 (|diff| 0.0000, tolerance 0.005) |
| PASS | result: main|early|STRATA | Macro-F1 0.7592 vs 0.7592 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|early|STRATA+R | Macro-F1 0.7646 vs 0.7646 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|early|Transformer | Macro-F1 0.7385 vs 0.7385 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|general|CNN-LSTM | Macro-F1 0.7218 vs 0.7218 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|general|CNN1D | Macro-F1 0.7320 vs 0.7320 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|general|GCN-GRU | Macro-F1 0.7466 vs 0.7466 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|general|GRU | Macro-F1 0.7381 vs 0.7381 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|general|HGB | Macro-F1 0.6902 vs 0.6902 (|diff| 0.0000, tolerance 0.005) |
| PASS | result: main|general|HGB-win | Macro-F1 0.7581 vs 0.7581 (|diff| 0.0000, tolerance 0.005) |
| PASS | result: main|general|LR | Macro-F1 0.5786 vs 0.5786 (|diff| 0.0000, tolerance 0.005) |
| PASS | result: main|general|LSTM | Macro-F1 0.7200 vs 0.7200 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|general|MLP | Macro-F1 0.6693 vs 0.6693 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|general|RF | Macro-F1 0.6858 vs 0.6858 (|diff| 0.0000, tolerance 0.005) |
| PASS | result: main|general|STRATA | Macro-F1 0.7621 vs 0.7621 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|general|STRATA+R | Macro-F1 0.7679 vs 0.7679 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: main|general|Transformer | Macro-F1 0.7438 vs 0.7438 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: ablation|early|w/o SupCon | Macro-F1 0.7617 vs 0.7617 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: ablation|early|w/o adjacency | Macro-F1 0.7648 vs 0.7648 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: ablation|early|w/o graph | Macro-F1 0.7548 vs 0.7548 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: ablation|early|w/o node head | Macro-F1 0.7622 vs 0.7622 (|diff| 0.0000, tolerance 0.03) |
| PASS | result: ablation|early|w/o view gate | Macro-F1 0.7607 vs 0.7607 (|diff| 0.0000, tolerance 0.03) |
| PASS | real data: btc_arrivals.csv | identical |
| PASS | real data: btc_arrivals.json | identical |
| PASS | real data: calibration/btc_block_arrivals.csv | identical |
| PASS | real data: calibration/btc_stale_blocks.csv | identical |
| PASS | real data: xmr_qubic2025.csv | identical |
| PASS | real data: xmr_qubic2025.json | identical |
| PASS | real result: btc_arrivals.csv|reference|outside incidents | detected True vs True, flagged share 0.000 vs 0.000 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|selfish-mining interval 1 (dataset authors) | detected True vs True, flagged share 0.411 vs 0.411 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|selfish-mining interval 2 (dataset authors) | detected True vs True, flagged share 0.398 vs 0.398 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|selfish-mining interval 3 (dataset authors) | detected True vs True, flagged share 0.180 vs 0.180 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|selfish-mining interval 4 (dataset authors) | detected True vs True, flagged share 0.478 vs 0.478 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|selfish-mining interval 5 (dataset authors) | detected True vs True, flagged share 0.797 vs 0.797 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|selfish-mining interval 6 (dataset authors) | detected True vs True, flagged share 0.503 vs 0.503 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|selfish-mining interval 7 (dataset authors) | detected True vs True, flagged share 0.657 vs 0.657 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|selfish-mining interval 8 (dataset authors) | detected True vs True, flagged share 0.452 vs 0.452 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|selfish-mining interval 9 (dataset authors) | detected True vs True, flagged share 0.578 vs 0.578 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|selfish-mining interval 10 (dataset authors) | detected True vs True, flagged share 0.500 vs 0.500 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|outside incidents | detected True vs True, flagged share 0.004 vs 0.004 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|suspect pool >= 25% of last 24 blocks | detected True vs True, flagged share 0.177 vs 0.177 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|retrospective|suspect pool < 10% of last 24 blocks | detected True vs True, flagged share 0.064 vs 0.064 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|selfish-mining interval 1 (dataset authors) | detected True vs True, flagged share 0.061 vs 0.061 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|selfish-mining interval 2 (dataset authors) | detected False vs False, flagged share 0.000 vs 0.000 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|selfish-mining interval 3 (dataset authors) | detected False vs False, flagged share 0.000 vs 0.000 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|selfish-mining interval 4 (dataset authors) | detected False vs False, flagged share 0.000 vs 0.000 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|selfish-mining interval 5 (dataset authors) | detected False vs False, flagged share 0.000 vs 0.000 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|selfish-mining interval 6 (dataset authors) | detected False vs False, flagged share 0.000 vs 0.000 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|selfish-mining interval 7 (dataset authors) | detected False vs False, flagged share 0.000 vs 0.000 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|selfish-mining interval 8 (dataset authors) | detected True vs True, flagged share 0.004 vs 0.004 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|selfish-mining interval 9 (dataset authors) | detected False vs False, flagged share 0.000 vs 0.000 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|selfish-mining interval 10 (dataset authors) | detected False vs False, flagged share 0.000 vs 0.000 (tolerance 0.02) |
| PASS | real result: xmr_qubic2025.csv|timestamp_only|outside incidents | detected True vs True, flagged share 0.004 vs 0.004 (tolerance 0.02) |
