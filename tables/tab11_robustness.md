**Macro-F1 under distribution shift and with fewer monitors (early task, mean over seeds). Attack = unseen attack strength or policy; Network = stressed network; Combined = both shifts together; Stealth = stealthier adversary; Profile = unseen chain profile (Dogecoin); Heavy-tail = propagation stress, not fitted to empirical tails; the last columns reduce coverage.**

| Model | Test | Attack | Network | Combined | Stealth | Profile | Heavy-tail | 8 monitors | 4 monitors |
|---|---|---|---|---|---|---|---|---|---|
| LR | 0.573 | 0.448 | 0.536 | 0.441 | 0.439 | 0.590 | 0.493 | 0.537 | 0.503 |
| RF | 0.681 | 0.521 | 0.653 | 0.508 | 0.610 | 0.682 | 0.568 | 0.642 | 0.586 |
| HGB | 0.682 | 0.527 | 0.646 | 0.508 | 0.583 | 0.676 | 0.573 | 0.636 | 0.585 |
| HGB-win | 0.755 | 0.585 | 0.709 | 0.573 | 0.666 | 0.745 | 0.596 | 0.716 | 0.658 |
| MLP | 0.665 | 0.518 | 0.641 | 0.509 | 0.532 | 0.666 | 0.554 | 0.628 | 0.576 |
| CNN1D | 0.727 | 0.560 | 0.667 | 0.540 | 0.591 | 0.737 | 0.527 | 0.688 | 0.636 |
| LSTM | 0.714 | 0.530 | 0.652 | 0.507 | 0.576 | 0.722 | 0.514 | 0.674 | 0.628 |
| GRU | 0.732 | 0.557 | 0.672 | 0.527 | 0.602 | 0.739 | 0.519 | 0.693 | 0.641 |
| CNN-LSTM | 0.718 | 0.537 | 0.662 | 0.528 | 0.591 | 0.723 | 0.514 | 0.681 | 0.633 |
| Transformer | 0.738 | 0.576 | 0.695 | 0.543 | 0.583 | 0.745 | 0.578 | 0.694 | 0.641 |
| GCN-GRU | 0.740 | 0.569 | 0.702 | 0.524 | 0.614 | 0.755 | 0.547 | 0.700 | 0.643 |
| STRATA | 0.759 | 0.627 | 0.709 | 0.568 | 0.646 | 0.761 | 0.564 | 0.710 | 0.647 |
| STRATA+R | 0.765 | 0.631 | 0.720 | 0.572 | 0.649 | 0.767 | 0.565 | 0.716 | 0.653 |
