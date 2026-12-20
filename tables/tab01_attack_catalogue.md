**Scenario classes and the layer each attack targets.**

| Class | Attack | Layer | Key reference |
|---|---|---|---|
| NORMAL | Normal operation | normal |  |
| DS | Double spending | consensus | Rosenfeld, Analysis of Hashrate-Based Double Spending, 2014 |
| SM | Selfish mining | consensus | Eyal and Sirer, Majority Is Not Enough, FC 2014 |
| STUB | Stubborn mining | consensus | Nayak et al., Stubborn Mining: Generalizing Selfish Mining and Combining with an Eclipse Attack, EuroS&P 2016 |
| MAJ | Majority (51%) attack | consensus | Gervais et al., CCS 2016 |
| TW | Time-warp / timestamp manipulation | protocol | Poinsot and Corallo, BIP 54: Consensus Cleanup |
| FAW | Fork-after-withholding | pool | Kwon et al., Be Selfish and Avoid Dilemmas: Fork After Withholding Attacks on Bitcoin, CCS 2017 |
| ECL | Eclipse | network | Heilman et al., Eclipse Attacks on Bitcoin's Peer-to-Peer Network, USENIX Security 2015 |
| PART | Routing partition (BGP hijack) | network | Apostolaki, Zohar and Vanbever, Hijacking Bitcoin: Routing Attacks on Cryptocurrencies, S&P 2017 |
| DELAY | Block-delay attack | network | Apostolaki, Zohar and Vanbever, S&P 2017 |
| FLOOD | Transaction flooding | protocol | Saad et al., Mempool Optimization for Defending Against DDoS Attacks in PoW-based Blockchain Systems, ICBC 2019 |
