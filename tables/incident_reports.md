# Example incident reports

Built from retrieved evidence only (symptoms of the incident and knowledge-base cards).

## Simulation 32: true class DS, top card DS

Cited cards that were actually retrieved: 100%

### Incident report: DS

**Observed symptoms**
- late_announcement (8.0 sd): blocks are first seen long after their header timestamp (withheld blocks)

**Most compatible attacks in the knowledge base**
1. Double spending (private-branch race) [DS], consensus layer - score 10.27; matched: late_announcement
2. Selfish mining (SM1) [SM], consensus layer - score 10.16; matched: late_announcement
3. Stubborn mining [STUB], consensus layer - score 9.95; matched: late_announcement

**Suggested response (Double spending (private-branch race))**
- Raise the number of confirmations required for large deposits.
- Flag transactions that were confirmed in the replaced branch and are missing or conflicting in the new one.
- Identify the miner of the releasing branch and compare its recent block share with its declared hash rate.

**Sources:** Rosenfeld, Analysis of Hashrate-Based Double Spending, 2014; Grunspan and Perez-Marco, Double Spend Races, IJTAF 2018; Gervais et al., On the Security and Performance of Proof of Work Blockchains, CCS 2016

## Simulation 64: true class SM, top card SM

Cited cards that were actually retrieved: 100%

### Incident report: SM

**Observed symptoms**
- late_announcement (8.0 sd): blocks are first seen long after their header timestamp (withheld blocks)
- stale_blocks (5.5 sd): more stale (orphaned) blocks than propagation delay explains
- long_miner_run (2.5 sd): one miner produces a long run of consecutive blocks

**Most compatible attacks in the knowledge base**
1. Selfish mining (SM1) [SM], consensus layer - score 16.42; matched: late_announcement, long_miner_run, stale_blocks
2. Double spending (private-branch race) [DS], consensus layer - score 16.22; matched: late_announcement, long_miner_run, stale_blocks
3. Stubborn mining [STUB], consensus layer - score 16.06; matched: late_announcement, long_miner_run, stale_blocks

**Suggested response (Selfish mining (SM1))**
- Test the run lengths of consecutive blocks per pool against its hash share.
- Compare first-seen times with header timestamps of the pool's blocks.
- Consider uniform tie-breaking or freshness-preferred fork choice.

**Sources:** Eyal and Sirer, Majority Is Not Enough, FC 2014; Sapirshtein et al., Optimal Selfish Mining Strategies in Bitcoin, FC 2016; Li, Campajola and Tessone, Statistical Detection of Selfish Mining, Sci. Rep. 2024; Bahrani and Weinberg, Undetectable Selfish Mining, EC 2024

## Simulation 96: true class STUB, top card SM

Cited cards that were actually retrieved: 100%

### Incident report: SM

**Observed symptoms**
- late_announcement (8.0 sd): blocks are first seen long after their header timestamp (withheld blocks)
- stale_blocks (5.8 sd): more stale (orphaned) blocks than propagation delay explains

**Most compatible attacks in the knowledge base**
1. Selfish mining (SM1) [SM], consensus layer - score 13.30; matched: late_announcement, stale_blocks
2. Double spending (private-branch race) [DS], consensus layer - score 13.03; matched: late_announcement, stale_blocks
3. Stubborn mining [STUB], consensus layer - score 13.02; matched: late_announcement, stale_blocks

**Suggested response (Selfish mining (SM1))**
- Test the run lengths of consecutive blocks per pool against its hash share.
- Compare first-seen times with header timestamps of the pool's blocks.
- Consider uniform tie-breaking or freshness-preferred fork choice.

**Sources:** Eyal and Sirer, Majority Is Not Enough, FC 2014; Sapirshtein et al., Optimal Selfish Mining Strategies in Bitcoin, FC 2016; Li, Campajola and Tessone, Statistical Detection of Selfish Mining, Sci. Rep. 2024; Bahrani and Weinberg, Undetectable Selfish Mining, EC 2024

## Simulation 128: true class MAJ, top card TW

Cited cards that were actually retrieved: 100%

### Incident report: TW

**Observed symptoms**
- unknown_miner (8.0 sd): recent blocks come from a miner that had no declared hash rate
- late_announcement (8.0 sd): blocks are first seen long after their header timestamp (withheld blocks)
- bursty_blocks (3.2 sd): several blocks are first seen almost at the same time
- long_miner_run (3.2 sd): one miner produces a long run of consecutive blocks
- stale_blocks (2.0 sd): more stale (orphaned) blocks than propagation delay explains

**Most compatible attacks in the knowledge base**
1. Time-warp / timestamp manipulation [TW], protocol layer - score 29.48; matched: bursty_blocks, late_announcement, long_miner_run, stale_blocks, unknown_miner
2. Majority (51%) attack [MAJ], consensus layer - score 28.52; matched: late_announcement, long_miner_run, stale_blocks, unknown_miner
3. Double spending (private-branch race) [DS], consensus layer - score 27.75; matched: bursty_blocks, late_announcement, long_miner_run, stale_blocks, unknown_miner

**Suggested response (Time-warp / timestamp manipulation)**
- Constrain the timestamp of the first block of a period relative to the last block of the previous one (BIP 54).
- Alert when median-time-past stops tracking wall-clock time.

**Sources:** Poinsot and Corallo, BIP 54: Consensus Cleanup; Yaish, Stern and Zohar, Uncle Maker, CCS 2023

## Simulation 160: true class TW, top card TW

Cited cards that were actually retrieved: 100%

### Incident report: TW

**Observed symptoms**
- long_miner_run (8.0 sd): one miner produces a long run of consecutive blocks
- unknown_miner (8.0 sd): recent blocks come from a miner that had no declared hash rate
- late_announcement (8.0 sd): blocks are first seen long after their header timestamp (withheld blocks)
- miner_concentration (6.2 sd): few miners produce most of the recent blocks
- stale_blocks (5.4 sd): more stale (orphaned) blocks than propagation delay explains
- fast_blocks (4.1 sd): blocks arrive faster than the target interval

**Most compatible attacks in the knowledge base**
1. Time-warp / timestamp manipulation [TW], protocol layer - score 61.06; matched: fast_blocks, frozen_clock, late_announcement, long_miner_run, stale_blocks, timestamp_disorder, unknown_miner
2. Majority (51%) attack [MAJ], consensus layer - score 51.36; matched: late_announcement, long_miner_run, miner_concentration, stale_blocks, unknown_miner
3. Selfish mining (SM1) [SM], consensus layer - score 33.96; matched: late_announcement, long_miner_run, miner_concentration, stale_blocks

**Suggested response (Time-warp / timestamp manipulation)**
- Constrain the timestamp of the first block of a period relative to the last block of the previous one (BIP 54).
- Alert when median-time-past stops tracking wall-clock time.

**Sources:** Poinsot and Corallo, BIP 54: Consensus Cleanup; Yaish, Stern and Zohar, Uncle Maker, CCS 2023

## Simulation 192: true class FAW, top card DELAY

Cited cards that were actually retrieved: 100%

### Incident report: UNKNOWN

No telemetry view deviates from normal operation.

**Most compatible attacks in the knowledge base**
1. Block-delay attack [DELAY], network layer - score 0.00; matched: none
2. Double spending (private-branch race) [DS], consensus layer - score 0.00; matched: none
3. Eclipse [ECL], network layer - score 0.00; matched: none

**Suggested response (Block-delay attack)**
- Measure per-peer block arrival lag against independent vantage points.
- Request blocks from several peers; shorten block-request timeouts.

**Sources:** Apostolaki, Zohar and Vanbever, S&P 2017; Gervais et al., Tampering with the Delivery of Blocks and Transactions in Bitcoin, CCS 2015

## Simulation 224: true class ECL, top card DELAY

Cited cards that were actually retrieved: 100%

### Incident report: DELAY

**Observed symptoms**
- views_diverge (3.8 sd): monitor views disagree: several tips, lower consensus ratio, height deficits

**Most compatible attacks in the knowledge base**
1. Block-delay attack [DELAY], network layer - score 5.10; matched: views_diverge
2. Routing partition (BGP hijack) [PART], network layer - score 4.82; matched: views_diverge
3. Eclipse [ECL], network layer - score 4.58; matched: views_diverge

**Suggested response (Block-delay attack)**
- Measure per-peer block arrival lag against independent vantage points.
- Request blocks from several peers; shorten block-request timeouts.

**Sources:** Apostolaki, Zohar and Vanbever, S&P 2017; Gervais et al., Tampering with the Delivery of Blocks and Transactions in Bitcoin, CCS 2015

## Simulation 256: true class PART, top card PART

Cited cards that were actually retrieved: 100%

### Incident report: PART

**Observed symptoms**
- views_diverge (7.2 sd): monitor views disagree: several tips, lower consensus ratio, height deficits
- split_views (3.3 sd): a sizeable second group of monitors follows another tip (bimodal views)

**Most compatible attacks in the knowledge base**
1. Routing partition (BGP hijack) [PART], network layer - score 18.42; matched: split_views, views_diverge
2. Block-delay attack [DELAY], network layer - score 16.15; matched: split_views, views_diverge
3. Eclipse [ECL], network layer - score 8.80; matched: views_diverge

**Suggested response (Routing partition (BGP hijack))**
- Correlate with BGP monitors for hijacked prefixes that host nodes or pools.
- Pause settlement until views converge; expect a deep reorganisation on the smaller side.

**Sources:** Apostolaki, Zohar and Vanbever, Hijacking Bitcoin: Routing Attacks on Cryptocurrencies, S&P 2017; Saad et al., Partitioning Attacks on Bitcoin, ICDCS 2019

## Simulation 288: true class DELAY, top card PART

Cited cards that were actually retrieved: 100%

### Incident report: PART

**Observed symptoms**
- stale_blocks (6.8 sd): more stale (orphaned) blocks than propagation delay explains
- views_diverge (3.6 sd): monitor views disagree: several tips, lower consensus ratio, height deficits
- split_views (3.4 sd): a sizeable second group of monitors follows another tip (bimodal views)

**Most compatible attacks in the knowledge base**
1. Routing partition (BGP hijack) [PART], network layer - score 17.11; matched: split_views, stale_blocks, views_diverge
2. Block-delay attack [DELAY], network layer - score 14.80; matched: split_views, stale_blocks, views_diverge
3. Eclipse [ECL], network layer - score 7.07; matched: stale_blocks, views_diverge

**Suggested response (Routing partition (BGP hijack))**
- Correlate with BGP monitors for hijacked prefixes that host nodes or pools.
- Pause settlement until views converge; expect a deep reorganisation on the smaller side.

**Sources:** Apostolaki, Zohar and Vanbever, Hijacking Bitcoin: Routing Attacks on Cryptocurrencies, S&P 2017; Saad et al., Partitioning Attacks on Bitcoin, ICDCS 2019

## Simulation 320: true class FLOOD, top card FLOOD

Cited cards that were actually retrieved: 100%

### Incident report: FLOOD

**Observed symptoms**
- tx_surge (4.9 sd): transactions arrive much faster than usual

**Most compatible attacks in the knowledge base**
1. Transaction flooding [FLOOD], protocol layer - score 13.53; matched: tx_surge
2. Block-delay attack [DELAY], network layer - score 0.00; matched: none
3. Double spending (private-branch race) [DS], consensus layer - score 0.00; matched: none

**Suggested response (Transaction flooding)**
- Raise the minimum relay fee and apply age- and size-based eviction.
- Rate-limit peers that announce bursts of low-fee transactions.

**Sources:** Saad et al., Mempool Optimization for Defending Against DDoS Attacks in PoW-based Blockchain Systems, ICBC 2019; Baqer et al., Stressing Out: Bitcoin Stress Testing, FC Workshops 2016
