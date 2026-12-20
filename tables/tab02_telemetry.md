**Telemetry variables by view and task.**

| Feature | View | Scope | Early task |
|---|---|---|---|
| hdef_mean | chain | global | yes |
| hdef_max | chain | global | yes |
| hdef_std | chain | global | yes |
| unique_tips | chain | global | yes |
| consensus_ratio | chain | global | yes |
| second_share | chain | global | yes |
| tip_age | timing | global | yes |
| blocks_new | timing | global | yes |
| interval_last | timing | global | yes |
| interval_mean | timing | global | yes |
| interval_std | timing | global | yes |
| interval_min | timing | global | yes |
| rate_ratio | timing | global | yes |
| burst_frac | timing | global | yes |
| miner_unique | mining | global | yes |
| miner_top | mining | global | yes |
| miner_hhi | mining | global | yes |
| miner_run | mining | global | yes |
| luck_min | mining | global | yes |
| luck_max | mining | global | yes |
| new_miner_share | mining | global | yes |
| tip_changed | transition | global | yes |
| stale_new | transition | global | yes |
| stale_rate | transition | global | yes |
| reorg_frac | transition | global | no |
| reorg_depth_max | transition | global | no |
| reorg_depth_mean | transition | global | no |
| blocks_removed | transition | global | no |
| reorg_recent | transition | global | no |
| ts_lag_mean | timestamp | global | yes |
| ts_lag_max | timestamp | global | yes |
| ts_lag_min | timestamp | global | yes |
| ts_disorder | timestamp | global | yes |
| mtp_gap | timestamp | global | yes |
| diff_change | difficulty | global | yes |
| hashrate_est | difficulty | global | yes |
| mp_backlog | mempool | global | yes |
| mp_lowfee | mempool | global | yes |
| mp_fee | mempool | global | yes |
| mp_fullness | mempool | global | yes |
| mp_txrate | mempool | global | yes |
| mp_delay | mempool | global | yes |
| n_hdef | node | per monitor | yes |
| n_tip_age | node | per monitor | yes |
| n_on_modal | node | per monitor | yes |
| n_tip_changed | node | per monitor | yes |
| n_recv_lag | node | per monitor | yes |
| n_stale_seen | node | per monitor | yes |
| n_reorg_depth | node | per monitor | no |
| n_is_miner | node | per monitor | yes |
| n_degree | node | per monitor | yes |
