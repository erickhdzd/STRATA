# STRATA: An Observability-Aware Benchmark for Cross-Layer Attack Detection in Proof-of-Work Blockchains

STRATA is a research artifact for evaluating attack recognition, operational alarms, monitor localization and retrieval-based adaptation under limited observability. It extends the accepted ACDSA 2027 paper *Early Detection of Proof-of-Work Blockchain Attacks Using Temporal Deep Learning*. The associated journal manuscript describes the reference scientific protocol and results. Publication and archival DOI information are pending.

## Study design

The event-driven simulator includes natural forks, relay delays and ten attacks plus normal operation: DS (double spending), SM (selfish mining), STUB (stubborn mining), MAJ (majority), TW (time-warp), FAW (fork-after-withholding), ECL (eclipse), PART (routing partition), DELAY (block delay), and FLOOD (transaction flooding). Simulator validation includes analytical selfish-mining and double-spending checks. Adversarial-action annotations are used for evaluation, not as inputs.

Seven global telemetry views (42 features) and up to 16 monitors (nine features each) support General and Early classification. Early excludes explicit reorganization features; it does not guarantee detection before impact. STRATA combines graph attention, temporal Transformer, view gating and a monitor-localization head. STRATA+R adds nearest-neighbor incident retrieval, not generative RAG. Four classical and seven neural baselines provide comparisons (13 model variants including STRATA and STRATA+R).

Review uses 15 training seeds, six distribution shifts, two reduced-coverage sets, ablations, five leave-one-attack-out experiments and 300 normal-only trajectories. The 3,028 trajectory instances include reused trajectories in coverage experiments; they are not all independent. Thresholds allow at most 1% of normal validation endpoints to exceed the alarm threshold; alarms require two of the last three retained endpoints.

## Selected frozen results

| Model | Early macro-F1 | General macro-F1 |
|---|---:|---:|
| STRATA+R | 0.7646 | 0.7679 |
| STRATA | 0.7592 | 0.7621 |
| HGB-win | 0.7547 | 0.7581 |
| GCN-GRU | 0.7396 | 0.7466 |
| Transformer | 0.7385 | 0.7438 |

STRATA+R detects approximately 91.1% of attack trajectories, with a mean of seed-specific conditional median delays of 9.07 target intervals. Its gain over HGB-win is not conclusive under trajectory-level bootstrap uncertainty. Heavy-tailed propagation degrades reliability; retrieval and localization do not uniformly outperform statistical alternatives. These are benchmark findings, not guarantees of attack prevention.

The separate reduced chain-view detector evaluates public Bitcoin and Monero data. Bitcoin has 28 alarms among 560,232 scored blocks without independent normal/attack labels. The Monero retrospective orphan-assisted detector flags all ten documented intervals from one Qubic campaign; timestamp-only analysis flags two. Neither establishes online real-chain validation of full STRATA.

## Existing artifact: verify first

The public software repository does not contain all
experimental caches, trained checkpoints or empirical inputs.
The companion experimental artifact will be archived separately
on Zenodo.

Before full Review verification, restore the companion artifact,
recover the excluded empirical inputs from their pinned sources
and regenerate any required missing empirical scoring records.
See `REPRODUCIBILITY.md` for details.

The 88 successful reference checks refer to the complete
canonical artifact, not a bare GitHub checkout.

From the project root, with the existing `.venv` activated:

```bash
python -m pip check
ruff check .
python -W error -m unittest discover -s tests -v
python reproduce.py verify --profile review --verbose
```

The maintenance verification reported 38 unit tests passing and 88 reference checks passing, zero warnings and zero failures. Verification reads existing results; it is not independent retraining. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for fresh reproduction in a separate copy, exact empirical sources and environment distinctions.

## Layout

| Path | Role |
|---|---|
| `config.py`, `simulator.py`, `data.py` | Protocol, simulation, splits and windows |
| `models.py`, `neural.py`, `engine.py` | Baselines, neural models, evaluation |
| `rag.py`, `knowledge_base.json` | Retrieval and evidence cards |
| `realdata.py` | Separate empirical detector and imports |
| `report.py` | Tables and figures |
| `main.py`, `reproduce.py` | Execution and verification |
| `tests/`, `checks/` | Unit and reduced integration checks |
| `csv/`, `tables/`, `figures/` | Results and reports |
| `cache/` | Simulations, predictions and available trained artifacts; preserve |
| `data_real/`, `empirical_data_reference.json` | Pinned empirical sources and derived-file reference |
| `reproducibility_manifest_review.json` | Current Review reference |
| `historical/` | Earlier protocol, not the current scientific reference |

## Profiles

| Profile | Train / validation / test / each OOD per class | Normal-only | Seeds |
|---|---|---:|---:|
| smoke | 6 / 3 / 4 / 2 | 20 | 2 |
| fast | 32 / 10 / 16 / 8 | 100 | 5 |
| review | 64 / 16 / 32 / 12 | 300 | 15 |

Only Review supports the journal results. Smoke and fast are functional/reduced experiments, not substitutes. The historical Smoke manifest is retained in the private archival backup and is not part of this public Review distribution.

## Citation and license

Cite the journal manuscript and the accepted ACDSA 2027 precursor using their final bibliographic metadata when available. The official repository is https://github.com/erickhdzd/STRATA. See `CITATION.cff` for software citation metadata, `LICENSE` for the MIT software license and `LICENSING.md` for experimental artifact licensing and third-party conditions. Archival DOI information will be added when available.

## Archived experimental artifacts

The versioned experimental artifacts accompanying STRATA are publicly archived on Zenodo.

- Dataset version: 1.0.0
- Version DOI: [10.5281/zenodo.25466794](https://doi.org/10.5281/zenodo.25466794)
- Concept DOI: [10.5281/zenodo.25466793](https://doi.org/10.5281/zenodo.25466793)
- Publisher: Zenodo
- Author-owned artifacts: CC BY 4.0

Use the version-specific DOI when citing the experimental reference artifacts. Third-party materials retain their respective licenses. See LICENSING.md.
