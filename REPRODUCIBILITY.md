# STRATA reproducibility guide

## 1. Reference and maintenance environments

The frozen Review experiment used Linux x86-64 (Debian 13), Python 3.15.2, NVIDIA RTX 4060 Ti, PyTorch 2.15.0+cu132, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1 and scikit-learn 1.9.1. The main run took 11,390.46 s (approximately 3 h 10 min); final empirical/report stages were executed separately. Preserve the original environment and lock files in `csv/`.

The maintenance environment uses Python 3.15.3. Updated requirements declare torch 2.16.0 and pandas 3.1.2; the user reports successful tests after package updates. An earlier verification recorded scikit-learn 1.10.0 and torch 2.15.0+cu132. Exact versions/builds of the final maintenance test session must be recorded locally, not inferred from requirements. The maintenance requirements are not the original experimental lock. A successful verification does not establish identical retraining under updated libraries.

## 2. Verify existing results (no training)

Run from the project root, using the existing environment:

```bash
source .venv/bin/activate
python --version
python -m pip check
python -m pip freeze
python -c "import torch, pandas, sklearn; print(torch.__version__, torch.version.cuda, pandas.__version__, sklearn.__version__)"
ruff check .
python -W error -m unittest discover -s tests -v
python reproduce.py verify --profile review --verbose
```

On Windows activate `.venv\\Scripts\\Activate.ps1` in PowerShell. On macOS use the Linux activation command. The reference execution is Linux; full cross-platform equivalence has not been established.

Expected maintenance results: 38 unit tests, 88 verification checks, zero warnings and zero failures. The 88 checks cover 14 code/configuration entries, 12 simulation sets, 26 main aggregate metrics, five ablation metrics, six empirical files and 25 empirical result entries. Simulation checks use the driver's comparison rules (including rounded telemetry); results use default tolerances 0.005 classical, 0.03 neural and 0.02 empirical flagged share. The recorded aggregate classification differences were 0.0000 at displayed precision. These checks do not cover every output byte or constitute independent replication.

The December maintenance revision changed only the `report.py` hash in the Review manifest after report-equivalence checks. The original manifest, verification report and maintenance revision record are distributed in `provenance/manifest_revision/`. The historical Smoke manifest predates the final protocol and is retained in the private archival backup. It is not distributed as a Review reference.

## 3. Fresh reproduction in a separate working copy

Never run a new experiment in the only copy of the frozen artifact. Preserve `cache/`, `csv/`, `tables/`, `figures/`, `data_real/`, manifests and source code. Use a separate copy and retain the distributed Review manifest unchanged.

Inspect setup options first:

```bash
python reproduce.py setup --dry-run
python reproduce.py setup --help
```

For the original environment use Python 3.15.2 and the original recorded package versions, with the matching PyTorch CUDA build from the official installation instructions (https://pytorch.org/get-started/locally/). The setup driver may select its own torch build or relax unavailable pins; inspect its commands and actual installed versions. Do not assume the updated requirements recreate the original environment. On a new maintenance copy, use `python reproduce.py setup` after inspecting its plan, then `python reproduce.py check`. Do not install or upgrade packages in the frozen working copy merely to verify results.

## 4. Empirical sources

Review requires exactly these three Git repositories at the pinned commits:

| Source | Commit |
|---|---|
| https://github.com/shlee-lab/Qubic-selfish-mining-study | `33c7473e98f593273a0e5dba6086f26f9283bc6b` |
| https://github.com/bitcoin-data/block-arrival-times | `1bb1c1b750dcc4633a54f01cbaaed8d789c3f4c0` |
| https://github.com/bitcoin-data/stale-blocks | `2b71614e7c85129aee7f6acfc767985226b53895` |

In the separate reproduction copy:

```bash
python reproduce.py data --fetch
python reproduce.py data
```

The source directories must be clean and at the expected revisions. Do not add optional sources to Review. The six derived files are `btc_arrivals.csv`, `btc_arrivals.json`, `xmr_qubic2025.csv`, `xmr_qubic2025.json`, `calibration/btc_block_arrivals.csv` and `calibration/btc_stale_blocks.csv`, under `data_real/`. The final protocol checks existing files before import and all six after import against `empirical_data_reference.json`. A fresh copy may omit derived files before import. Byte mismatches (including library/platform serialization differences) must be investigated, not resolved by changing reference hashes. The reduced empirical detector is distinct from STRATA.

### Public distribution and empirical recovery

The GitHub repository excludes the original Monero/Qubic
dataset and individual source-derived scoring records.
The companion experimental archive also excludes these files.

Recover the required inputs from the original pinned sources
in a separate reproduction copy.

First restore the companion experimental archive into the
corresponding project directories. Then execute:

```bash
python reproduce.py data --profile review --fetch --dry-run
python reproduce.py data --profile review --fetch
python reproduce.py data --profile review
python reproduce.py run --profile review --stages real,report --device cpu
python reproduce.py verify --profile review --verbose
```

The real stage fits the reduced chain-view detector and
regenerates the empirical scoring records. It does not
request the main, ablation or zeroday training stages.

This recovery procedure must be evaluated against the
distributed reference manifest. Successful recovery from
a fresh public checkout has not yet been independently
established.

Do not redistribute the recovered Monero/Qubic inputs
or individual source-derived scoring records without
appropriate permission.

The public repository and companion archive alone are not
claimed to satisfy all 88 reference checks without recovery
of the missing empirical inputs and outputs.

The scientific reference hashes must remain unchanged.
If recovery produces different bytes or metrics, report
and investigate the discrepancy.

## 5. Execute the study only when independent reproduction is intended

```bash
python reproduce.py run --profile smoke --device cuda
python reproduce.py run --profile review --device cuda
python reproduce.py verify --profile review --verbose
```

Smoke is a functional check, not the final reference. Inspect its outputs before proceeding. Use a fresh copy without completed Review outputs when testing independent reproduction; the driver can reuse existing runs. CPU/MPS are alternative device options, not validated equivalents of the reference GPU. Review has 15 seeds: 11, 23, 42, 77, 101, 123, 256, 314, 512, 777, 1234, 2024, 2025, 2026, 2027. Data seed: 20261111. The 12 sets contain 704 train, 176 validation, 352 test, 792 across six OOD sets, 704 across two coverage sets and 300 normal-only instances (3,028 total, including reused coverage trajectories).

The full stages are validate, data, main, ablation, zeroday, real and report. Avoid `--force`, `freeze` and `all` in the canonical copy. In particular, never freeze a new reference before comparing against the distributed one. If only the empirical/report stages need independent examination, use a separate copy with preserved predictions:

```bash
python reproduce.py run --profile review --stages real,report --device cuda
```

This may refit the reduced chain detector and regenerate reports; it does not require training full STRATA again. Reports may replace existing tables and figures. Keep original outputs and compare them before accepting changes.

## 6. Interpret the outputs

`csv/` contains per-seed results, environment, timings and verification reports. `tables/` contains Markdown and LaTeX; `figures/` contains PNG and PDF. Manuscript table numbering differs from generated artifact names. Consult V7 for the final scientific interpretation, including trajectory-level uncertainty, heavy-tail stress, independent localization baseline, few-shot statistical retrieval and retrospective versus timestamp-only empirical analyses. The older results under `historical/` are not the final Review evidence.

## 7. Archive and provenance

Keep the original and amended manifests, empirical reference, source revisions, dependency locks, maintenance version snapshot, tests, code, data, predictions, available checkpoints, figures and tables. Preserve third-party licenses. Do not redistribute restricted data without permission. The public distribution is a curated subset of the complete private canonical backup. The official software repository is https://github.com/erickhdzd/STRATA. Record any later maintenance changes separately from the scientific reference.

## Archived experimental artifacts

The versioned experimental artifacts accompanying STRATA are publicly archived on Zenodo.

- Dataset version: 1.0.0
- Version DOI: [10.5281/zenodo.25466794](https://doi.org/10.5281/zenodo.25466794)
- Concept DOI: [10.5281/zenodo.25466793](https://doi.org/10.5281/zenodo.25466793)
- Publisher: Zenodo
- Author-owned artifacts: CC BY 4.0

Use the version-specific DOI when citing the experimental reference artifacts. Third-party materials retain their respective licenses. See LICENSING.md.
