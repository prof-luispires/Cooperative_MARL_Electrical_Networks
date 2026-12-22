# Cooperative MARL Electrical Networks

**Reproducibility package — V1.0a (22 December 2026)**

Luis Miguel Pires and Vitor Fialho

Companion source for "Cooperative Multi-Agent Reinforcement Learning for Adaptive Risk-Aware Monitoring of Electrical Distribution Networks: A Real-World Data-Driven Framework". This repository is a retrospective, capacity-constrained monitoring experiment based on E-REDES public electrical-quality and continuity records. It does not claim that the learned methods universally outperform deterministic alternatives, nor does it validate actual interventions in an electrical grid.

## Repository layout

| Directory | Contents |
|---|---|
| `framework/v08_transfer/` | Exact execution code for E1 (temporal), E2 (geographical) and E3 (cross-capacity transfer), plus previous development versions. |
| `framework/v08_robustness/` | Exact execution code for E4–E5 (missing-information robustness). |
| `framework/v09_e6/` | Exact execution code for E6 (common-order, matched-guard and validation occupation-calibrated controls). |
| `data/` | Rebuild script, source dataset filenames, hashes and source portal metadata. |
| `archives/` | Numerical job records, configuration, metrics, environment and GPU-probe outputs for 63,810 jobs and 191,430 partition records. |
| `results/` | Validation-selected means, paired tests, confidence intervals, effect sizes and other derived audit outputs. |
| `analysis/` | Independent audit and plot-generation scripts. |
| `figures/`, `tables/` | Publication figures, new E2/E6 table source and data used to produce them. |

Each experiment record ZIP preserves the individual numerical job JSONs and CSV outputs, including configuration and input hashes. Host hardware dumps and execution logs were excluded for public distribution. Consequently, the repackaged ZIP hashes differ from the original return archives; both hashes are recorded in `archives/manifest.json`. All simulation input hashes have been checked against the preserved source and reconstructed snapshot. The archived results are not trained-model checkpoints.

## 1. Reproduce the historical data integration

Install the analysis environment using Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-analysis.txt
```

Obtain the original three CSV exports from the [E-REDES Open Data Portal](https://e-redes.opendatasoft.com/explore/). See `data/source_manifest.json` for their exact filenames, source dataset links and SHA-256 digests. The original source CSVs and integrated historical snapshot are not bundled; the authors retain the original exports. The live portal may contain newer or revised exports. For exact reproduction, the bytes of the archived exports must be available; otherwise treat the result as a new snapshot.

```bash
python data/rebuild_integrated.py /path/to/original_exports --out framework/v09_e6/integrated.csv
cp framework/v09_e6/integrated.csv framework/v08_transfer/integrated.csv
cp framework/v09_e6/integrated.csv framework/v08_robustness/integrated.csv
```

The same command accepts a ZIP containing the original filenames. The script checks the size, T3 partition counts (986/707/544 campaigns; 119/24/23 positives), and exact SHA-256:
`08b12db71f4da157f06e63390b07b77db5fcabffc1f47b9066371ffa9fb9da5a`.
The original exports were verified to reconstruct this digest exactly using pandas 2.2.3. Never interpret a changed digest as evidence of exact replication.

## 2. Reproduce statistical evidence (no GPU required)

Once the snapshot has been reconstructed, run these commands from the repository root:

```bash
python analysis/analyze_temporal.py archives/E1_records.zip --out reproduced/E1
python analysis/analyze_geographic.py archives/E2_records.zip framework/v08_transfer --out reproduced/E2
python analysis/analyze_capacity.py archives/E3_records.zip framework/v08_transfer --e1 archives/E1_records.zip --out reproduced/E3
python analysis/analyze_robustness.py archives/E4_E5_records.zip framework/v08_robustness --e1 archives/E1_records.zip --out reproduced/E4_E5
python analysis/audit_e6.py archives/E6_records.zip framework/v09_e6 --out reproduced/E6
```

The E1 script recomputes validation selection and all 144 scenario-method means. The E2–E6 audit scripts verify the archived numerical records and execution input hashes, not independent GPU training. The E6 script also reproduces all ten statistical CSV exports; its audit report will record the repackaged archive digest rather than the original archive digest. Full precomputed outputs and audit readmes are under `results/`. To redraw the new publication figures and tables directly from precomputed outputs, no snapshot is required:

```bash
python analysis/extended_results.py --e2 results/E2 --e6 results/E6 --out reproduced
python figures/framework.py
```

Other plot scripts are provided in `analysis/`. These results are conditional on fixed retrospective cohorts; seeds do not represent independent field samples. The E6 paired CIs are marginal (not multiplicity-adjusted), and Holm-adjusted tests are reported separately.

## 3. Execute new simulations on Ubuntu

Run each experiment from its own framework directory. The supplied `run_ubuntu.sh` installs the environment and PyTorch in an isolated Python 3.12 environment. Internet access and compatible NVIDIA drivers are needed for GPU execution. Use the same version and flags when resuming.

```bash
# E1 — 15,120 jobs
cd framework/v08_transfer
WORKERS=20 bash run_ubuntu.sh --groups temporal --seeds 30 --epochs 10 --methods historical ddqn regional_capacity uniform_capacity adaptive_guard selective_capacity --capacities 8 16 32 64 128 256
# Rename RESULTS_FOR_ANALYSIS.zip before submitting a different group.
# E2 — 22,680 jobs
WORKERS=20 bash run_ubuntu.sh --groups geographic --seeds 30 --epochs 10 --methods historical ddqn regional_capacity uniform_capacity adaptive_guard selective_capacity --capacities 8 16
# E3 — 8,190 jobs
WORKERS=20 bash run_ubuntu.sh --groups capacity --seeds 30 --epochs 10 --methods historical ddqn regional_capacity uniform_capacity adaptive_guard selective_capacity --capacities 8 12 16 24 32 48 64 96 128 192 256 384 512
cd ../v08_robustness
# E4/E5 — 8,820 jobs
WORKERS=20 bash run_ubuntu.sh --groups robustness --seeds 30 --epochs 10 --methods historical ddqn regional_capacity uniform_capacity adaptive_guard selective_capacity --capacities 32 128
cd ../v09_e6
# E6 — smoke test (not scientific evidence)
WORKERS=20 bash run_ubuntu.sh --smoke
# E6 — 9,000 jobs (1,200 neural + 7,800 CPU references)
WORKERS=20 bash run_ubuntu.sh --capacities 32 128 --seeds 30 --epochs 10
```

The E6 archived execution used two RTX 5080 GPUs and 20 CPU threads. CPU-only runs are supported with `--cpu` but may take substantially longer. Hardware/platform differences may affect neural numerical determinism. The preserved launchers pin the original simulation dependencies; the analysis requirements reflect the environment used to independently audit the archived records.

## Main findings and limits

- Historical ranking provides a strong coverage benchmark across time periods and resource budgets.
- Selective coordination can outperform regional-only aggregation, but it does not consistently outperform uniform aggregation.
- E6: seven of eight guard-only coverage contrasts are significantly positive; seven of eight occupation contrasts are also significantly positive.
- E6: no learned policy demonstrates significantly greater coverage than its validation-occupation-calibrated references; ten of twenty coverage contrasts favor the references.
- Only four of twenty test occupation matches are within 5%; therefore the calibrated controls are not exact equal-resource comparisons.

## Citation and licensing

Project repository: https://github.com/prof-luispires/Cooperative_MARL_Electrical_Networks.git

Use `CITATION.cff` to cite the framework. A DOI has not been assigned in this package. The code license remains to be selected by the authors. Source data attribution and terms are in `data/source_metadata.md` and `LICENSE_NOTICE.md`.
## License

The source code of this framework is released under the MIT License.

Copyright (c) 2026 Luis Miguel Pires and Vitor Fialho.

The original electrical distribution network datasets are provided by E-REDES through its Open Data Portal and remain subject to their respective licensing terms.

Researchers using this framework are kindly requested to cite the associated scientific publication.
