# PYRAMID
**PYthon Radiomics And Machine learnIng Data analysis**

[![tests](https://github.com/caos-lab-unifi/PYRAMID/actions/workflows/tests.yml/badge.svg)](https://github.com/caos-lab-unifi/PYRAMID/actions/workflows/tests.yml)
[![docs](https://readthedocs.org/projects/pyramid-caos/badge/?version=latest)](https://pyramid-caos.readthedocs.io)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

PYRAMID is a command-line toolkit for radiomics-based machine learning, covering the full path from a raw feature matrix to a validated predictive or prognostic model.

It works on quantitative imaging features extracted with [PyRadiomics](https://pyradiomics.readthedocs.io) and supports binary classification and survival analysis.

---

## Modules

All modules are run as `PYRAMID <MODULE> [options]` (module names are case-insensitive).

### Leakage-safe pipelines (recommended)

Every step that is fitted on data — transformation, class-imbalance correction, feature selection, model and hyperparameters — is refitted inside each fold of the inner cross-validation of the training data, never fitted once upfront. Candidates are ranked and selected on inner-CV scores only, and the held-out data are used once, for the final evaluation.

| Command | Task | Description |
|---------|------|-------------|
| **NESTOR** | Classification | Explores the full search space (transformations × class-imbalance samplers × feature-selection algorithms, optionally their consensus, × classifiers). Evaluation by nested cross-validation or on a fixed validation set. Reports four parallel selection criteria (top 1%, top 5%, top 10%, one-standard-error) computed from inner-CV scores only, with patient-level bootstrap 95% confidence intervals. |
| **PILOT** | Classification | Same design for one fully pre-specified pipeline (one transformation, one sampler, one feature-selection algorithm or a fixed consensus, one classifier); the inner CV only tunes its hyperparameters. |
| **NESTOR_SURV** | Survival | Explores transformations × feature selection (VIF, univariate Cox, Lasso / ElasticNet Cox) × survival models (CoxPH, RSF, GBS, CWGB, SSVM) on a fixed training / test split. Harrell's and Uno's c-index, time-dependent AUC, hazard ratios, optional clinical reference model and archetype risk groups. |
| **PILOT_SURV** | Survival | Same design for one fully pre-specified survival pipeline (one transformation, one feature-selection algorithm, one survival model); the inner CV only tunes its hyperparameters. |

### Standalone modules

Each stage is also available on its own, for exploration or to plug PYRAMID into an existing workflow:

| Command | Description |
|---------|-------------|
| **DaTrax** | Data transformation / scaling, with matched transformation of a validation set. |
| **SLIC** | Class-imbalance resampling (SMOTE, ADASYN, SMOTETomek, SMOTEENN, AllKNN, CNN, RENN). |
| **FS** | Feature-selection benchmark (13 algorithms, optionally their consensus) against 12 classifiers. |
| **HyPerTune** | Hyperparameter tuning of the classifiers for each feature subset written by FS. |
| **PREDICT** | Evaluation of the tuned models on an independent validation set. |
| **ENSEMBLE** | Ensemble of already-evaluated models by averaging their probabilities; reads the tables exported by NESTOR, PILOT and PREDICT. |

> **Note.** When the standalone modules are chained (e.g. FS → HyPerTune → PREDICT), each step is fitted on the whole training set and choices are made on its cross-validation results, so those scores are optimistic. For performance estimates intended to support a publication, use NESTOR / NESTOR_SURV (or PILOT / PILOT_SURV).

### Results explorer

**Results of the manuscript.** The results of the PYRAMID manuscript (NESTOR on 12 radiomics datasets, NESTOR_SURV on RADCURE) can be explored online, with no installation, at **[PYRAMID explorer](https://pyramid-explorer.streamlit.app/)**, or locally from the published bundle (`manuscript_bundle.tar.gz`, attached to the [v1.0.0 release](https://github.com/caos-lab-unifi/PYRAMID/releases/tag/v1.0.0)): download and unpack it, install the viewer extra and run `PYRAMID VIEWER -i manuscript_bundle`.

To explore your own NESTOR results:

| Command | Description |
|---------|-------------|
| **VIEWER** | Interactive browser explorer of NESTOR and NESTOR_SURV results (Streamlit): every pipeline and the selected models, filters by pipeline component, ROC / precision-recall curves, all test metrics, calibration, metrics versus threshold, confusion matrices, selected features. `--export` builds a shareable bundle of aggregate results (no predicted probabilities, no patient identifiers). Needs the optional extra: `pip install ".[viewer]"`. |

```bash
# one NESTOR output folder (a run with --validation)
PYRAMID VIEWER --export -i results/NESTOR --task dataset_A -j parameters.json -o explorer_bundle
PYRAMID VIEWER -i explorer_bundle
```

The explorer runs on the machine where the command is launched and opens at `http://localhost:8501` (change with `--port`). If PYRAMID runs on a remote server or HPC, forward the port through SSH from your own computer and open the same address in your browser:

```bash
# on your computer (keep this terminal open)
ssh -L 8501:localhost:8501 user@server
# on the server, in that session
PYRAMID VIEWER -i explorer_bundle --port 8501
# then open http://localhost:8501 in your browser
```

If the explorer runs on a compute node rather than on the login node, forward to that node instead: `ssh -L 8501:<node>:8501 user@login-node`.

For several datasets, `--battery` takes a tab-separated file that you write yourself, with the columns `task` (dataset name) and `outdir` (its NESTOR output folder), one row per dataset. A template is in [`examples/battery.example.tsv`](examples/battery.example.tsv): copy it and change names and paths.

```text
task	outdir
dataset_A	/path/to/results/NESTOR_dataset_A
dataset_B	/path/to/results/NESTOR_dataset_B
```

`-j` is the hyperparameter JSON used for the NESTOR runs (optional: it only adds the searched grids to the explorer).

A NESTOR_SURV output folder is added with `--add TASK=DIR` (also next to `--battery`); `--clinical-run TASK=DIR` adds the clinical reference model from a separate run of the same search. Its views show the C-index and time-dependent AUC of every pipeline and of the selected models, the comparison with the clinical model and the Kaplan-Meier curves of the risk groups (see the VIEWER page of the documentation).

---

## Installation

PYRAMID requires **Python 3.10**. Dependencies are pinned in `pyproject.toml` to the versions used for the published results.

```bash
conda create -y -n PYRAMID python=3.10
conda activate PYRAMID
git clone https://github.com/caos-lab-unifi/PYRAMID.git
cd PYRAMID
pip install .
```

To reproduce the reference environment exactly, transitive dependencies included:

```bash
pip install -r requirements-lock.txt
pip install --no-deps .
```

Verify the installation:

```bash
PYRAMID --help
PYRAMID NESTOR --help
```

Run the test suite (synthetic data, about five minutes; also run on GitHub at every push):

```bash
pip install -e ".[test]"
pytest
```

---

## Documentation

Full documentation is available at: [https://pyramid-caos.readthedocs.io](https://pyramid-caos.readthedocs.io)

## Reproducing the manuscript

The runs and scripts behind the results of the PYRAMID manuscript (exact parameters, order, and which script produces each figure and table) are described in [Reproducing the manuscript](https://pyramid-caos.readthedocs.io/en/latest/reproducing.html). The manuscript scripts are in `scripts/`.

---

## How to cite

If you use PYRAMID, please cite the repository (GitHub's *Cite this repository* button uses [CITATION.cff](CITATION.cff)): Romagnoli S. PYRAMID: PYthon Radiomics And Machine learnIng Data analysis, version 1.0.0. https://github.com/caos-lab-unifi/PYRAMID

---

## License

PYRAMID is released under the [MIT License](LICENSE). Its dependencies keep their own licenses (e.g. scikit-survival, GPL-3.0), installed separately.
