.. _viewer:

VIEWER — Interactive Results Explorer
=====================================

**VIEWER** opens the results of NESTOR and NESTOR_SURV in the browser: for every dataset, the performance of every pipeline of the search space and of the models NESTOR selected, with filters by pipeline component, ROC and precision-recall curves, all the test metrics, calibration, metrics versus the classification threshold, confusion matrices, selected features and the hyperparameter grids searched; for time-to-event tasks (NESTOR_SURV), the C-index and time-dependent AUC of every pipeline and of the selected models, the comparison with the clinical reference model and the Kaplan-Meier curves of the archetype risk groups (see :ref:`viewer_survival`). It works in two steps: ``--export`` builds a compact *bundle* from the NESTOR output folders, and the explorer reads the bundle.

.. tip::

   The results of the PYRAMID manuscript (NESTOR on 12 radiomics datasets, NESTOR_SURV on RADCURE) can be explored online at `PYRAMID explorer <https://pyramid-explorer.streamlit.app/>`_, with no installation, or locally from the published bundle (``manuscript_bundle.tar.gz``, attached to the `v1.0.0 release <https://github.com/caos-lab-unifi/PYRAMID/releases/tag/v1.0.0>`_; download and unpack it) with ``PYRAMID VIEWER -i manuscript_bundle``.

The bundle contains only aggregate quantities — metrics, curves on fixed grids, calibration bins, confusion-matrix counts, selected features — and never the predicted probabilities, the risk scores, the survival times or the patient identifiers, so it can be shared or published.

.. note::

   Pipelines are ranked by the inner cross-validation score (training data only), the score NESTOR selects on. The test metrics of individual pipelines are descriptive: choosing a pipeline by its test performance would overestimate it (see :ref:`nestor`). Pipelines without predicted probabilities in the pool (e.g. Perceptron) have no test metrics.

Usage
-----

.. code-block:: bash

   # 1. build the bundle (core PYRAMID dependencies only)
   PYRAMID VIEWER --export --battery battery.tsv -j parameters.json -o explorer_bundle   # several tasks (battery.tsv: see below)
   PYRAMID VIEWER --export -i results/NESTOR --task dataset_A -o explorer_bundle   # one task

   # 2. open the explorer (needs the optional extra)
   pip install -e ".[viewer]"
   PYRAMID VIEWER -i explorer_bundle

The explorer runs on the machine where the command is launched and opens at ``http://localhost:8501`` (``--port`` to change it). On a remote server or HPC, forward the port through SSH from your own computer, then open the same address in your local browser:

.. code-block:: bash

   # on your computer (keep this terminal open)
   ssh -L 8501:localhost:8501 user@server
   # on the server, in that session
   PYRAMID VIEWER -i explorer_bundle --port 8501
   # browser: http://localhost:8501

If the explorer runs on a compute node and not on the login node, forward to the node: ``ssh -L 8501:<node>:8501 user@login-node``. If the port is already in use (on either side), pick another one, e.g. 8765, in all three places.

The battery file is not produced by PYRAMID: it is a tab-separated file you write, with the columns ``task`` (dataset name, shown in the explorer) and ``outdir`` (its NESTOR output folder), one row per dataset. A template is in ``examples/battery.example.tsv`` in the repository: copy it and change names and paths (columns separated by a tab, not spaces).

.. code-block:: text

   task	outdir
   dataset_A	/path/to/results/NESTOR_dataset_A
   dataset_B	/path/to/results/NESTOR_dataset_B

``-j`` is the hyperparameter JSON of the NESTOR runs; it is optional and only adds the searched grids to the explorer. VIEWER needs NESTOR runs with ``--validation`` (fixed training/test split).

.. _viewer_survival:

Time-to-event tasks (NESTOR_SURV)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A NESTOR_SURV output folder (run with ``--validation``) is recognised automatically and exported with its own views. Add it with ``--add TASK=DIR``, which also works next to ``--battery`` (the battery file of the classification tasks does not need to change). If the clinical reference model was fitted in a separate NESTOR_SURV run of the same search (``--clinical``), give that run with ``--clinical-run TASK=DIR``: its clinical and clinical + radiomic models and the paired differences are added, and the export checks that the radiomic models of the two runs are the same (it stops otherwise). The Kaplan-Meier curves and the risk groups always come from the folder given with ``--add``.

.. code-block:: bash

   PYRAMID VIEWER --export --battery battery.tsv -j parameters.json \
       --add survival_A=results/NESTOR_SURV --clinical-run survival_A=results/NESTOR_SURV_clinical \
       -o explorer_bundle

The time-dependent metrics of every pipeline (Uno's C-index and time-dependent AUC at the time points of the run) need the survival times of the training and test patients: they are read from the run folder, used for the computation and not written to the bundle. The export recomputes the test metrics of the selected models and stops if they differ from those of NESTOR_SURV. Uno's truncation time is not stored by NESTOR_SURV: it is recovered as the value that reproduces the Uno C-index of the primary model (the default 90th percentile of training follow-up, or one of the time points); if the run used another ``--tau``, give it with ``--tau``.

Arguments
---------

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``-i`` / ``--input``
     - ``DIR``
     - —
     - Bundle folder to open; with ``--export``, one NESTOR output folder (with ``--task``).
   * - ``--export``
     - flag
     - off
     - Build a bundle from NESTOR outputs.
   * - ``--battery``
     - ``TSV``
     - —
     - With ``--export``: tasks and NESTOR output folders (columns ``task``, ``outdir``).
   * - ``--override``
     - ``TASK=DIR``
     - —
     - With ``--battery``: replace the folder of one task (repeatable).
   * - ``--task``
     - ``str``
     - —
     - With ``--export -i``: task name.
   * - ``--add``
     - ``TASK=DIR``
     - —
     - With ``--export``: one more task, a NESTOR or NESTOR_SURV output folder (repeatable; also with ``--battery``).
   * - ``--clinical-run``
     - ``TASK=DIR``
     - —
     - With ``--export``, for a NESTOR_SURV task: the NESTOR_SURV run of the same search with the clinical reference model (repeatable).
   * - ``--tau``
     - ``float``
     - recovered
     - With ``--export``, for NESTOR_SURV tasks: Uno's truncation time used in the run, if it cannot be recovered.
   * - ``-o`` / ``--output``
     - ``DIR``
     - —
     - With ``--export``: bundle folder to write (must not already contain a bundle).
   * - ``-j`` / ``--json``
     - ``JSON``
     - —
     - With ``--export``: the hyperparameter JSON of the NESTOR runs; its grids are shown in the explorer.
   * - ``--port``
     - ``int``
     - ``8501``
     - Port of the local explorer.

Views
-----

* **Overview**: test-set size, the models selected by NESTOR (top1, top5, top10, one-SE) with their held-out metrics and bootstrap 95% CI, and the plot tabs below; then the pipelines matching the filters.
* **Pipelines**: distributions of the inner score and of a test metric, selected pipelines versus the whole pool; inner score versus test performance; the table of the selected pipelines ranked by inner score. Ticking rows shows their curves, confusion matrices and metrics, next to the top1 ensemble.
* **Top models**: the best *k* pipelines by inner score within the filters, with curves, confusion matrices and metrics.
* **Components**: inner score of the selected pipelines by transformation, sampler, feature selection and classifier.

For a time-to-event task the views are:

* **Overview**: test and training patients and events; the models selected by NESTOR_SURV with Harrell's and Uno's C-index and time-dependent AUC (bootstrap 95% CI); with ``--clinical-run``, the clinical model, the radiomic model and the clinical + radiomic model on the patients with complete covariates, and the paired differences; the members of the selected models with the hyperparameters chosen and the selected features (with the final-model weight when available).
* **Pipelines** and **Top models**: as for classification, with the C-index and time-dependent AUC as test metrics (descriptive); ticked pipelines are compared with the primary selected model.
* **Archetype risk groups**: Kaplan-Meier curves of the High and Low risk groups on the test set with 95% CI, numbers at risk, HR and log-rank p; the training sweep of the threshold (HR with 95% CI and log-rank p for every threshold, the chosen one marked).
* **Components**: inner C-index by transformation, feature selection and survival model.

The filters in the sidebar apply to every view. Every set of models is shown in the same tabs:

* **Curves**: ROC and precision-recall curves (test set). Both PR-AUC (trapezoidal area, as in NESTOR) and average precision are reported.
* **Metrics**: all the test metrics as a dot plot and a radar plot (threshold-dependent metrics at the NESTOR threshold), and a table.
* **Calibration**: observed fraction of positives versus mean predicted probability in 10 bins, with the Brier score.
* **Metrics vs threshold**: sensitivity, specificity, PPV, NPV, F1 and balanced accuracy over 51 thresholds. Stored for the selected models and the 50 best pipelines by inner score.
* **Confusion matrices**: at the NESTOR threshold.
* **Features and grid**: the features selected by the members of the selected models, with coefficients when the selection method has them; the hyperparameter values *explored* by the search (from ``-j``), not the values chosen.

Bundle content
--------------

.. code-block:: text

   explorer_bundle/
   ├── manifest.json                  tasks, PYRAMID version, creation date
   ├── params.json                    hyperparameter grids searched (with -j)
   └── <task>/
       ├── info.json                  test and training patients, positives, threshold
       ├── pipelines.tsv.gz           one row per pipeline: components, inner scores, test metrics, confusion matrix
       ├── ensembles.tsv.gz           top1 / top5 / top10 / one-SE: metrics with bootstrap 95% CI
       ├── features.tsv.gz            features selected by the members of the selected models
       └── curves.npz                 ROC and PR curves (101 points), calibration (10 bins), metrics vs threshold (51 points)

A time-to-event task has instead (``info.json`` with ``"kind": "survival"``):

.. code-block:: text

   <task>/
   ├── info.json                      test and training patients and events, time points, tau
   ├── pipelines.tsv.gz               one row per pipeline: components, inner scores, test C-index and time-dependent AUC
   ├── models.tsv.gz                  selected models (and clinical models): test metrics with bootstrap 95% CI
   ├── comparisons.tsv.gz             paired differences versus the clinical model (with --clinical-run)
   ├── groups.tsv.gz                  risk groups per criterion: threshold, group sizes, HR, log-rank p
   ├── km.npz                         Kaplan-Meier curves with 95% CI (201 time points), numbers at risk
   ├── sweep.tsv.gz                   training threshold sweep (group sizes, log-rank p, HR with 95% CI)
   ├── members.tsv.gz                 members of the selected models: components, chosen hyperparameters
   └── features.tsv.gz                selected features of the members, with the final-model weight
