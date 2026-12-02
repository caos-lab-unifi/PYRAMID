.. _reproducing:

Reproducing the manuscript
==========================

This page lists every run and script behind the results of the PYRAMID manuscript, in the order in which they are run, with the exact parameters. Paths are generic: replace ``/path/to`` with your own folders. All commands assume the ``PYRAMID`` conda environment (see :ref:`installation`) and a clean checkout of the release cited in the paper.

Before starting, check the installation with the test suite (``pytest``, see :ref:`installation`): among other things it verifies that PILOT and PILOT_SURV reproduce NESTOR and NESTOR_SURV exactly.

Overview
--------

.. code-block:: text

   1. NESTOR battery, inner metric balanced accuracy   (12 tasks)  → main results
   2. NESTOR battery, inner metric ROC-AUC             (12 tasks)  → Fig. S8, Table S6
   3. NESTOR_SURV on RADCURE                                       → Fig. 6
   4. NESTOR_SURV on RADCURE with the clinical reference model     → Fig. 6
   5. scripts/make_clinical_challenge.py   (before 4 and 7)
   6. scripts/prior_correction.py          (on the outputs of 1)
   7. scripts/radcure_binary_clinical.py   (on the RADCURE output of 1) → Table S3b
   8. scripts/figures/make_all.sh          → data audit, all figures and supplementary tables, count check
   9. PYRAMID VIEWER --export               → explorer bundle (outputs of 1, 3, 4)

Every run records the code commit and the environment in its output folder (``environment.txt``), so a result can always be traced back to the version that produced it.

Input data
----------

Each task is a fixed training/test split: a features file and a clinical file for each set, tab-separated, with a ``ptid`` column (one row per patient). The features file contains ``ptid`` and the radiomic features only; the clinical file contains ``ptid`` and the label (and, for survival, ``OS.time`` and ``OS.status``). No patient may appear in both sets. The datasets, their sources, the feature extraction settings and the split sizes are listed in Supplementary Table S1 and in the Supplementary Methods.

The PyRadiomics parameter file used to extract the RADCURE features is ``scripts/feature_extraction/RADCURE.config.yaml``; it is also attached to the `v1.0.0 release <https://github.com/caos-lab-unifi/PYRAMID/releases/tag/v1.0.0>`__.

.. list-table:: Tasks and labels
   :widths: 46 24
   :header-rows: 1

   * - Task
     - Label column
   * - RADCURE
     - ``dead_2yr``
   * - multiomics_dataset_of_paired_CT_image_and_plasma
     - ``Label``
   * - NSCLC_Radiogenomics-EGFR / -KRAS
     - ``EGFR`` / ``KRAS``
   * - UCSF-PDGM-IDH1 / -MGMT
     - ``IDH1`` / ``MGMT``
   * - WORC-GIST, -Desmoid, -CRLM, -lipo, -liver, -melanoma
     - ``Diagnosis_binary``

1. NESTOR battery (balanced accuracy)
-------------------------------------

The same command for every task; only the input files, the label and the output folder change:

.. code-block:: bash

   PYRAMID NESTOR \
       -i <task>/training.features.tsv -m <task>/training.clinical.tsv -l <label> \
       --validation <task>/validation.features.tsv -mv <task>/validation.clinical.tsv \
       -o /path/to/NESTOR/<task>/results/NESTOR_battery \
       -j parameters.json \
       --transformations none scaler normalize mixture robust yeo-johnson box-cox quantile-uniform quantile-normal \
       --samplers none SMOTE ADASYN SMOTETomek SMOTEEN AllKNN CNN RENN \
       --fs-algorithms ANOVA MI RFECV_LR RFECV_LR_L1 RFECV_LR_L2 RFECV_LR_EN RFECV_Perceptron RFECV_SVM Lasso ElasticNet Agglomerative \
       --fs-consensus --fs-C-grid 200 100 10 1.0 0.1 0.01 \
       --search RandomizedSearchCV --metric balanced_accuracy --n-iter 5 \
       --inner-n-splits 3 --inner-n-repeats 3 \
       --selection-criteria top1 top5 top10 one-se --n-bootstrap 2000 \
       --ensemble-weighting uniform --threshold-selection fixed \
       --seed 1234 --threads 20 --export-candidate-pool

This is 9 transformations × 8 samplers × 12 feature-selection options (11 algorithms + consensus) × 15 classifiers = 12,960 pipelines per task. Then write a battery file, tab-separated, with one row per task and the columns ``task`` and ``outdir`` (the output folder above); the figure scripts, ``prior_correction.py`` and ``PYRAMID VIEWER --export`` read it. A template is in ``examples/battery.example.tsv``.

One-SE model: NESTOR runs with the default ``--one-se-simplicity complexity``, so the ``one-se`` outputs of the run (``tables/one-se/``, ``ensemble_export.one-se.tsv`` and the ``one-se`` rows of ``clinical_metrics_summary.tsv``) are rule v2 (classifier complexity class, then number of features). The one-SE model reported in the manuscript is rule v1 (fewest features, then higher inner score), chosen afterwards from the same band, which NESTOR exports in ``ensemble_export.one-se-band.tsv`` and which is defined by inner scores only: ``prior_correction.py`` (criterion ``one-se-v1``) and ``figures/figS5_one_se.py`` compute it, without rerunning NESTOR. Rule v2 is reported as a sensitivity analysis.

2. NESTOR battery (ROC-AUC)
---------------------------

Identical to step 1 except ``--metric roc_auc`` (the inner-CV metric used for feature selection, hyperparameter tuning and the inner score that defines the ensembles) and a different output folder (e.g. ``NESTOR_battery_auc``), with its own battery file.

3. NESTOR_SURV on RADCURE
-------------------------

.. code-block:: bash

   PYRAMID NESTOR_SURV \
       -i RADCURE/training.features.tsv -m RADCURE/training.clinical.tsv \
       --validation RADCURE/validation.features.tsv -mv RADCURE/validation.clinical.tsv \
       --time-col OS.time --event-col OS.status \
       -o /path/to/NESTOR_SURV/RADCURE \
       -j parameters.SURV.json \
       --transformations none scaler normalize mixture robust yeo-johnson box-cox quantile-uniform quantile-normal \
       --fs-algorithms none vif univariate lasso elasticnet --models CoxPH RSF GBS CWGB SSVM \
       --fs-n-features-grid 5 10 20 30 --fs-alpha-grid 0.5 0.2 0.1 0.05 0.02 \
       --search RandomizedSearchCV --n-iter 5 --inner-n-splits 3 --inner-n-repeats 3 \
       --selection-criteria top1 top5 top10 one-se --primary-criterion top1 \
       --time-points 1 2 3 --tau 3 --n-bootstrap 2000 --archetypes --archetype-grid 0.05 0.95 19 \
       --seed 1234 --threads 20

225 pipelines (9 × 5 × 5). Time points and ``--tau`` are in years and lie within the follow-up of the test set. The archetype threshold is swept over 19 values from 0.05 to 0.95 (steps of 0.05), chosen on the training set only; with the default sweep (0.3–0.7) the chosen threshold fell on the upper edge.

Check of the threshold rule (optional): the same command with another output folder and ``--archetype-criterion hr-ci-low`` chooses the threshold with the largest lower bound of the 95% CI of the training HR instead of the smallest log-rank p. Selected models, risk scores and metrics are identical by construction; in this study the two rules chose the same threshold for every selection criterion (top1 0.95, top5 0.85, top10 0.15, one-SE 0.95), so the archetype groups are the same.

4. NESTOR_SURV with the clinical reference model
------------------------------------------------

The command of step 3 with a different output folder and the clinical reference model (the baseline covariates of the RADCURE challenge, prepared in step 5):

.. code-block:: bash

       --clinical RADCURE/training.clinical.challenge.tsv \
       --clinical-validation RADCURE/validation.clinical.challenge.tsv \
       --clinical-columns Age Sex T N HPV

The radiomic models are the same as in step 3; the clinical model, and the clinical + radiomic model, are fitted on the training set only.

Manuscript scripts
------------------

The scripts in ``scripts/`` read the outputs of the runs above and never write inside them. They are not PYRAMID modules. Their extra dependency (``openpyxl``, for ``Supplementary_Tables.xlsx`` and the ``.xlsx`` copies of the tables) is installed with ``pip install -e ".[figures]"``.

.. list-table::
   :widths: 26 74
   :header-rows: 1

   * - Script
     - What it does
   * - ``make_clinical_challenge.py``
     - Writes ``<name>.challenge.tsv`` next to each RADCURE clinical file: the five covariates of the challenge baseline-clinical model (age, sex, T, N, HPV), missing values as their own category, T and N grouped into their main categories. Used by steps 4 and 7.
   * - ``prior_correction.py``
     - Post-hoc correction of the held-out probabilities of every task to the training prevalence (the resampling methods change the class balance the classifier learns from); recomputes the classification and calibration metrics before and after, and checks that the raw ones reproduce NESTOR. Its output (``recalibration_metrics.tsv``, ``tasks.tsv``) feeds most figures and tables.
   * - ``radcure_binary_clinical.py``
     - RADCURE binary endpoint: clinical logistic model on the challenge covariates versus the top1 radiomic ensemble, on the same test patients, with paired bootstrap (Supplementary Table S3b).
   * - ``one_se_rule.py``
     - Optional: recomputes the one-SE models of rule v1 (fewest features) and v2 (complexity class, then features) from the exported one-SE band, with checks against NESTOR. Not needed for the figures (Fig. S5 reads the NESTOR exports directly).
   * - ``figures/``
     - One script per figure and the supplementary tables, all run by ``make_all.sh`` (below).
   * - ``feature_extraction/RADCURE.config.yaml``
     - Not a script: the PyRadiomics parameter file used to extract the RADCURE features (see Input data above).

.. code-block:: bash

   # 5. clinical covariates of the challenge (in the RADCURE data folder)
   python scripts/make_clinical_challenge.py RADCURE/training.clinical.tsv RADCURE/validation.clinical.tsv

   # 6. prior correction of the battery of step 1
   python scripts/prior_correction.py --battery /path/to/battery_NESTOR_battery.tsv \
       --out /path/to/prior_correction --threads 12

   # 7. RADCURE binary: clinical reference model
   python scripts/radcure_binary_clinical.py \
       --nestor-dir /path/to/NESTOR/RADCURE/results/NESTOR_battery \
       --clinical-train RADCURE/training.clinical.challenge.tsv \
       --clinical-test RADCURE/validation.clinical.challenge.tsv \
       -o /path/to/binary_clinical_reference

``prior_correction.py`` accepts ``--override TASK=DIR`` (repeatable) to take one task from a different folder than the battery file.

8. Figures and tables
---------------------

Copy ``scripts/figures/figures_config.example.json`` to ``scripts/figures/figures_config.json`` (not versioned) and set the paths:

.. list-table::
   :widths: 26 74
   :header-rows: 1

   * - Key
     - Content
   * - ``battery``
     - battery file of step 1 (``task``, ``outdir``)
   * - ``override``
     - optional ``{task: outdir}`` replacing entries of the battery file
   * - ``runtime_files``
     - optional extra battery files, read only for the run times of Table S4
   * - ``audit_inputs``
     - optional ``{task: {"training": path, "validation": path}}``: input feature files of a task for the data audit, when ``data_audit.py`` cannot find them from the NESTOR log
   * - ``battery_auc``
     - battery file of step 2
   * - ``nestor_surv`` / ``nestor_surv_clinical``
     - output folders of steps 3 and 4
   * - ``prior_correction``
     - output folder of step 6
   * - ``binary_clinical``
     - output folder of step 7
   * - ``task_metadata``
     - dataset table (Dataset, Tumor Type, Training (n), Test (n), Technology, Study, ROI, Sequence, Label Class, Label, Source)
   * - ``parameters_json``
     - hyperparameter grids of step 1 (for Table S2)
   * - ``out``
     - output folder of the figures and tables

Then, from the repository root:

.. code-block:: bash

   bash scripts/figures/make_all.sh scripts/figures/figures_config.json

``make_all.sh`` starts with the data audit (``data_audit.py``), which also reads the input feature files of the runs of step 1 (found from the NESTOR log, or listed in ``audit_inputs``), and ends with the count check (``check_counts.py``): it stops with an error if a file is missing or if the patients of a task differ between tables, figures and runs. Each figure is written as PDF and PNG together with ``<name>.source_data.tsv``, the exact numbers it shows.

.. list-table::
   :widths: 34 66
   :header-rows: 1

   * - Script
     - Output (inputs beyond the battery of step 1)
   * - ``fig1_design.py``
     - Fig. 1, design and datasets (step 6)
   * - ``fig2_performance.py``
     - Fig. 2, held-out performance (step 6)
   * - ``fig3_selection_bias.py``
     - Fig. 3, inner score versus held-out performance (step 6); ``--order rho|n``
   * - ``fig4_ablation.py``
     - Fig. 4, selection strategies (step 6)
   * - ``fig5_components_features.py``
     - Fig. 5, effect of each pipeline component on the inner score
   * - ``fig6_survival.py``
     - Fig. 6, survival: radiomics versus the clinical model and archetype risk groups (steps 3 and 4)
   * - ``figS1_calibration_all.py``
     - Fig. S1, calibration before and after the prior correction (step 6)
   * - ``figS2_rank_stability.py``
     - Fig. S2, stability of the ranking across inner folds
   * - ``figS3_optimism_size.py``
     - Fig. S3, optimism versus training size, and held-out balanced accuracy of the top1 versus training size coloured by optimism (run after ``fig3_selection_bias.py``; step 6)
   * - ``figS4_search_budget.py``
     - Fig. S4, search budget per dataset: best pipeline (inner and held-out) and ensemble of each simulated search (step 6)
   * - ``figS5_one_se.py``
     - Fig. S5, one-SE rule v1 versus v2 (step 6)
   * - ``figS6_feature_recurrence.py``
     - Fig. S6 and Table S5, recurrence of the features selected by the top1 pipelines (with the recurrence expected by chance), distinct features available after the prefilter versus selected by at least one member and by at least 50% of the members, features per member and selection stability (Nogueira index) of the top1/top5/top10 ensembles and the one-SE model, and enrichment (feature class, image type and filter setting). Two plates: ``figS6_feature_recurrence`` (panels a-d) and ``figS6_feature_enrichment`` (panels e-f); uses functions of ``fig5_components_features.py``
   * - ``figS7_survival_criteria.py``
     - Fig. S7, survival C-index by selection criterion and time-dependent AUC (step 3)
   * - ``figS8_metric_sensitivity.py``
     - Fig. S8 and Table S6, sensitivity to the inner-CV metric (step 2)
   * - ``tables_supplementary.py``
     - Tables S1–S4 and S3b (steps 6 and 7); Table S4 includes the data audit (run ``data_audit.py`` first)
   * - ``tables_external.py``
     - Tables S7 and S7b, descriptive comparison with published results (AutoRadiomics/WORC on the WORC datasets, RADCURE challenge); run after ``fig6_survival.py`` (steps 3, 6, 7)
   * - ``tables_pdf.py``
     - PDF versions of the supplementary tables
   * - ``tables_xlsx.py``
     - All supplementary tables in one Excel file, ``Supplementary_Tables.xlsx`` (the version submitted with the manuscript): an ``Index`` sheet and one sheet per table (S1, S2a-c, S3, S3b, S4a-b, S5, S6, S7, S7b) with the caption in row 1, the header in row 2 and numeric values (estimate and 95% CI in separate columns); Table S3 has ROC-AUC, PR-AUC, Brier score, calibration intercept and slope both raw and prior-corrected
   * - ``data_audit.py``
     - Data audit, run first by ``make_all.sh``: duplicated identifiers, training/test overlap, patients excluded by NESTOR, identical feature rows within training, within test and between test and training (on all features of the input files named in the NESTOR log; ``audit_inputs`` in the configuration if a file cannot be found), and patients shared between tasks (``data_audit_tasks.tsv``, ``data_audit_shared.tsv``); reported in Table S4a
   * - ``check_counts.py``
     - Last step: checks that the training and test patients of every task agree in Table S1, Table S4, Fig. 1b, the data audit, the runs and the NESTOR logs; ``make_all.sh`` stops with an error if they do not

9. Explorer bundle
------------------

The bundle of the online explorer (:ref:`viewer`): the 12 classification tasks from the battery of step 1, RADCURE survival from step 3, and the clinical reference model from step 4. The published bundle is attached to the `v1.0.0 release <https://github.com/caos-lab-unifi/PYRAMID/releases/tag/v1.0.0>`_ as ``manuscript_bundle.tar.gz``.

.. code-block:: bash

   PYRAMID VIEWER --export --battery battery.tsv -j parameters.json \
       --add "RADCURE survival"=/path/to/NESTOR_SURV/RADCURE \
       --clinical-run "RADCURE survival"=/path/to/NESTOR_SURV/RADCURE_clinical \
       -o manuscript_bundle

Run times
---------

With 20 threads per task, the battery of step 1 took from about one hour (NSCLC) to 2–5 hours for the WORC and UCSF tasks and 2–3 days for the two large ones, RADCURE and Lung multiomics (Supplementary Table S4 reports the time of every task); NESTOR_SURV on RADCURE took under an hour. The scripts of steps 5–8 take minutes.
