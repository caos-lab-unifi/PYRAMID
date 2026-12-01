.. _outputs:

Output Reference
================

This page gives an overview of the main files produced by each module. The module pages list every output in detail.

NESTOR and PILOT
----------------

See :ref:`nestor` and :ref:`pilot`.

.. code-block:: text

   OUTPUT_DIR/
   ├── clinical_metrics_summary.tsv        main result: metrics + patient-bootstrap 95% CI per criterion
   ├── outer_fold_results.tsv              metrics per criterion and outer fold
   ├── summary_by_criterion.tsv            mean / SD across outer folds
   ├── ensemble_export.<criterion>.tsv     selected models + held-out probabilities and binary calls per patient (ENSEMBLE input)
   ├── ensemble_export.one-se-band.tsv     whole one-SE band (NESTOR)
   ├── candidate_pool.tsv                  every candidate, inner scores (--export-candidate-pool)
   ├── search_space_effective.tsv, failures.tsv, consensus_diagnostics.tsv
   ├── dropped_patients.tsv, removed.spearman.txt, train.filtered.tsv
   ├── environment.txt
   ├── tables/<criterion>/outer_fold_N/    table_pred.tsv (per patient: ptid, y_true, y_prob, y_pred_binary, threshold), summary_table.tsv, selected features
   └── plots/<criterion>/outer_fold_N/     ROC / PR / calibration / confusion matrix, FS plots

NESTOR_SURV and PILOT_SURV
--------------------------

See :ref:`nestor_surv` and :ref:`pilot_surv`.

.. code-block:: text

   OUTPUT_DIR/
   ├── environment.txt
   ├── tables/
   │   ├── validation_metrics.tsv          main result: test metrics + 95% CI per criterion
   │   ├── validation_comparisons.tsv      paired comparisons with the clinical models (--clinical)
   │   ├── selection.<criterion>.tsv, one_se_band.tsv
   │   ├── risk_scores.<criterion>.tsv, train_oof_risk.<criterion>.tsv, risk_groups.tsv
   │   ├── clinical_model.tsv, archetypes/, selected/<pipeline>/
   │   ├── candidate_pool.tsv, full_pool_validation_risk.tsv, full_pool_validation_ptid.tsv
   │   └── search_space_effective.tsv, failures.tsv, dropped_patients.tsv, removed.*.txt
   └── plots/
       ├── validation/                     forest plots (c-index, HR), time-dependent AUC
       ├── archetypes/                     Kaplan-Meier curves, archetype space, threshold sweep
       ├── pool/                           inner c-index by component (descriptive)
       └── selected/<pipeline>/            tuning, feature selection, model weights

Standalone modules
------------------

.. list-table::
   :widths: 18 42 40
   :header-rows: 1

   * - Module
     - Main outputs
     - Used by
   * - :ref:`DaTrax <datrax>`
     - ``train.transformed.tsv``, ``test.transformed.tsv``
     - SLIC, FS, PREDICT
   * - :ref:`SLIC <slic>`
     - ``train.sampled.tsv``, ``barplot.*.pdf``
     - FS
   * - :ref:`FS <fs>`
     - ``FS.results.tsv``, ``train.sampled.filtered.tsv``, ``ML_all_features.tsv``, ``suppN/`` (consensus), per-algorithm plots
     - HyPerTune, PREDICT
   * - :ref:`HyPerTune <hypertune>`
     - ``<Classifier>_<metric>_<column>_alg.sav``, ``hyptuning_results_<column>.tsv``, ``discarded_results_<column>.tsv``
     - PREDICT
   * - :ref:`PREDICT <predict>`
     - ``model_metrics.*.tsv``, ROC / PR / confusion-matrix plots, ``ensemble_export.<criterion>.tsv``
     - ENSEMBLE
   * - :ref:`ENSEMBLE <ensemble>`
     - ``summary_table.tsv``, ``table_pred.tsv`` (per sample: ``ptid``, ``y_true``, ``y_prob``, ``y_pred_binary``, ``threshold``), ``ensemble_analysis.pdf``
     - —
