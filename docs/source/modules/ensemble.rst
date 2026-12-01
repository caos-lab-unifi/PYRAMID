.. _ensemble:

ENSEMBLE — Model Ensembling
===========================

**ENSEMBLE** combines models already evaluated on the same validation set by averaging their predicted probabilities, and evaluates the ensemble against the median of the individual models. Its input is an ``ensemble_export.*.tsv`` file written by :ref:`NESTOR <nestor>`, :ref:`PILOT <pilot>` or :ref:`PREDICT <predict>`, so a subset of the selected models can be recombined without rerunning anything.

Usage
-----

.. code-block:: bash

   PYRAMID ENSEMBLE -i ensemble_export.top5.tsv --validation VALID.tsv -mv VALID_META.tsv \
       -l LABEL -o OUTPUT_DIR [options]

Arguments
---------

Required I/O arguments
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 58
   :header-rows: 1

   * - Flag
     - Metavar
     - Description
   * - ``-i`` / ``--input``
     - ``TSV``
     - Models to combine: an ``ensemble_export.*.tsv`` written by NESTOR, PILOT or PREDICT (see :ref:`ensemble_input`).
   * - ``-o`` / ``--output``
     - ``DIR``
     - Output directory; must not exist or be empty.
   * - ``-mv`` / ``--metadata-validation`` / ``--metadata_validation``
     - ``TSV``
     - Metadata TSV (``ptid`` column) with the label of the validation set.
   * - ``-l`` / ``--label``
     - ``str``
     - Name of the binary label column.
   * - ``-v`` / ``--validation``
     - ``TSV``
     - Validation feature matrix (``ptid`` column), used to check that the samples match the probabilities.

Ensemble weighting
~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--ensemble-weighting``
     - ``str``
     - ``uniform``
     - How the probabilities are combined: ``uniform`` (plain average), ``linear`` (weight proportional to ``inner_score``), ``softmax`` (weight proportional to exp(``inner_score`` / temperature)). The weights use only the CV scores, never the validation set.
   * - ``--ensemble-temperature``
     - ``float``
     - ``1.0``
     - Temperature of ``softmax`` weighting: lower = more weight on the best models.

.. _ensemble_input:

Input file
----------

One row per model; every row of the file enters the ensemble.

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Column
     - Description
   * - ``prob``
     - Required. Comma-separated validation probabilities of the positive class.
   * - ``ptid``
     - Comma-separated patient identifiers of the probabilities, in order. When present, ENSEMBLE checks that all models refer to the same patients and that they match the validation set; without it the check is skipped with a warning.
   * - ``inner_score``
     - CV score of the model, required by ``linear`` / ``softmax`` weighting.
   * - ``transformation``, ``sampling``, ``FS``, ``ML``
     - Pipeline components, used to name the models in the outputs.
   * - ``pred_binary``
     - Written by NESTOR and PILOT (binary call of each model per patient); not used by ENSEMBLE, which recomputes the ensemble call from the averaged probabilities.

Models evaluated on different samples (e.g. different outer folds of a nested cross-validation) cannot be combined: ENSEMBLE stops with an error.

How it works
------------

1. The probabilities are averaged (``--ensemble-weighting``, default plain average).
2. The binary prediction uses a fixed threshold of 0.5, never chosen on the validation labels.
3. Ensemble metrics (accuracy, precision, recall, F1, specificity, NPV, ROC-AUC, average precision, PR-AUC, Brier score, log loss, calibration slope and intercept) are compared with the median of the same metrics over the individual models.

Outputs
-------

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - File
     - Description
   * - ``summary_table.tsv``
     - Metrics of the ensemble and median of the individual models.
   * - ``table_pred.tsv``
     - One row per validation sample (identifier ``ptid``): true label ``y_true``, ensemble probability ``y_prob`` (average of the models' probabilities, weighted with ``--ensemble-weighting``), binary call ``y_pred_binary`` and its ``threshold`` (0.5). Same columns as the ``table_pred.tsv`` of :ref:`NESTOR <nestor>` and :ref:`PILOT <pilot>`.
   * - ``ensemble_analysis.pdf``
     - Multi-panel figure: score distribution, model types and feature-selection methods of the models, ensemble probability distribution, individual models vs ensemble, ROC and PR curves, predictions vs true labels.

Example
-------

.. code-block:: bash

   PYRAMID ENSEMBLE \
       -i results/NESTOR/ensemble_export.top5.tsv \
       --validation data/validation.features.tsv -mv data/validation.clinical.tsv \
       -l label -o results/ENSEMBLE_top5
