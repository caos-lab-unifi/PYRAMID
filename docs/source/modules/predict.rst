.. _predict:

PREDICT — Prediction on Test Data
=================================

**PREDICT** evaluates on an independent validation set every model saved by :ref:`hypertune`, for each feature subset of the feature-selection table. It reports classification and calibration metrics, draws ROC / PR curves and confusion matrices, optionally runs a permutation test, and writes the input files of :ref:`ensemble`.

Usage
-----

.. code-block:: bash

   PYRAMID PREDICT -i TRAIN.tsv --validation VALID.tsv -mv VALID_META.tsv -l LABEL \
       --feature-selection FS.results.tsv -d HYPERTUNE_DIR -o OUTPUT_DIR [options]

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
     - Training features, as given to HyPerTune (needed for the permutation test and the calibration of models without probabilities); must contain the label unless ``-m`` is given.
   * - ``--validation``
     - ``TSV``
     - Validation feature matrix (``ptid`` column).
   * - ``-mv`` / ``--metadata-validation``
     - ``TSV``
     - Metadata TSV (``ptid`` column) with the label of the validation set.
   * - ``-l`` / ``--label``
     - ``str``
     - Name of the binary label column.
   * - ``--feature-selection``
     - ``TSV``
     - Feature-selection table the models were tuned with (e.g. ``FS.results.tsv``).
   * - ``-d`` / ``--dir``
     - ``DIR``
     - Folder with the ``.sav`` models written by HyPerTune.
   * - ``-o`` / ``--output``
     - ``DIR``
     - Output directory; must not exist or be empty.

Additional arguments
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``-m`` / ``--metadata-training``
     - ``TSV``
     - —
     - Metadata TSV with the label of the training set, if it is not a column of ``-i``.
   * - ``--additional-training``
     - ``TSV``
     - —
     - Additional covariates of the training set.
   * - ``--additional-validation``
     - ``TSV``
     - —
     - Additional covariates of the validation set.

Permutation test
~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--permutation``
     - flag
     - off
     - Also run a label-permutation test (F1) for every model.
   * - ``--n-perm``
     - ``int``
     - ``100``
     - Number of permutations.

Calibration parameters
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--n-splits``
     - ``int``
     - ``3``
     - CV folds used only to calibrate the probabilities of models without ``predict_proba`` (e.g. Perceptron).
   * - ``--n-repeats``
     - ``int``
     - ``1``
     - CV repeats used only for that calibration.

Other arguments
~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--seed``
     - ``int``
     - —
     - Seed for the permutation test and the calibration folds.
   * - ``--verbose``
     - flag
     - off
     - Show scikit-learn warnings.

Input for ENSEMBLE
~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--selection-criteria``
     - ``str``
     - all
     - Write one ``ensemble_export.<criterion>.tsv`` per criterion with the best 1, 5 or 10 models ranked by their HyPerTune CV score (never by validation performance); pass the flag without values to write none. Choices: ``top1``, ``top5``, ``top10``.
   * - ``--transformation``
     - ``str``
     - ``unknown``
     - Name of the upstream transformation (DaTrax), used only to name the pipelines in the export.
   * - ``--sampling``
     - ``str``
     - ``unknown``
     - Name of the upstream sampler (SLIC), used only to name the pipelines in the export.

Metrics
-------

For every model: accuracy, precision, recall, F1, specificity and NPV (from the model's own class prediction), average precision, ROC-AUC, PR-AUC, log loss, MAE, MSE, Brier score, calibration slope and intercept, and the predicted probabilities. Models without ``predict_proba`` (e.g. Perceptron) are wrapped in ``CalibratedClassifierCV`` fitted on the training set (``--n-splits`` × ``--n-repeats``).

Permutation test
----------------

With ``--permutation``, every model is refitted on the training set ``--n-perm`` times with shuffled labels and scored (F1) on the validation set; the p-value is (k + 1) / (n + 1), where k is the number of permuted scores at least as high as the observed one.

Input for ENSEMBLE
------------------

With ``--selection-criteria`` (default ``top1 top5 top10``), PREDICT writes ``ensemble_export.<criterion>.tsv`` with the best **1, 5 or 10 models** ranked by their HyPerTune CV score (ties: lower CV SD, then label), together with their validation probabilities. The ranking never uses the validation set. Note that here ``topK`` is a number of models, while in NESTOR it is a percentage of the candidates.

Outputs
-------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - File
     - Description
   * - ``model_metrics.<Classifier>_<metric>_<column>.tsv``
     - Metrics of every model tuned on that feature subset (and permutation results with ``--permutation``).
   * - ``<model>_roc_curve.pdf``, ``<model>_pr_curve.pdf``, ``<model>.cm.pdf``
     - ROC curve, precision-recall curve, confusion matrix.
   * - ``ensemble_export.<criterion>.tsv``
     - Input of :ref:`ensemble`.

Example
-------

.. code-block:: bash

   PYRAMID PREDICT \
       -i results/FS/train.sampled.filtered.tsv -l label \
       --validation results/DaTrax/test.transformed.tsv -mv data/metadata_test.tsv \
       --feature-selection results/FS/FS.results.tsv -d results/HyPerTune \
       -o results/PREDICT --transformation scaler --sampling SMOTE \
       --permutation --n-perm 1000 --seed 42
