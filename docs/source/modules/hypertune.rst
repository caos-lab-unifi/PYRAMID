.. _hypertune:

HyPerTune — Hyperparameter Tuning
=================================

**HyPerTune** tunes the classifiers of a JSON file with ``GridSearchCV`` or ``RandomizedSearchCV``, once for each feature subset of a feature-selection table (one column per algorithm, as written by :ref:`fs`, including the consensus columns). Every tuned model whose best cross-validated score reaches ``--threshold`` is saved for :ref:`predict`.

.. note::

   HyPerTune is a standalone, exploratory module: its CV scores are computed on
   the same training data used to select the features, so they are optimistic.
   Use the evaluation on an independent validation set (PREDICT) or NESTOR for
   performance estimates.

Usage
-----

.. code-block:: bash

   PYRAMID HyPerTune -i TRAIN.tsv -l LABEL -o OUTPUT_DIR -j PARAMS.json \
       --feature-selection FS.results.tsv [options]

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
     - Training features; must contain the label column unless ``-m`` is given (e.g. ``train.sampled.filtered.tsv`` written by FS). With ``-m`` or ``--additional`` it must have a ``ptid`` column.
   * - ``-l`` / ``--label``
     - ``str``
     - Name of the binary label column.
   * - ``-o`` / ``--output``
     - ``DIR``
     - Output directory; must not exist or be empty.
   * - ``-j`` / ``--json``
     - ``JSON``
     - JSON file with the classifier hyperparameter grids (see :ref:`hypertune_json`).
   * - ``--feature-selection``
     - ``TSV``
     - Feature-selection table: features as rows, one column per algorithm, empty (or 9999) where the feature is not selected (e.g. ``FS.results.tsv``).

Additional arguments
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``-m`` / ``--metadata``
     - ``TSV``
     - —
     - Metadata TSV (``ptid`` column) with the label, if it is not a column of ``-i``.
   * - ``--additional``
     - ``TSV``
     - —
     - Additional covariates (``ptid`` column), merged with the features.

Search parameters
~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``-s`` / ``--search``
     - ``str``
     - ``RandomizedSearchCV``
     - Hyperparameter search strategy (``RandomizedSearchCV`` samples 10 settings per classifier). Choices: ``GridSearchCV``, ``RandomizedSearchCV``.
   * - ``--metric``
     - ``str``
     - ``f1``
     - Metric used to score the search. Choices: ``f1``, ``precision``, ``recall``, ``roc_auc``, ``average_precision``, ``balanced_accuracy``.
   * - ``--threshold``
     - ``float``
     - ``0.6``
     - Minimum best CV score for a tuned model to be saved; the others are listed in ``discarded_results_<column>.tsv``.
   * - ``--n-splits``
     - ``int``
     - ``3``
     - Number of CV folds.
   * - ``--n-repeats``
     - ``int``
     - ``1``
     - Number of CV repeats.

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
     - Seed for cross-validation and stochastic algorithms.
   * - ``-t`` / ``--threads``
     - ``int``
     - ``1``
     - Number of threads.
   * - ``--verbose``
     - flag
     - off
     - Show scikit-learn warnings.

.. _hypertune_json:

Hyperparameter JSON
-------------------

Same format as for NESTOR (see :ref:`nestor`): one ``parameters_<Classifier>`` entry per classifier to tune, with the same classifier names. The ``parameters.json`` shipped with the repository can be used as a starting point.

How it works
------------

For every column of ``--feature-selection`` (features ordered by rank, not-selected features ignored) and every classifier of the JSON file:

1. the classifier is tuned by repeated stratified K-fold CV (``--n-splits`` × ``--n-repeats``) scored with ``--metric``;
2. if the best score is at least ``--threshold``, the refitted best model is saved (``.sav``) with its full search results; otherwise the classifier is listed among the discarded models.

Outputs
-------

.. list-table::
   :widths: 45 55
   :header-rows: 1

   * - File
     - Description
   * - ``<Classifier>_<metric>_<column>_alg.sav``
     - Best model (joblib), input of :ref:`predict`.
   * - ``hyptuning_results_<column>.tsv``
     - Best CV score, its SD and number of features of every saved model. Read by PREDICT to rank models for ENSEMBLE.
   * - ``<Classifier>_hyptuning_<column>.tsv``
     - Score of every hyperparameter setting tried.
   * - ``discarded_results_<column>.tsv``
     - Models whose best score is below ``--threshold``.
   * - ``<Classifier>_<column>_grid.pdf`` / ``_random.pdf``
     - Train and CV scores per hyperparameter (Grid) or across sampled settings (Randomized).

Example
-------

.. code-block:: bash

   PYRAMID HyPerTune \
       -i results/FS/train.sampled.filtered.tsv -l label \
       --feature-selection results/FS/FS.results.tsv \
       -j parameters.json -o results/HyPerTune \
       --search RandomizedSearchCV --metric roc_auc --threshold 0.6 \
       --n-splits 5 --n-repeats 3 --seed 42 --threads 16
