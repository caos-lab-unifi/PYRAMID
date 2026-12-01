.. _pilot:

PILOT — One Pre-specified Pipeline, Leakage-safe
================================================

**PILOT** applies the design of :ref:`NESTOR <nestor>` to **one fully pre-specified pipeline**: one transformation, one sampler, one feature-selection algorithm (or a consensus of algorithms) and one classifier. The inner cross-validation only tunes the hyperparameters of that pipeline; there is no selection among models, so the reported metrics are those of the pre-specified pipeline. Use it when the pipeline is fixed in advance (e.g. from a previous study) and only an unbiased estimate of its performance is needed, without the cost of the full NESTOR search.

Usage
-----

.. code-block:: bash

   PYRAMID PILOT -i FEATURES.tsv -m METADATA.tsv -l LABEL -o OUTPUT_DIR -j PARAMS.json \
       --transformation T --sampler S --fs-algorithm FS --classifier C [options]

Design
------

Same as NESTOR (nested cross-validation or fixed validation with ``--validation``; every fitted step refitted inside the inner folds; held-out data used once), with one difference: the search space is a single pipeline (one transformation, one sampler, one feature-selection algorithm, one classifier), so the inner cross-validation only tunes its hyperparameters (the feature-selection grid included) and nothing is selected among models. The outputs use the criterion name ``prespecified``.

With the same data, seed and settings, PILOT reproduces the corresponding pipeline of the NESTOR pool, because both run on the same engine.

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
     - Training feature matrix (``ptid`` column). Without ``--validation``, the whole dataset, split by the outer cross-validation.
   * - ``-m`` / ``--metadata``
     - ``TSV``
     - Metadata TSV (``ptid`` column) containing the label.
   * - ``-l`` / ``--label``
     - ``str``
     - Name of the binary label column in ``-m``.
   * - ``-o`` / ``--output``
     - ``DIR``
     - Output directory; must not exist or be empty.
   * - ``-j`` / ``--json``
     - ``JSON``
     - JSON file with the classifier hyperparameter grids. Only the ``parameters_<classifier>`` entry of ``--classifier`` is used (required); other entries, e.g. those of the full NESTOR JSON, are ignored and listed in the log.

Additional arguments
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--additional``
     - ``TSV``
     - —
     - Additional covariates (``ptid`` column), merged with the features of ``-i``.

Fixed external validation (optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--validation``
     - ``TSV``
     - —
     - Fixed, independent validation feature matrix. The whole search runs within ``-i``; this set is used once, at the end, for the held-out evaluation and never in any selection. ``--outer-n-splits``/``--outer-n-repeats`` are ignored.
   * - ``-mv`` / ``--metadata-validation``
     - ``TSV``
     - —
     - Metadata TSV with the label of the validation set (required with ``--validation``).
   * - ``--additional-validation``
     - ``TSV``
     - —
     - Additional covariates of the validation set.

Outer cross-validation
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--outer-n-splits``
     - ``int``
     - ``5``
     - Number of outer folds (nested cross-validation mode).
   * - ``--outer-n-repeats``
     - ``int``
     - ``5``
     - Number of outer repetitions (nested cross-validation mode).

Inner cross-validation (used to tune the classifier)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--inner-n-splits``
     - ``int``
     - ``3``
     - Number of inner folds.
   * - ``--inner-n-repeats``
     - ``int``
     - ``1``
     - Number of inner repetitions.

Pre-specified pipeline (single choice per axis)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--transformation``
     - ``str``
     - ``none``
     - Transformation to apply. Choices: ``none``, ``scaler``, ``normalize``, ``mixture``, ``robust``, ``yeo-johnson``, ``box-cox``, ``quantile-uniform``, ``quantile-normal``.
   * - ``--sampler``
     - ``str``
     - ``none``
     - Sampling algorithm to apply. Choices: ``none``, ``SMOTE``, ``ADASYN``, ``SMOTETomek``, ``SMOTEEN``, ``AllKNN``, ``CNN``, ``RENN``.
   * - ``--fs-algorithm``
     - ``str``
     - ``ANOVA``
     - Feature selection algorithm applied, or ``consensus`` (see ``--fs-consensus-algorithms``). Choices: ``ANOVA``, ``MI``, ``RFECV_LR``, ``RFECV_LR_L1``, ``RFECV_LR_L2``, ``RFECV_LR_EN``, ``RFECV_Perceptron``, ``RFECV_RF``, ``RFECV_GB``, ``RFECV_SVM``, ``Lasso``, ``ElasticNet``, ``Agglomerative``, ``consensus``.
   * - ``--classifier``
     - ``str``
     - required
     - Classifier of the pipeline; its hyperparameters are tuned by the inner CV. Choices: ``RandomForestClassifier``, ``LogisticRegression_l2``, ``LogisticRegression_elasticnet``, ``LogisticRegression_l1``, ``SupportVectorMachine_linear``, ``SupportVectorMachine_rbf``, ``SupportVectorMachine_sigmoid``, ``SupportVectorMachine_mixed``, ``GaussianNB``, ``KNeighborsClassifier``, ``DecisionTreeClassifier``, ``Perceptron_l1``, ``Perceptron_l2``, ``Perceptron_elasticnet``, ``GradientBoost``.
   * - ``--fs-consensus-algorithms``
     - ``str``
     - —
     - Algorithms combined into the consensus (required with ``--fs-algorithm consensus``). Choices: ``ANOVA``, ``MI``, ``RFECV_LR``, ``RFECV_LR_L1``, ``RFECV_LR_L2``, ``RFECV_LR_EN``, ``RFECV_Perceptron``, ``RFECV_RF``, ``RFECV_GB``, ``RFECV_SVM``, ``Lasso``, ``ElasticNet``, ``Agglomerative``.
   * - ``--fs-consensus-min-support``
     - ``int``
     - —
     - Minimum number of algorithms that must agree on a feature in the consensus (default: strict majority of the algorithms that did not fail on the fold).
   * - ``--fs-n-features-grid``
     - ``int``
     - ``5 10 20 50``
     - Candidate feature counts searched by the inner CV for ANOVA/MI (and for their votes in the consensus). A count at least as large as the number of features keeps them all.
   * - ``--fs-C-grid``
     - ``float``
     - —
     - Candidate regularisation strengths searched by the inner CV for Lasso/ElasticNet (default: 50-point log-spaced sweep from 1e-5 to 1e5).
   * - ``--fs-features-per-cluster``
     - ``int``
     - ``5``
     - Features kept per cluster by ``Agglomerative``.
   * - ``-s`` / ``--search``
     - ``str``
     - ``RandomizedSearchCV``
     - Hyperparameter search strategy. Choices: ``GridSearchCV``, ``RandomizedSearchCV``.
   * - ``--metric``
     - ``str``
     - ``f1``
     - Inner-CV metric used to tune the hyperparameters and to score the RFECV feature selectors. Choices: ``f1``, ``precision``, ``recall``, ``roc_auc``, ``average_precision``, ``balanced_accuracy``.
   * - ``--n-iter``
     - ``int``
     - ``20``
     - Number of parameter settings sampled with ``RandomizedSearchCV``.
   * - ``--n-bootstrap``
     - ``int``
     - ``2000``
     - Patient-level bootstrap resamples for the 95% confidence intervals of ``clinical_metrics_summary.tsv``.
   * - ``--threshold-selection``
     - ``str``
     - ``fixed``
     - Classification threshold, chosen on training data only: ``fixed`` (0.5), ``prevalence`` (training positive-class proportion), ``youden`` (maximum of sensitivity + specificity − 1 on the training ROC curve), ``clinical-cost`` (1 / (1 + ``--fn-fp-cost-ratio``)). Values other than ``fixed`` are exploratory.
   * - ``--fn-fp-cost-ratio``
     - ``float``
     - ``1.0``
     - Only with ``--threshold-selection clinical-cost``: how many times a false negative costs more than a false positive (1.0 gives threshold 0.5).
   * - ``--calibrate-probabilities``
     - flag
     - off
     - Recalibrate the predicted probabilities (Platt-style, fitted on training data only) before thresholding.

Sampling parameters
~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--sampling-strategy``
     - ``float|str``
     - ``auto``
     - Resampling percentage of the minority class (``0.0``–``1.0``, ``auto`` or ``all``).
   * - ``--neighbors``
     - ``int``
     - ``5``
     - Number of neighbours used by the samplers.

Transformation parameters
~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--robust-parameter``
     - ``VAL1,VAL2``
     - ``25.0,75.0``
     - Quantile range of the robust scaler.
   * - ``--n-quantiles``
     - ``int``
     - ``100``
     - Number of quantiles of the quantile transformations.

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
     - Seed for cross-validation splits, stochastic algorithms and bootstrap.
   * - ``-t`` / ``--threads``
     - ``int``
     - ``1``
     - Number of threads.
   * - ``-v`` / ``--verbose``
     - flag
     - off
     - Show scikit-learn warnings (formatted as the rest of the log).

Optional, expensive outputs (off by default)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--save-models``
     - flag
     - off
     - Save the fitted pipeline (``.sav``, joblib) for every outer fold.
   * - ``--full-fs-sweep``
     - flag
     - off
     - If the pipeline uses the consensus, also rerun on that fold's training data the standalone FS analysis of the consensus algorithms (rankings, plots, rank-threshold sweep). Expensive.

The hyperparameter JSON has the same format as NESTOR's (see :ref:`nestor`).

Outputs
-------

As NESTOR (:ref:`nestor`), for the single criterion ``prespecified`` (e.g. ``clinical_metrics_summary.tsv``, ``outer_fold_results.tsv``), plus:

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - File
     - Description
   * - ``ensemble_export.prespecified.tsv``
     - The pipeline with its inner score, held-out probabilities (``prob``) and binary calls (``pred_binary``) per patient (ENSEMBLE format). Per-patient probability and binary call of the model are also in ``tables/prespecified/outer_fold_N/table_pred.tsv``, as in :ref:`NESTOR <nestor>`.

Example
-------

.. code-block:: bash

   PYRAMID PILOT \
       -i data/training.features.tsv -m data/training.clinical.tsv -l label \
       --validation data/validation.features.tsv -mv data/validation.clinical.tsv \
       -o results/PILOT -j parameters.json \
       --transformation yeo-johnson --sampler SMOTE --fs-algorithm Lasso \
       --classifier LogisticRegression_l2 \
       --metric balanced_accuracy --inner-n-splits 3 --inner-n-repeats 3 \
       --seed 1234 --threads 8
