.. _pilot_surv:

PILOT_SURV — One Pre-specified Survival Pipeline, Leakage-safe
==============================================================

**PILOT_SURV** applies the design of :ref:`NESTOR_SURV <nestor_surv>` to **one fully pre-specified pipeline**: one transformation, one feature-selection algorithm and one survival model. The inner cross-validation of the training set only tunes its hyperparameters, nothing is selected among models, and the test set is used once. It is the survival counterpart of :ref:`PILOT <pilot>`.

Usage
-----

.. code-block:: bash

   PYRAMID PILOT_SURV -i TRAIN.tsv -m TRAIN_META.tsv \
       --validation TEST.tsv -mv TEST_META.tsv -o OUTPUT_DIR -j PARAMS.json \
       --transformation T --fs-algorithm FS --model M [options]

``PYRAMID pilot-surv`` is equivalent.

Design
------

Same as NESTOR_SURV (unsupervised cleaning on the training set, every fitted step refitted inside the inner folds, OOF training risk, risk direction from the model, test set used once), with one difference: the search space is a single pipeline (one transformation, one feature-selection algorithm, one survival model), so the inner cross-validation only tunes its hyperparameters (the feature-selection grid included) and nothing is selected among models. The outputs use the criterion name ``prespecified``. With the same data, seed and settings, PILOT_SURV reproduces the corresponding pipeline of the NESTOR_SURV pool.

Metrics, clinical reference model and archetype risk groups are as in :ref:`NESTOR_SURV <nestor_surv>`.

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
     - Training feature matrix (``ptid`` column).
   * - ``-m`` / ``--metadata``
     - ``TSV``
     - Training metadata (``ptid`` column) with survival time and event.
   * - ``--validation``
     - ``TSV``
     - Test feature matrix. Used once, at the end, never in any selection.
   * - ``-mv`` / ``--metadata-validation``
     - ``TSV``
     - Test metadata with survival time and event.
   * - ``-o`` / ``--output``
     - ``DIR``
     - Output directory; must not exist or be empty.
   * - ``-j`` / ``--json``
     - ``JSON``
     - JSON file with the survival-model hyperparameter grids (see :ref:`surv_json`).

Outcome columns
~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--time-col``
     - ``str``
     - ``OS.time``
     - Survival time column of ``-m``/``-mv``.
   * - ``--event-col``
     - ``str``
     - ``OS.status``
     - Event column of ``-m``/``-mv``: 0 = censored, any other value = event.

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
     - Additional covariates of the training set, merged with the features (they then enter the radiomic pipelines).
   * - ``--additional-validation``
     - ``TSV``
     - —
     - Additional covariates of the test set.

Clinical reference model (optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--clinical``
     - ``TSV``
     - —
     - Clinical covariates of the training set (``ptid`` column; can be the ``-m`` file). Enables the clinical reference models; the radiomic pipelines never use these covariates.
   * - ``--clinical-validation``
     - ``TSV``
     - —
     - Clinical covariates of the test set (required with ``--clinical``).
   * - ``--clinical-columns``
     - ``str``
     - —
     - Covariates of the clinical Cox model, listed explicitly (required with ``--clinical``).
   * - ``--clinical-ridge``
     - ``float``
     - ``0.0001``
     - Ridge penalty of the clinical Cox models.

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
   * - ``--fs-algorithm``
     - ``str``
     - ``lasso``
     - Feature selection applied: ``none``, ``vif``, ``univariate``, ``lasso`` or ``elasticnet``.
   * - ``--model``
     - ``str``
     - required
     - Survival model of the pipeline; its hyperparameters are tuned by the inner CV. Choices: ``CoxPH``, ``RSF``, ``GBS``, ``CWGB``, ``SSVM``.
   * - ``--fs-n-features-grid``
     - ``int``
     - ``5 10 20 30``
     - Candidate feature counts for ``univariate``, searched by the inner CV.
   * - ``--fs-alpha-grid``
     - ``float``
     - ``0.5 0.2 0.1 0.05 0.02``
     - Candidate penalties for ``lasso``/``elasticnet``, as fractions of the alpha_max of the data being fitted (recomputed on every fold).
   * - ``--vif-threshold``
     - ``float``
     - ``5.0``
     - VIF threshold of the ``vif`` selector.

Inner cross-validation (training set only, used to tune the model)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
     - Number of inner folds, stratified on the event.
   * - ``--inner-n-repeats``
     - ``int``
     - ``3``
     - Number of inner repetitions.
   * - ``-s`` / ``--search``
     - ``str``
     - ``RandomizedSearchCV``
     - Hyperparameter search strategy. Choices: ``GridSearchCV``, ``RandomizedSearchCV``.
   * - ``--n-iter``
     - ``int``
     - ``5``
     - Number of parameter settings sampled with ``RandomizedSearchCV``.

Evaluation on the test set
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--time-points``
     - ``float``
     - —
     - Times of the time-dependent AUC, in the units of ``--time-col`` (default: 25th/50th/75th percentile of the training event times). Must lie within the test follow-up.
   * - ``--tau``
     - ``float``
     - —
     - Truncation time of Uno's c-index (default: 90th percentile of the training follow-up). Must lie within the test follow-up.
   * - ``--n-bootstrap``
     - ``int``
     - ``2000``
     - Patient-level bootstrap resamples of the test set for the 95% confidence intervals.
   * - ``--archetypes``
     - flag
     - off
     - Archetype risk groups (see :ref:`surv_archetypes`).
   * - ``--archetype-grid``
     - ``MIN MAX N``
     - ``0.3 0.7 15``
     - Thresholds of the training sweep for the archetype groups: ``N`` values evenly spaced in [``MIN``, ``MAX``], with 0 < ``MIN`` < ``MAX`` < 1 (e.g. ``0.05 0.95 19``, steps of 0.05).
   * - ``--archetype-criterion``
     - ``logrank`` | ``hr-ci-low``
     - ``logrank``
     - How the threshold is chosen on the training sweep: smallest log-rank p, or largest lower bound of the 95% CI of the HR (high versus low risk). See :ref:`surv_archetypes`.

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
     - Show scikit-learn / scikit-survival warnings.

Outputs
-------

As :ref:`NESTOR_SURV <nestor_surv>`, for the single criterion ``prespecified`` (e.g. ``validation_metrics.tsv``, ``risk_scores.prespecified.tsv``).

Example
-------

.. code-block:: bash

   PYRAMID PILOT_SURV \
       -i data/training.features.tsv -m data/training.clinical.tsv \
       --validation data/validation.features.tsv -mv data/validation.clinical.tsv \
       -o results/PILOT_SURV -j parameters.SURV.json \
       --transformation scaler --fs-algorithm lasso --model CoxPH \
       --time-points 1 2 3 --tau 3 --archetypes --seed 1234 --threads 8
