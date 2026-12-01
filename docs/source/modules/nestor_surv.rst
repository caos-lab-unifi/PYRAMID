.. _nestor_surv:

NESTOR_SURV — Leakage-safe Survival Pipeline Search
===================================================

**NESTOR_SURV** brings the design of :ref:`NESTOR <nestor>` to time-to-event outcomes. It searches transformation × feature selection × survival model (CoxPH, random survival forest, gradient boosting survival, component-wise gradient boosting, fast survival SVM), each with its hyperparameters, on a **fixed training / test split**: every choice is made on the training set, and the test set is used once, at the end.

Usage
-----

.. code-block:: bash

   PYRAMID NESTOR_SURV -i TRAIN.tsv -m TRAIN_META.tsv \
       --validation TEST.tsv -mv TEST_META.tsv -o OUTPUT_DIR -j PARAMS.json [options]

``PYRAMID nestor-surv`` is equivalent.

Design
------

1. **Unsupervised cleaning, once, on the training set**: zero-variance columns and the Spearman pre-filter (\|r\| ≥ 0.9), as in NESTOR. Neither looks at the outcome. Columns that look like a row index stop the run (see :ref:`overview`).
2. **Pipelines.** Every step that is fitted on data — transformation, feature selection (VIF removal, univariate Cox ranking, Lasso / ElasticNet Cox), the survival model and its hyperparameters — is part of one scikit-learn pipeline, refitted on every inner fold.
3. **Inner cross-validation** on the training set, repeated K-fold stratified on the event indicator, scored by Harrell's c-index.
4. **Selection** by mean inner c-index: ``top1`` / ``top5`` / ``top10`` (ensemble of the top 1/5/10% of the completed pipelines, at least one; the members' risks are standardised and averaged, see below), ``one-se`` (simplest pipeline within one SE of the best, same rule as NESTOR) and optionally ``best``. One criterion is pre-specified as primary (``--primary-criterion``, default ``top1``).
5. **Test evaluation**, once, of each selected model.

Risk direction
~~~~~~~~~~~~~~

The direction of the risk score is a property of the model, never estimated from data: risk = ``predict(X)``, multiplied by −1 when scikit-survival flags that ``predict`` returns a time-scale score (fast survival SVM with ``rank_ratio < 1``). No c-index is ever flipped after the fact.

Ensembles and training risk
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The members of an ensemble are combined by standardising each member's risk with the mean and SD of its own **out-of-fold (OOF)** training risk, then averaging with equal weights. OOF training risk (K-fold on the training set, each member refitted per fold) is used for everything that needs a training-set risk: the archetype quartiles, the clinical + radiomic model and the HR scale. In-sample training risk of flexible models is overfitted and is not used.

One-SE complexity classes
~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 10 90
   :header-rows: 1

   * - Class
     - Models
   * - 1
     - CoxPH, fast survival SVM (linear)
   * - 2
     - Component-wise gradient boosting (linear base learners)
   * - 4
     - Random survival forest, gradient boosting survival (trees)

With ``--one-se-simplicity features`` the class is not used. The whole band is written to ``tables/one_se_band.tsv``.

Test-set metrics
~~~~~~~~~~~~~~~~

For each criterion: Harrell's c-index, Uno's c-index truncated at ``--tau``, time-dependent AUC at ``--time-points``, and the hazard ratio per 1 SD of the training OOF risk (the SD is fixed on the training set and applied to the test risk). All metrics have a patient-level bootstrap 95% CI (``--n-bootstrap``). ``--time-points`` and ``--tau`` must lie within the test follow-up.

Clinical reference model
~~~~~~~~~~~~~~~~~~~~~~~~

With ``--clinical``, ``--clinical-validation`` and ``--clinical-columns``, NESTOR_SURV also fits on the training set a Cox model with the clinical covariates only and a clinical + radiomic-score model (ridge penalty ``--clinical-ridge``). The c-index differences against the radiomic model are computed by a **paired** bootstrap on the same resampled test patients (``validation_comparisons.tsv``). The clinical covariates never enter the radiomic pipelines; to add covariates to the features, use ``--additional``.

.. _surv_archetypes:

Archetype risk groups
~~~~~~~~~~~~~~~~~~~~~

With ``--archetypes``, patients are split into risk groups by archetypal analysis on OOF training risk:

* in the feature space of the selected model, the archetype of the bottom and of the top OOF-risk quartile of the training set is computed. With one archetype per group, archetypal analysis reduces to the group centroid, which is computed directly (no extra dependency);
* every patient is projected on the axis between the two archetypes (high-risk weight from 0 to 1);
* the threshold on the high-risk weight is chosen by a sweep on the **training set only** (by default 15 thresholds between 0.3 and 0.7; ``--archetype-grid MIN MAX N`` sets another sweep), more than 10 patients per group. For every threshold the log-rank p and the HR (high versus low risk, univariate Cox) with its 95% CI are computed and written to ``tables/archetypes/archetype_threshold.<criterion>.tsv`` (one file per selection criterion, e.g. ``top1``). The threshold is the one with the smallest log-rank p (``--archetype-criterion logrank``, default) or the one with the largest lower bound of the 95% CI of the HR (``--archetype-criterion hr-ci-low``: it favours a split whose HR is both large and precise, so very small groups, which give wide intervals, are penalised). If the chosen threshold is the first or the last value of the sweep, a warning is written to the log: the optimum may lie outside the sweep, which can then be widened;
* the test patients are projected once and split into High / Low risk; Kaplan-Meier curves, log-rank test and HR are computed on the test set.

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

Search space
~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--transformations``
     - ``str``
     - all
     - Transformations to explore. Choices: ``none``, ``scaler``, ``normalize``, ``mixture``, ``robust``, ``yeo-johnson``, ``box-cox``, ``quantile-uniform``, ``quantile-normal``.
   * - ``--fs-algorithms``
     - ``str``
     - all
     - Feature selection explored: ``none``, ``vif`` (iterative VIF removal), ``univariate`` (top-k univariate Cox c-index), ``lasso``, ``elasticnet`` (penalised Cox).
   * - ``--models``
     - ``str``
     - all
     - Survival models explored. Choices: ``CoxPH``, ``RSF``, ``GBS``, ``CWGB``, ``SSVM``.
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

Inner cross-validation and selection (training set only)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
   * - ``--selection-criteria``
     - ``str``
     - ``top1 top5 top10 one-se``
     - Selection criteria, by mean inner c-index: ``top1``/``top5``/``top10`` (ensemble of the top 1/5/10% of the completed pipelines), ``one-se`` (simplest pipeline within one SE of the best), ``best`` (single best pipeline).
   * - ``--primary-criterion``
     - ``str``
     - ``top1``
     - Pre-specified primary criterion (flagged in the outputs). Choices: ``best``, ``top1``, ``top5``, ``top10``, ``one-se``.
   * - ``--one-se-simplicity``
     - ``str``
     - ``complexity``
     - Which candidate of the one-SE band is the simplest. ``complexity``: model complexity class first, then number of features; ``features``: number of features only. The band is the same for both (see :ref:`one_se_rule`).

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

.. _surv_json:

Hyperparameter JSON
-------------------

One grid per survival model: ``parameters_RF`` (random survival forest), ``parameters_GB`` (gradient boosting survival), ``parameters_CWGB`` (component-wise gradient boosting), ``parameters_SSVM`` (fast survival SVM) and, optionally, ``parameters_CoxPH``. Each key is a parameter of the corresponding scikit-survival estimator, each value the list of values searched. The ``parameters.SURV.json`` shipped with the repository can be used as a starting point; a minimal example:

.. code-block:: json

   {
     "parameters_RF": {
       "n_estimators": [50, 100, 200],
       "max_depth":    [3, 5, null],
       "min_samples_split": [5, 10]
     },
     "parameters_GB": {
       "n_estimators":   [50, 100],
       "learning_rate":  [0.05, 0.1],
       "max_depth":      [2, 3]
     },
     "parameters_CWGB": {
       "n_estimators":  [50, 100, 200],
       "learning_rate": [0.05, 0.1]
     },
     "parameters_SSVM": {
       "alpha": [0.5, 1.0, 5.0],
       "rank_ratio": [0.0, 0.5, 1.0]
     }
   }

Outputs
-------

Every table is written in ``tables/``, every figure in ``plots/``; ``environment.txt`` stays in the output folder.

.. list-table::
   :widths: 45 55
   :header-rows: 1

   * - File (``tables/``)
     - Description
   * - ``validation_metrics.tsv``
     - Main result: test metrics of every criterion with 95% CI.
   * - ``validation_comparisons.tsv``
     - Paired bootstrap comparisons with the clinical models (with ``--clinical``).
   * - ``selection.<criterion>.tsv``
     - Pipelines selected by each criterion.
   * - ``one_se_band.tsv``
     - Every pipeline of the one-SE band, with complexity class and number of features.
   * - ``risk_scores.<criterion>.tsv``
     - Test risk score of each patient (and archetype weights / group with ``--archetypes``).
   * - ``train_oof_risk.<criterion>.tsv``
     - OOF training risk of each patient.
   * - ``risk_groups.tsv``
     - HR per SD, archetype threshold and the rule that chose it (``aa_criterion``), group sizes and log-rank test per criterion; column ``primary`` marks the primary criterion.
   * - ``clinical_model.tsv``
     - Coefficients of the clinical models (with ``--clinical``).
   * - ``archetypes/archetype_threshold.<criterion>.tsv``
     - Training sweep of the threshold: group sizes, log-rank p and HR (high versus low) with 95% CI for every threshold.
   * - ``selected/<pipeline>/tuning.tsv``, ``model_weights.tsv``
     - Inner-CV tuning results and final-model weights of each selected pipeline.
   * - ``candidate_pool.tsv``
     - Every pipeline explored, inner scores only.
   * - ``full_pool_validation_risk.tsv``, ``full_pool_validation_ptid.tsv``
     - Test risk of every pipeline. Descriptive only, never used for selection.
   * - ``search_space_effective.tsv``, ``failures.tsv``
     - Pipelines declared vs completed; every failed fit with its reason (failures never stop the run).
   * - ``dropped_patients.tsv``, ``removed.constant.txt``, ``removed.spearman.txt``
     - Patients removed on loading; features removed by the unsupervised cleaning.

.. list-table::
   :widths: 45 55
   :header-rows: 1

   * - Folder (``plots/``)
     - Content
   * - ``validation/``
     - Forest plots of Harrell's / Uno's c-index and of the hazard ratios across criteria; time-dependent AUC.
   * - ``archetypes/``
     - Kaplan-Meier curves (binary groups and risk intensity), archetype-space scatter, training threshold sweep.
   * - ``pool/``
     - Inner c-index by pipeline component; test vs inner c-index (descriptive only).
   * - ``selected/<pipeline>/``
     - Tuning, feature selection and final-model weights.

Example
-------

.. code-block:: bash

   PYRAMID NESTOR_SURV \
       -i data/training.features.tsv -m data/training.clinical.tsv \
       --validation data/validation.features.tsv -mv data/validation.clinical.tsv \
       --time-col OS.time --event-col OS.status \
       -o results/NESTOR_SURV -j parameters.SURV.json \
       --search RandomizedSearchCV --n-iter 5 --inner-n-splits 3 --inner-n-repeats 3 \
       --selection-criteria top1 top5 top10 one-se --primary-criterion top1 \
       --time-points 1 2 3 --tau 3 --n-bootstrap 2000 --archetypes \
       --seed 1234 --threads 20 2>&1 | tee results/NESTOR_SURV.log
