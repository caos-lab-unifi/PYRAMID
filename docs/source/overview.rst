.. _overview:

Overview
========

PYRAMID is a single command-line program (``PYRAMID``) that dispatches work to a set of modules. Each module lives under the ``PYRAMID/`` package directory and is invoked as ``PYRAMID <MODULE> [options]``.

PYRAMID works on quantitative imaging features extracted with `PyRadiomics <https://pyradiomics.readthedocs.io>`_, an open-source Python package for the extraction of standardised radiomics features from medical images. The expected input is a PyRadiomics feature matrix in TSV format, where each row represents a patient and each column a radiomic feature. PYRAMID does not perform image segmentation or feature extraction; it takes over immediately after, covering the path from raw feature matrix to trained and validated models.

Modules
-------

The modules fall into two groups.

**Leakage-safe pipelines** (recommended). The whole pipeline — transformation, class-imbalance resampling, feature selection, model and hyperparameters — is fitted inside the inner cross-validation of the training data. Candidates are ranked and selected on inner-CV scores only; the held-out data are used once, at the end, to evaluate the selected model. These modules give performance estimates that are not biased by selection.

.. list-table::
   :widths: 20 20 60
   :header-rows: 1

   * - Module
     - Task
     - What it does
   * - :ref:`NESTOR <nestor>`
     - Classification
     - Searches the full space of transformations × samplers × feature-selection algorithms × classifiers. Evaluation by nested cross-validation or on a fixed, independent validation set.
   * - :ref:`PILOT <pilot>`
     - Classification
     - Same design for one fully pre-specified pipeline (one transformation, one sampler, one feature-selection algorithm, one classifier); the inner CV only tunes its hyperparameters.
   * - :ref:`NESTOR_SURV <nestor_surv>`
     - Survival
     - Searches transformations × feature-selection algorithms × survival models (CoxPH, RSF, GBS, CWGB, SSVM) on a fixed training/test split.
   * - :ref:`PILOT_SURV <pilot_surv>`
     - Survival
     - Same design for one fully pre-specified survival pipeline (one transformation, one feature-selection algorithm, one survival model); the inner CV only tunes its hyperparameters.

**Standalone modules**. Each stage of the pipeline is also available on its own, for exploration or to plug PYRAMID into an existing workflow:

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Module
     - What it does
   * - :ref:`DaTrax <datrax>`
     - Data transformation / scaling, with matched transformation of a validation set.
   * - :ref:`SLIC <slic>`
     - Class-imbalance resampling (SMOTE, ADASYN, SMOTETomek, SMOTEENN, AllKNN, CNN, RENN).
   * - :ref:`FS <fs>`
     - Flat-CV feature-selection benchmark: one or more algorithms, optionally their consensus, evaluated against a fixed set of classifiers.
   * - :ref:`HyPerTune <hypertune>`
     - Hyperparameter tuning (Grid or Randomized search) of the classifiers in a JSON file, for each feature subset written by FS.
   * - :ref:`PREDICT <predict>`
     - Evaluation of the HyPerTune models on an independent validation set.
   * - :ref:`ENSEMBLE <ensemble>`
     - Ensemble of the top-performing pipelines by averaging their probabilities.

.. warning::

   When standalone modules are chained (e.g. FS → HyPerTune → PREDICT), each
   step is fitted on the whole training set and choices are made on its
   cross-validation results. The cross-validation scores reported along the way
   are therefore optimistic; only the evaluation on an independent validation
   set (PREDICT, ENSEMBLE) is unbiased. To estimate performance from the
   training data alone, use NESTOR / NESTOR_SURV.

**Results explorer**. :ref:`VIEWER <viewer>` opens the results of NESTOR and NESTOR_SURV in the browser (every pipeline and the selected models, with curves, metrics, calibration, confusion matrices and selected features; for time-to-event tasks, C-index, time-dependent AUC, clinical comparison and Kaplan-Meier curves of the risk groups), from a bundle of aggregate results that can be shared.

Project layout
--------------

.. code-block:: text

   PYRAMID/                    ← repository root
   ├── pyproject.toml          ← package metadata, pinned dependencies
   ├── requirements-lock.txt   ← full reference environment
   ├── scripts/                ← manuscript scripts and figures (see :ref:`reproducing`)
   ├── tests/                  ← test suite (pytest)
   └── PYRAMID/                ← Python package
       ├── PYRAMID.py          ← entry point, argument parsing
       ├── _engine/
       │   ├── engine.py       ← shared engine of NESTOR and PILOT
       │   └── surv_engine.py  ← shared engine of NESTOR_SURV and PILOT_SURV
       ├── NESTOR/
       ├── PILOT/
       ├── NESTOR_SURV/
       ├── PILOT_SURV/
       ├── DaTrax/
       ├── SLIC/
       ├── FS/
       ├── HyPerTune/
       ├── PREDICT/
       ├── ENSEMBLE/
       └── VIEWER/             ← results explorer (bundle export + Streamlit app)

Choosing a module
-----------------

.. code-block:: text

   Classification                         Survival (time-to-event)
   ──────────────                         ────────────────────────
   Search the pipeline space?             Search the pipeline space?
     yes → NESTOR                           yes → NESTOR_SURV
     no, pipeline pre-specified → PILOT     no, pre-specified → PILOT_SURV

   Exploration / custom workflows:
   DaTrax → SLIC → FS → HyPerTune → PREDICT → ENSEMBLE

   Explore the results of NESTOR / NESTOR_SURV in the browser → VIEWER

NESTOR is the module used to produce the results of the PYRAMID manuscript. Its outputs include, for each selection criterion (``top1``, ``top5``, ``top10``, ``one-se``), the selected pipeline(s), the held-out predictions and clinical metrics with patient-level bootstrap 95% confidence intervals.

Standalone entry points
-----------------------

Each standalone module can be invoked independently, provided its expected inputs are available. There is no requirement to use PYRAMID to produce them: any conformant TSV prepared externally is a valid starting point. For example, a feature matrix normalised elsewhere can be fed directly to SLIC or FS, and a feature list selected with a third-party tool can be passed to HyPerTune.

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Module
     - Minimum standalone input
   * - **DaTrax**
     - Raw feature TSV (``ptid`` column, numeric features).
   * - **SLIC**
     - Feature TSV (e.g. ``train.transformed.tsv`` from DaTrax, or any conformant TSV) and label.
   * - **FS**
     - Feature TSV (optionally transformed and/or resampled) with label column, or a separate metadata TSV containing it.
   * - **HyPerTune**
     - Training feature TSV and a feature-selection table (as written by FS).
   * - **PREDICT**
     - Serialised model(s) from HyPerTune (``.sav``) and a validation feature TSV.
   * - **ENSEMBLE**
     - Serialised model(s) from HyPerTune (``.sav``) and a validation feature TSV.

Input file conventions
----------------------

All feature matrices are **tab-separated values (TSV)** with the following conventions:

* The first column must be named ``ptid`` and contain unique patient identifiers.
* Feature columns must be numeric.
* Columns whose names contain ``extraction_ID`` or ``diagnostics`` are silently dropped on load.
* Metadata files (class labels, survival times) are separate TSV files, also identified by ``ptid``.
* Training and validation/test sets must not share patients.

.. warning::

   **Remove row-index columns before running.** A CSV written with row names and
   read back (e.g. ``read.csv`` in R, which names that column ``X``, or pandas,
   which names it ``Unnamed: 0``) gains an integer column that is not a feature.
   If the rows follow the patient IDs, and the IDs follow time of enrolment, this
   column carries information about the outcome and can be selected as a
   "feature". NESTOR_SURV and PILOT_SURV refuse to run when a column looks like a
   row index (a name such as ``X``, ``Unnamed: 0`` or ``index``, or a strictly
   increasing integer column in ``ptid`` order); for the other modules, check
   the input yourself.

Command-line conventions
------------------------

* Values shown in brackets in ``--help`` (e.g. ``[5]``) are the defaults used when the flag is omitted.
* ``-i / --input`` always refers to the **training** feature matrix.
* ``--validation`` refers to the **validation / test** feature matrix (long form only: in NESTOR, PILOT, NESTOR_SURV and PILOT_SURV, ``-v`` means ``--verbose``; in ENSEMBLE ``-v`` is still accepted as a short form of ``--validation``).
* ``-o / --output`` is the output directory: it is created if it does not exist, and every module refuses to run if it exists and is not empty.
* ``--seed`` fixes cross-validation splits and stochastic algorithms; with the same seed, the same input and the same environment (:ref:`installation`), a run is reproducible.

Pipeline components
-------------------

The names below are the values accepted on the command line (``--transformations``, ``--samplers``, ``--fs-algorithms``, ``--models``) and the classifier families of the parameters JSON. Every step is fitted inside the cross-validation folds.

.. list-table:: Classification (NESTOR and PILOT)
   :header-rows: 1
   :widths: 18 82

   * - Step
     - Components
   * - Transformation
     - ``none``; ``scaler`` (standardization); ``normalize`` (min-max scaling to [0, 1]); ``mixture`` (standardization, then min-max); ``robust`` (median and interquartile range, ``--robust-parameter``); ``yeo-johnson``; ``box-cox``; ``quantile-uniform``; ``quantile-normal``
   * - Resampling
     - ``none``; over-sampling: ``SMOTE``, ``ADASYN``; combined: ``SMOTETomek``, ``SMOTEEN``; under-sampling: ``AllKNN``, ``CNN`` (condensed nearest neighbour), ``RENN`` (repeated edited nearest neighbours)
   * - Feature selection
     - filter: ``ANOVA`` (F-score), ``MI`` (mutual information), top k features with k tuned in the inner CV; embedded: ``Lasso``, ``ElasticNet`` (penalized logistic regression, penalty tuned in the inner CV); wrapper: recursive feature elimination with cross-validation ``RFECV_LR``, ``RFECV_LR_L1``, ``RFECV_LR_L2``, ``RFECV_LR_EN``, ``RFECV_Perceptron``, ``RFECV_SVM``, ``RFECV_RF``, ``RFECV_GB``; clustering: ``Agglomerative`` (``--fs-features-per-cluster`` features per cluster); consensus of the selected algorithms (``--fs-consensus``)
   * - Classifier
     - logistic regression (``LogisticRegression_l1``, ``_l2``, ``_elasticnet``); support vector machine (``SupportVectorMachine_linear``, ``_rbf``, ``_sigmoid``, ``_mixed``); ``Perceptron_l1``, ``_l2``, ``_elasticnet`` (probabilities from ``CalibratedClassifierCV``); ``RandomForestClassifier``; ``GradientBoost``; ``DecisionTreeClassifier``; ``KNeighborsClassifier``; ``GaussianNB``
   * - Hyperparameter search
     - ``GridSearchCV`` or ``RandomizedSearchCV`` (``--search``), over the grids of the parameters JSON

.. list-table:: Survival (NESTOR_SURV, PILOT_SURV)
   :header-rows: 1
   :widths: 18 82

   * - Step
     - Components
   * - Transformation
     - the same as for classification
   * - Feature selection
     - ``none``; ``vif`` (iterative removal of the feature with the highest variance inflation factor, ``--vif-threshold``); ``univariate`` (top k features by univariate Cox concordance, k tuned in the inner CV); ``lasso``, ``elasticnet`` (penalized Cox, penalty tuned in the inner CV as a fraction of the largest useful penalty of the data being fitted)
   * - Survival model
     - ``CoxPH`` (Cox proportional hazards); ``RSF`` (random survival forest); ``GBS`` (gradient-boosted survival trees); ``CWGB`` (component-wise gradient boosting); ``SSVM`` (fast survival support vector machine)
   * - Hyperparameter search
     - ``GridSearchCV`` or ``RandomizedSearchCV`` (``--search``), over the grids of the parameters JSON

Logging
-------

All modules print timestamped messages to standard output using a uniform format:

.. code-block:: text

   [DD/MM/YYYY HH:MM:SS][Message]  normal progress
   [DD/MM/YYYY HH:MM:SS][Warning]  non-fatal issue; execution continues
   [DD/MM/YYYY HH:MM:SS][Error]    fatal issue; the program exits with code 1

To keep a log file, redirect the output, e.g. ``PYRAMID NESTOR ... 2>&1 | tee run.log``.
