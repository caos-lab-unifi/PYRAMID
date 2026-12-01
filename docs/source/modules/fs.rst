.. _fs:

FS — Feature Selection
======================

**FS** runs one or more feature-selection algorithms on a training dataset, writes the ranked feature list of each algorithm and benchmarks a fixed set of 12 classifiers with flat cross-validation. With ``--fs-consensus`` it also searches for **consensus** feature subsets supported by several algorithms (this replaces the former FeatX module). The output table ``FS.results.tsv`` is the input of :ref:`hypertune`.

.. note::

   FS is a standalone, exploratory module: every algorithm is fitted on the whole
   training set and the cross-validation scores it reports are not independent
   of the selection. Inside :ref:`NESTOR <nestor>` and :ref:`PILOT <pilot>` the
   same algorithms (and the consensus) are refitted within each inner fold.

Usage
-----

.. code-block:: bash

   PYRAMID FS -i TRAIN.tsv -o OUTPUT_DIR -l LABEL --fs-algorithms ALG1 [ALG2 ...] [options]

   # with consensus
   PYRAMID FS -i TRAIN.tsv -o OUTPUT_DIR -l LABEL --fs-algorithms ALG1 ALG2 ALG3 --fs-consensus [options]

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
     - Training feature matrix (``ptid`` column), optionally transformed / resampled; it may contain the label column.
   * - ``-o`` / ``--output``
     - ``DIR``
     - Output directory; must not exist or be empty.
   * - ``-l`` / ``--label``
     - ``str``
     - Name of the binary label column (in ``-i`` or in ``-m``).
   * - ``--fs-algorithms``
     - ``str``
     - One or more feature-selection algorithms (see :ref:`fs_algorithms`).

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
     - Metadata TSV with the label, if it is not a column of ``-i``.
   * - ``--additional``
     - ``TSV``
     - —
     - Additional covariates (``ptid`` column), merged with the features before selection.

Consensus parameters (used only with --fs-consensus)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--fs-consensus``
     - flag
     - off
     - Also search for a consensus feature subset across ``--fs-algorithms`` (at least 2 algorithms; see :ref:`fs_consensus`).
   * - ``--n-max-allowed-features``
     - ``int``
     - ``20``
     - Maximum number of features in a consensus subset.
   * - ``--rank``
     - ``int``
     - ``20``
     - Largest rank threshold swept: a feature counts as supported by an algorithm when it is within this rank of that algorithm's list. Swept from 2 to this value.
   * - ``--supporting-algorithm``
     - ``int``
     - ``3``
     - Largest number of supporting algorithms swept: a subset contains the features supported by at least N algorithms, N swept from 2 to this value (one ``suppN/`` folder each).
   * - ``--threshold``
     - ``float``
     - ``0.6``
     - Minimum cross-validated score (``--metric``) that at least 3 of the 12 classifiers must reach for a rank threshold to be retained.

Evaluation parameters
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--metric``
     - ``str``
     - ``f1``
     - Metric used to score RFECV / Lasso / ElasticNet and to filter the consensus subsets. Choices: ``f1``, ``precision``, ``recall``, ``roc_auc``, ``average_precision``, ``balanced_accuracy``.
   * - ``--n-splits``
     - ``int``
     - ``5``
     - Number of folds of the repeated stratified K-fold.
   * - ``--n-repeats``
     - ``int``
     - ``5``
     - Number of repeats of the repeated stratified K-fold.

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

Preprocessing — Spearman correlation filter
-------------------------------------------

Before any algorithm runs, FS performs a mandatory correlation pre-filter:

1. A pairwise Spearman correlation matrix of all input features is computed and saved as ``Correlation_matrix.pdf``.
2. From every group of features with pairwise \|Spearman r\| ≥ 0.9 one representative is kept; the removed features are listed in ``removed.spearman.txt``.
3. The filtered matrix (with the label column) is written to ``train.sampled.filtered.tsv``. All algorithms run on it.

.. _fs_algorithms:

Algorithms
----------

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Name
     - Description
   * - ``ANOVA``
     - ANOVA F-test; keeps the features whose F statistic exceeds the 90th percentile of the F(1, n − 1) distribution.
   * - ``MI``
     - Mutual information; keeps the top 10% of features by MI score.
   * - ``RFECV_LR``
     - Recursive feature elimination with cross-validation (RFECV), logistic regression.
   * - ``RFECV_LR_L1`` / ``RFECV_LR_L2`` / ``RFECV_LR_EN``
     - RFECV with L1-, L2- or elastic-net-penalised logistic regression.
   * - ``RFECV_Perceptron``
     - RFECV with a Perceptron.
   * - ``RFECV_RF``
     - RFECV with a random forest.
   * - ``RFECV_GB``
     - RFECV with gradient boosting.
   * - ``RFECV_SVM``
     - RFECV with a linear support vector machine.
   * - ``Lasso``
     - L1-penalised logistic regression; the regularisation strength is chosen by ``GridSearchCV`` over 50 log-spaced values (1e-5 to 1e5). Features with non-zero coefficients are kept.
   * - ``ElasticNet``
     - As ``Lasso``, with elastic-net penalty (``l1_ratio = 0.5``).
   * - ``Agglomerative``
     - Patients are clustered on the standardised features; the number of clusters is chosen by silhouette (every cluster with at least 10 patients), and each cluster keeps the 5 features with the largest absolute Cohen's d not already taken by another cluster. Same selector as in NESTOR.

RFECV, Lasso and ElasticNet use a repeated stratified K-fold (``--n-splits`` × ``--n-repeats``) scored with ``--metric``.

Classifier benchmark
--------------------

The 12 classifiers below are evaluated with the same cross-validation on all the Spearman-filtered features (``ML_all_features.tsv``) and, with ``--fs-consensus``, on every consensus subset: random forest, logistic regression (L2, L1, elastic net), SVM (linear, RBF, sigmoid), Gaussian naive Bayes, k-nearest neighbours, decision tree, Perceptron and gradient boosting. Accuracy, precision, recall, F1 and ROC-AUC are reported.

.. _fs_consensus:

Consensus (``--fs-consensus``)
------------------------------

1. For every number of supporting algorithms *N* from 2 to ``--supporting-algorithm`` and every rank threshold *R* from 2 to ``--rank``, the candidate subset contains the features ranked within the top *R* by at least *N* algorithms.

   *Example*: with 5 algorithms, *N* = 3 and *R* = 10, a feature must be in the top 10 of at least 3 of the 5 lists.
2. Subsets with at least 2 features and fewer than ``--n-max-allowed-features`` are evaluated with the 12 classifiers.
3. A rank threshold is retained only if at least 3 classifiers reach ``--threshold`` on ``--metric``; between consecutive thresholds, the one with more classifiers above its own 75th percentile is preferred.
4. The retained subset of each *N* is written to ``suppN/results.parameters.selected.tsv`` and added to ``FS.results.tsv`` as a ``supporting_algorithm_N`` column.

.. tip::

   A larger *N* gives a more conservative, smaller feature set; a smaller ``--rank``
   restricts the consensus to features ranked very high by each algorithm.

Outputs
-------

**Preprocessing and summary**

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - File
     - Description
   * - ``FS.results.tsv``
     - One ``rank_<algorithm>`` column per algorithm (and one ``supporting_algorithm_N`` column per consensus level). Input of :ref:`hypertune`.
   * - ``ML_all_features.tsv``
     - Cross-validated metrics of the 12 classifiers on all the Spearman-filtered features.
   * - ``Correlation_matrix.pdf``
     - Spearman correlation heatmap of the input features.
   * - ``removed.spearman.txt``
     - Features removed by the Spearman filter.
   * - ``train.sampled.filtered.tsv``
     - Feature matrix after the Spearman filter, with the label column.

**Per algorithm**

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - File
     - Description
   * - ``<ANOVA|MI>.selection.pdf``, ``<ANOVA|MI>.top.pdf``
     - Score distribution and selected features.
   * - ``<estimator>.total.pdf``, ``<estimator>.optimal.pdf``
     - RFECV score curve (all feature counts; zoom on the optimum).
   * - ``coefficients.<Lasso|ElasticNet>.pdf``
     - Coefficient path.
   * - ``grid_results.<Lasso|ElasticNet>.pdf``
     - Cross-validated score against the regularisation strength.
   * - ``nonzero.<Lasso|ElasticNet>.pdf``
     - Non-zero coefficients at the selected strength.
   * - ``AgglomerativeClustering.silhouette.pdf``, ``.top.pdf``, ``.heatmap.distribution.pdf``
     - Silhouette by number of clusters, top features per cluster (Cohen's d), per-cluster mean heatmap.

**Consensus** (``--fs-consensus``, one folder ``suppN/`` per number of supporting algorithms)

.. list-table::
   :widths: 45 55
   :header-rows: 1

   * - File
     - Description
   * - ``suppN/FSS_dataframe_<R>.tsv``, ``suppN/heatmap_<R>.pdf``
     - Feature × algorithm rank matrix (missing ranks = 9999) and clustermap of the subset at rank threshold *R*.
   * - ``suppN/FSS_dataframe.tsv``
     - All the rank thresholds of this level, concatenated.
   * - ``suppN/results.parameters.tsv``, ``suppN/violin.pdf``
     - Metrics of the 12 classifiers at every rank threshold, with ``parameter`` (*R*) and ``n_features``.
   * - ``suppN/results.parameters.selected.tsv``
     - Subset retained for this level.

Example
-------

.. code-block:: bash

   # ANOVA and RFECV with logistic regression
   PYRAMID FS \
       -i results/DaTrax/train.transformed.tsv -l label \
       -o results/FS \
       --fs-algorithms ANOVA RFECV_LR \
       --n-splits 5 --n-repeats 5 --seed 42

   # Consensus of five algorithms, at most 10 features
   PYRAMID FS \
       -i results/DaTrax/train.transformed.tsv -l label \
       -o results/FS_consensus \
       --fs-algorithms ANOVA MI Lasso RFECV_LR RFECV_RF --fs-consensus \
       --supporting-algorithm 3 --rank 20 --n-max-allowed-features 10 \
       --metric roc_auc --threads 16 --seed 42
