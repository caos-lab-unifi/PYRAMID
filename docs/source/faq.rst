.. _faq:

FAQ & Troubleshooting
=====================

General
-------

**Which module should I use?**

To estimate how well a radiomics model performs, use :ref:`NESTOR <nestor>` (classification) or :ref:`NESTOR_SURV <nestor_surv>` (survival); use PILOT / PILOT_SURV when the pipeline is fixed in advance. The standalone modules are meant for exploration and custom workflows (see :ref:`overview`).

**The output folder already exists. PYRAMID refuses to run.**

Every module requires the output directory to be **empty** or non-existent, to avoid overwriting results. Pass a new path with ``-o`` or remove the existing directory.

**Module names seem to be case-sensitive.**

They are not: ``PYRAMID nestor``, ``PYRAMID Nestor`` and ``PYRAMID NESTOR`` are equivalent; the survival pipelines also accept ``nestor-surv`` and ``pilot-surv``.

**My results differ from a colleague's run with the same data and seed.**

Check that both environments match the pinned versions (:ref:`installation`); ``environment.txt`` in the output folder of NESTOR, PILOT, NESTOR_SURV and PILOT_SURV lists the versions used. A different ``numpy``, ``scipy`` or ``scikit-learn`` can change the numbers.

**I get a ``ptid column not found`` warning and the run continues. Is that OK?**

Some standalone modules (SLIC, HyPerTune, PREDICT) fall back to reading the TSV without a ``ptid`` column, e.g. the output of SLIC, whose synthetic samples have no identifier. This is fine as long as no metadata or additional file has to be matched by ``ptid``.

Data preparation
----------------

**What should the input TSV look like?**

.. code-block:: text

   ptid    feature_1    feature_2    ...
   P001    0.12         3.45         ...
   P002    1.78         2.01         ...

* Tab-separated, first column named ``ptid``.
* All feature columns numeric.
* Columns containing ``extraction_ID`` or ``diagnostics`` in their names are dropped automatically.

**NESTOR_SURV stops with "Column(s) that look like a row index".**

The feature file contains a row-index column (``X`` from R's ``read.csv``, ``Unnamed: 0`` from pandas, or an integer column increasing with ``ptid``). Remove it and write the file without row names (``write.table(..., row.names = FALSE)`` in R, ``to_csv(..., index=False)`` in pandas). See the warning in :ref:`overview`.

**My feature matrix has NaN values. What happens?**

Rows with missing values are dropped on loading. NESTOR, PILOT, NESTOR_SURV and PILOT_SURV list every dropped patient, with the reason, in ``dropped_patients.tsv``.

**Can I add clinical covariates alongside radiomic features?**

Yes: ``--additional`` (and ``--additional-validation``) merges a second TSV on ``ptid`` with the features, so the covariates enter the pipelines like any other feature. To compare against a separate clinical model instead, NESTOR_SURV and PILOT_SURV offer ``--clinical`` (:ref:`nestor_surv`).

NESTOR and PILOT
----------------

**The run is very long.**

The number of pipelines is transformations × samplers × feature-selection algorithms × classifiers, each tuned over the inner cross-validation (and, without ``--validation``, repeated for every outer fold). Restrict the search space (``--transformations``, ``--samplers``, ``--fs-algorithms``, fewer classifiers in the JSON), use ``RandomizedSearchCV`` with a small ``--n-iter``, or increase ``--threads``. RFECV-based selectors are the most expensive.

**Some pipelines failed. Is the run still valid?**

Yes. Failures (e.g. a sampler that cannot run on a very small minority class, or a selector that keeps no feature) are recorded in ``failures.tsv`` and ``search_space_effective.tsv`` and never stop the run; selection uses the pipelines that completed.

**Which selection criterion should I report?**

Pre-specify one before looking at the held-out results (e.g. ``top1``) and report the others as sensitivity analyses. All criteria use inner-CV scores only.

DaTrax
------

**Which transformation should I choose?**

As a starting point, ``scaler`` (Z-score) suits most algorithms. For highly skewed features, ``yeo-johnson`` or ``quantile-normal`` may help; ``robust`` limits the influence of outliers. NESTOR can also explore all transformations and choose on inner-CV scores.

**Why are some features dropped after transformation?**

With a validation set, only the columns present in **both** matrices are kept. With ``box-cox``, constant columns are dropped, since the transform is not defined for them.

SLIC
----

**SLIC stops with an error about the minority class.**

The minority class is too small for the algorithm. The number of neighbours is already reduced automatically; if the resampling still fails, or ADASYN has nothing to generate, try ``SMOTE`` with a lower ``--neighbors``, or an under-sampling algorithm.

FS
--

**RFECV takes a very long time.**

RFECV is the most expensive step. Reduce ``--n-repeats`` or ``--n-splits``, increase ``--threads``, or restrict ``--fs-algorithms``.

**The consensus returns no feature subset.**

Increase ``--rank`` or ``--n-max-allowed-features``, or lower ``--threshold``; the consensus is conservative by design (see :ref:`fs_consensus`).

HyPerTune
---------

**No models are saved.**

All models scored below ``--threshold``; they are listed in ``discarded_results_<column>.tsv``. Lower the threshold or broaden the grids in the JSON file.

**What is the format of the JSON parameter file?**

See :ref:`hypertune_json`: one ``parameters_<Classifier>`` entry per classifier, with the classifier names listed in :ref:`nestor`.

ENSEMBLE
--------

**ENSEMBLE exits because the ``prob`` column is missing.**

The input must be an ``ensemble_export.*.tsv`` written by NESTOR, PILOT or PREDICT, which contains the validation probabilities of every model.

**ENSEMBLE says the models refer to different samples.**

The rows were evaluated on different patients, e.g. different outer folds of a nested cross-validation. ENSEMBLE combines models evaluated on the same validation set, such as the fixed-validation output of NESTOR or PILOT, or PREDICT.

**The ensemble ROC-AUC is lower than the best individual model.**

This can happen when the models have heterogeneous performance. Do **not** choose the models to combine by their validation performance: that uses the validation set for selection and makes the result optimistic. Choose them by their CV score (``inner_score``), for example with a smaller criterion (``top1`` instead of ``top10``), or use ``--ensemble-weighting linear`` / ``softmax``.

Survival
--------

**Time-dependent AUC or Uno's c-index cannot be computed.**

``--time-points`` and ``--tau`` must lie within the follow-up of the test set, and the test set must contain events before those times. Choose times shorter than the maximum test follow-up (e.g. 1, 2, 3 years when the test follow-up reaches about 5 years).

**A test c-index is below 0.5. Is it flipped?**

No. The direction of the risk score is defined by the model (higher = shorter survival), never estimated on the test set, so a value below 0.5 means a model worse than chance on the test set (:ref:`nestor_surv`).
