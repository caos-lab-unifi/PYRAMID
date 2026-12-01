.. _datrax:

DaTrax — Data Transformation
============================

**DaTrax** applies a feature transformation to a radiomics training dataset and, optionally, to a validation dataset. The transformer is fitted on the training set only and applied unchanged to the validation set. The transformers are the same used inside :ref:`NESTOR <nestor>` and :ref:`PILOT <pilot>`.

Usage
-----

.. code-block:: bash

   PYRAMID DaTrax -i TRAIN.tsv -o OUTPUT_DIR --transformation TRANSFORMATION [options]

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
   * - ``-o`` / ``--output``
     - ``DIR``
     - Output directory; must not exist or be empty.
   * - ``--transformation``
     - ``str``
     - Transformation to apply (see :ref:`datrax_transformations`).

Optional matched validation set
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
     - Validation / test feature matrix, transformed with the statistics fitted on the training set only.
   * - ``--additional-validation``
     - ``TSV``
     - —
     - Additional covariates of the validation set.

Additional arguments
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 14 14 44
   :header-rows: 1

   * - Flag
     - Metavar
     - Default
     - Description
   * - ``--additional-training``
     - ``TSV``
     - —
     - Additional covariates of the training set, merged before the transformation.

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
     - Quantile range of the robust scaler (only with ``robust``).
   * - ``--n-quantiles``
     - ``int``
     - ``100``
     - Number of quantiles (only with ``quantile-*``; capped to the number of samples).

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
     - Seed of the noise added by the Yeo-Johnson / Box-Cox fallback, used only when the power transform fails on a (near-)constant or extreme column.

.. _datrax_transformations:

Transformations
---------------

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Name
     - Description
   * - ``scaler``
     - Z-score standardisation (zero mean, unit variance), ``StandardScaler``.
   * - ``normalize``
     - Min–max scaling to [0, 1], ``MinMaxScaler``.
   * - ``mixture``
     - Z-score standardisation followed by min–max scaling.
   * - ``robust``
     - Robust scaling on an inter-quantile range (default 25th–75th percentile; ``--robust-parameter``).
   * - ``yeo-johnson``
     - Yeo-Johnson power transform. Validation values are clipped to the training range before the transform; if the fit fails (e.g. near-constant or extreme columns), a standardised, slightly jittered version is used.
   * - ``box-cox``
     - Box-Cox power transform after min–max scaling to [1, 2] (positivity); validation values are clipped to the training range. Constant columns are dropped first. Same fallback as ``yeo-johnson``.
   * - ``quantile-uniform``
     - Quantile transformation to a uniform distribution.
   * - ``quantile-normal``
     - Quantile transformation to a normal distribution.

.. note::

   With ``--validation``, only the columns present in **both** matrices are kept,
   so that training and validation features are aligned. Rows with missing
   values and non-numeric columns are dropped on loading.

Outputs
-------

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - File
     - Description
   * - ``train.transformed.tsv``
     - Transformed training matrix (``ptid`` column).
   * - ``test.transformed.tsv``
     - Transformed validation matrix (only with ``--validation``).

Example
-------

.. code-block:: bash

   # Z-score standardisation of training and test set
   PYRAMID DaTrax \
       -i features/train.tsv --validation features/test.tsv \
       -o results/DaTrax --transformation scaler

   # Robust scaling with a custom range
   PYRAMID DaTrax \
       -i features/train.tsv -o results/DaTrax_robust \
       --transformation robust --robust-parameter 10.0,90.0
