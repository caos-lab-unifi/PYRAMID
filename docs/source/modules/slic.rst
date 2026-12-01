.. _slic:

SLIC — Sampling for Leveling Imbalanced Classes
===============================================

**SLIC** corrects class imbalance in a training dataset by over-sampling the minority class, under-sampling the majority class, or both, with the `imbalanced-learn <https://imbalanced-learn.org>`_ algorithms. The samplers are the same used inside :ref:`NESTOR <nestor>` and :ref:`PILOT <pilot>`.

.. warning::

   Resample only the training set, never the validation / test set. Inside
   NESTOR and PILOT resampling is applied to each inner training fold only.

Usage
-----

.. code-block:: bash

   PYRAMID SLIC -i TRAIN.tsv -m METADATA.tsv -l LABEL -o OUTPUT_DIR -a ALGORITHM [options]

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
     - Feature matrix (``ptid`` column): raw PyRadiomics features or an already transformed matrix (e.g. DaTrax output).
   * - ``-m`` / ``--metadata``
     - ``TSV``
     - Metadata TSV (``ptid`` column) with the label.
   * - ``-l`` / ``--label``
     - ``str``
     - Name of the binary label column.
   * - ``-o`` / ``--output``
     - ``DIR``
     - Output directory; must not exist or be empty.
   * - ``-a`` / ``--algorithm``
     - ``str``
     - Resampling algorithm (see :ref:`slic_algorithms`). Choices: ``SMOTE``, ``SMOTETomek``, ``SMOTEEN``, ``AllKNN``, ``CNN``, ``RENN``, ``ADASYN``.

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
     - Additional covariates, merged with the features.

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
     - Resampling ratio of the minority class (``0.0``–``1.0``, ``auto`` or ``all``).
   * - ``--neighbors``
     - ``int``
     - ``5``
     - Number of neighbours of the neighbour-based algorithms (reduced automatically when the minority class is smaller).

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
     - Seed of the stochastic resampling algorithms.
   * - ``-t`` / ``--threads``
     - ``int``
     - ``1``
     - Number of threads.

.. _slic_algorithms:

Algorithms
----------

.. list-table::
   :widths: 20 15 65
   :header-rows: 1

   * - Name
     - Type
     - Description
   * - ``SMOTE``
     - Over-sampling
     - Synthetic Minority Over-sampling TEchnique: synthetic minority samples interpolated between existing ones.
   * - ``ADASYN``
     - Over-sampling
     - Adaptive synthetic sampling: like SMOTE, with more synthetic samples near harder-to-learn examples.
   * - ``SMOTETomek``
     - Combined
     - SMOTE followed by Tomek-links under-sampling.
   * - ``SMOTEEN``
     - Combined
     - SMOTE followed by Edited Nearest Neighbours cleaning.
   * - ``AllKNN``
     - Under-sampling
     - Edited Nearest Neighbours repeated with an increasing number of neighbours.
   * - ``CNN``
     - Under-sampling
     - Condensed Nearest Neighbour: keeps a subset of majority samples that still classifies the data correctly.
   * - ``RENN``
     - Under-sampling
     - Repeated Edited Nearest Neighbours, until no more samples are removed.

.. note::

   For the neighbour-based algorithms the number of neighbours is reduced
   automatically when the minority class is too small (with a warning). If the
   resampling leaves a single class, or ADASYN has nothing to generate, SLIC
   stops with an error instead of writing an incomplete output.

Outputs
-------

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - File
     - Description
   * - ``train.sampled.tsv``
     - Resampled matrix with the label column. It has no ``ptid`` column, since synthetic samples have no patient identifier.
   * - ``barplot.train.pdf``
     - Class counts before resampling.
   * - ``barplot.<algorithm>.pdf``
     - Class counts after resampling.

Example
-------

.. code-block:: bash

   PYRAMID SLIC \
       -i results/DaTrax/train.transformed.tsv \
       -m data/metadata.tsv -l label \
       -o results/SLIC -a SMOTE --seed 42
