.. _installation:

Installation
============

Requirements
------------

PYRAMID requires **Python 3.10** (``>=3.10,<3.11``). All Python dependencies are declared in ``pyproject.toml`` with **exact versions** and are installed automatically.

.. note::

   PYRAMID is developed and tested on Linux (x86-64). Compatibility with
   macOS and Windows has not been formally tested.

Why exact versions
~~~~~~~~~~~~~~~~~~

The dependencies are pinned to the environment used to produce the published results. With unpinned dependencies, installing an unrelated package can make pip silently downgrade ``numpy`` or ``scipy``, which changes the numerical results of a run. The complete environment, transitive dependencies included, is listed in ``requirements-lock.txt`` at the repository root.

Core dependencies
~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Package
     - Purpose
   * - ``pandas == 2.3.3``
     - Data I/O and manipulation
   * - ``numpy == 2.2.6``
     - Numerical arrays
   * - ``scipy == 1.15.3``
     - Statistical tests
   * - ``scikit-learn == 1.6.1``
     - Machine learning estimators and pipelines
   * - ``scikit-survival == 0.25.0``
     - Survival estimators (CoxPH, penalised Cox, RSF, GBS, CWGB, SSVM) and survival metrics
   * - ``imbalanced-learn == 0.14.1``
     - Class-imbalance resampling (SMOTE, ADASYN …)
   * - ``lifelines == 0.30.0``
     - Kaplan-Meier estimation and log-rank tests
   * - ``matplotlib == 3.10.8``, ``seaborn == 0.13.2``
     - Plotting
   * - ``plotly == 6.7.0``
     - Interactive visualisation (optional outputs)
   * - ``joblib == 1.5.3``
     - Model serialisation and parallel computation

Install from source
-------------------

Create a dedicated environment, clone the repository and install:

.. code-block:: bash

   conda create -y -n PYRAMID python=3.10
   conda activate PYRAMID
   git clone https://github.com/caos-lab-unifi/PYRAMID.git
   cd PYRAMID
   pip install .

``pip install .`` reads ``pyproject.toml`` and installs PYRAMID with all its sub-packages and pinned dependencies.

Exact environment (reproducibility)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To reproduce the reference environment exactly, transitive dependencies included, install from the lock file first and then PYRAMID without dependency resolution:

.. code-block:: bash

   pip install -r requirements-lock.txt
   pip install --no-deps .

Development install
~~~~~~~~~~~~~~~~~~~

To modify the code, use an editable install (``pip install -e .``); changes to the sources take effect without reinstalling.

.. warning::

   Install additional packages in a separate environment. If pip changes any of
   the pinned versions in the PYRAMID environment, results are no longer
   guaranteed to match the reference ones; ``pip list`` can be compared with
   ``requirements-lock.txt`` to check.

Optional: results explorer
--------------------------

:ref:`VIEWER <viewer>` (the interactive explorer of NESTOR results) needs Streamlit, installed as an optional extra:

.. code-block:: bash

   pip install ".[viewer]"

The rest of PYRAMID, including ``PYRAMID VIEWER --export``, does not need it.

Verify the installation
-----------------------

.. code-block:: bash

   PYRAMID --help
   PYRAMID NESTOR --help

The first command prints the ASCII banner followed by the list of available modules; the second the options of one module.

.. note::

   Module names are **case-insensitive** on the command line:
   ``PYRAMID nestor`` and ``PYRAMID NESTOR`` are equivalent. The survival
   pipelines also accept a hyphen (``PYRAMID nestor-surv``, ``PYRAMID pilot-surv``).

Test suite
----------

The ``tests/`` folder checks, on small synthetic data generated on the fly, that every module starts, that the standalone modules can be chained as in this documentation (DaTrax → SLIC → FS → HyPerTune → PREDICT → ENSEMBLE), and that PILOT and PILOT_SURV reproduce exactly the corresponding pipeline of NESTOR and NESTOR_SURV. It runs on GitHub at every push, together with the documentation build; locally (about five minutes):

.. code-block:: bash

   pip install -e ".[test]"
   pytest

Each NESTOR, PILOT, NESTOR_SURV and PILOT_SURV run writes ``environment.txt`` in its output folder (Python and package versions), so the environment that produced a result can always be checked afterwards.
