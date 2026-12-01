.. PYRAMID documentation master file

PYRAMID Documentation
=====================

**PYRAMID** — *PYthon Radiomics And Machine learnIng Data analysis* — is a modular command-line toolkit for radiomics-based machine learning, from a raw feature matrix to a validated predictive or prognostic model.

Its main entry points, **NESTOR** (classification) and **NESTOR_SURV** (survival), search the whole pre-processing and modelling space with a leakage-safe design: every step is fitted inside the inner cross-validation of the training data, and the test set is used once, at the end. **PILOT** and **PILOT_SURV** apply the same design to a single, pre-specified pipeline. The individual stages are also available as standalone modules.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   overview

.. toctree::
   :maxdepth: 2
   :caption: Leakage-safe pipelines

   modules/nestor
   modules/pilot
   modules/nestor_surv
   modules/pilot_surv

.. toctree::
   :maxdepth: 2
   :caption: Standalone modules

   modules/datrax
   modules/slic
   modules/fs
   modules/hypertune
   modules/predict
   modules/ensemble

.. toctree::
   :maxdepth: 2
   :caption: Results explorer

   modules/viewer

.. toctree::
   :maxdepth: 2
   :caption: Reference

   outputs
   reproducing
   faq

Indices
-------

* :ref:`genindex`
* :ref:`search`
