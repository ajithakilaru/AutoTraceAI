"""Feature engineering for blind diagnosis: signals, event windows, features, preprocessing.

Blind modules (they read the public half of a store only):

* :mod:`autotrace_ai.ml.signals`: a run's public signals as numpy arrays.
* :mod:`autotrace_ai.ml.events`: anchor events and event-aligned windows.
* :mod:`autotrace_ai.ml.features`: the feature registry and the restricted features.
* :mod:`autotrace_ai.ml.pipeline`: the versioned feature tables.
* :mod:`autotrace_ai.ml.preprocessing`: imputation and scaling fitted on development
  data only, and folds grouped by base scenario.
* :mod:`autotrace_ai.ml.catalog`: renders ``docs/feature_catalog.md``.

Not blind: :mod:`autotrace_ai.ml.assisted` computes simulator-assisted features from
true kinematics in the ground-truth half. It is never imported from here, so importing
this package loads no ground truth.

Design and findings: ``docs/features.md``.
"""
