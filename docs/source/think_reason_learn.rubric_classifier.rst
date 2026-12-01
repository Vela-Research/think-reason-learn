Rubric decisions
================

Decisions with 2 to 4 ordered outcomes, from a written rubric, labelled cases or both. See
:doc:`getting_started/rubric_decisions` for a walk-through.

Labels are outcome names, never numbers, so scikit-learn's ``cross_val_predict(method="predict_proba")``, which
numbers the labels it sees, is refused. ``cross_val_predict`` with ``method="predict"``, ``cross_validate`` and
scorers such as ``"roc_auc_ovr"`` work.

Module contents
---------------

.. automodule:: think_reason_learn.rubric_classifier
   :members:
   :show-inheritance:
   :undoc-members:
