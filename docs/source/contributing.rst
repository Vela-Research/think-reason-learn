Contributing
============

Thank you for helping. Fork the repository, work on a branch, and open a pull request against ``main``.

**Fixes** can go straight to a pull request. **Features and changes to how a model works** start as an issue: say
what you want to add, why, and how you'd test that it helps, and wait for a maintainer to agree on the scope before
you build it. That saves you from building more than we'd merge.

Set up
------

.. code-block:: bash

   git clone https://github.com/<you>/think-reason-learn.git
   cd think-reason-learn
   poetry install --with dev,docs --all-extras
   poetry run pre-commit install


Before you open a pull request
------------------------------

.. code-block:: bash

   poetry run ruff check . && poetry run ruff format --check .
   poetry run pyright
   poetry run pytest          # offline: no test calls a real provider


Add a line to ``docs/source/changelog.rst`` for anything a user would notice.

How the code is laid out
------------------------

- ``think_reason_learn/llm``: one interface to every model. A provider adapter turns a request into one call; the
  session around it does fallbacks, retries, limits, the cache, usage and budgets for all of them.
- ``think_reason_learn/core``: ``TRLClassifier``, the scikit-learn base every model builds on, and the helpers models
  share (rendering samples, labels, example batches, prompts, logistic combiners and thresholds).
- One package per model (``gptree``, ``rrf``, ``policy_induction``, ``reasoned_rule_mining``, ``verifiable_rl``).
- ``tests/`` mirrors the packages.
- ``examples/``: one notebook per model for users, run offline by the tests with fake models.
- ``lab/``: your own experiments (scripts, notebooks, data, real models). Git ignores it, so nothing there is shared
  or tested; move what others should see into ``examples/``.

Adding a provider
-----------------

- If it speaks OpenAI's Chat Completions, add one entry to ``_PROVIDERS`` in ``llm/_spec.py``.
- Otherwise, write an adapter in ``llm/_adapters/`` with ``generate`` and/or ``answer``, map its errors with
  ``classify``, and register it in ``ADAPTERS``. Test it on the wire with the ``wire`` fixture (see
  ``tests/llm/test_adapters.py``).

Adding a model
--------------

Subclass ``TRLClassifier`` (or ``BinaryTRLClassifier``), store every constructor argument unchanged, and implement
``_afit`` and ``_apredict_proba``. Make every model call through the ``LLMSession`` you are given, and import only
what ``think_reason_learn.llm`` exports, as the built-in models do. Test it offline with
``think_reason_learn.testing``: ``fake_llms`` for scripted models, and ``check_classifier`` for the shared contract.

Releasing
---------

1. Set the new version in ``pyproject.toml`` (the docs read it from there) and give it a heading in
   ``docs/source/changelog.rst``. Merge that to ``main``.
2. Publish a GitHub release whose tag is ``v`` plus the version, such as ``v0.5.0``.

Publishing the release runs two workflows. ``publish.yml`` sends the package to PyPI. ``docs.yml`` builds these docs
from the tagged code and attaches them to the release as ``think-reason-learn-docs.tar.gz``. Within a day,
thinkreasonlearn.com's repository opens a pull request that replaces its ``/docs`` with that file; merging it puts the
new docs live, so the docs always match the version on PyPI. To attach docs to an older release, run ``docs.yml`` by
hand with its tag.

The look of the docs (the site's theme, navigation and home page) lives here too, in ``docs/source/_static``,
``docs/source/_templates``, ``docs/source/conf.py`` and ``docs/source/index.rst``. Change it here, not in the website
repo, or the next release overwrites the change.

Code of conduct
---------------

Be respectful and inclusive. Report unacceptable behaviour to the maintainers.
