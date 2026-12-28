Changelog
=========

Unreleased
----------
- GPTree scores each sample with the answerer's probabilities (``routing="soft"``, the new default). Its class
  probabilities are every leaf's class shares, weighted by its probability of reaching that leaf, so it answers every
  question of the tree, many in one call with Jev. On 15 text datasets with Jev answering, a depth-3 tree had a mean
  test AUC of .664 scored this way against .637 along one path, higher on 14 of the 15. ``routing="path"`` scores as
  before, and a tree saved by an earlier version loads with ``routing="soft"``.
- GPTree picks its depth on held-out samples (``validation_fraction=0.2``, the new default). It grows on four fifths
  of each class, keeps the depth that ranks the other fifth best, and recounts its leaves on every sample, which answer
  every question of the tree once more. On the 15 datasets with depth 7 at most, the depth picked ranged from 4 to 7
  and the trees asked 34 questions a sample on average instead of 49, at the same mean test AUC (.692).
  ``validation_fraction=None`` grows on every sample, as before.
- GPTree grows to depth 7 at most by default, where it had no limit. On the 15 datasets, with the depth picked on
  held-out samples, a limit of 7 had a mean test AUC of .692 against .680 for 5, higher on 9 and lower on 1. Scoring
  with probabilities asks up to 127 questions a sample at depth 7. ``max_depth=None`` removes the limit, as before.
- ``max_cost_usd`` no longer refuses a pass of answers that fits under it while other calls are in flight. Before
  sending a pass, the run compared its estimate with the cap less what was spent and what calls in flight held, so a
  writing call holding its worst case could stop a GPTree fit, with "Nothing was sent", well under the cap. The pass
  is now checked against what is spent, as each call has been since 0.4.0, and its calls still wait for those in
  flight.
- An error in one part of a GPTree, Reasoned Rule Mining or supervised VerifiableRL run now cancels the parts still
  running, as it already did among writing calls. ``fit`` or ``predict`` raised at once, but the other parts ran on
  and called models after it had returned: a Reasoned Rule Mining ``predict`` on 200 samples, refused by the cost
  cap, sent its 200 rule-question calls after it raised. Those already sent are counted at their estimated cost
  (``cost_source="estimate"``). The cap's message now says "Nothing of this pass was sent", since another part may
  have sent some.
- **Behaviour change:** ``VerifiableRL`` now tunes its decision threshold by default: ``threshold=None`` instead of
  ``threshold=0.3``, so a model fitted without ``threshold`` predicts differently. Compared over 169 fits on 17
  datasets, from 2% to 96% positive, 0.3 called no sample positive in 31 fits and every sample in 15. The default
  threshold is tuned for F0.5 on the training samples and calls about as many samples positive as there are
  positives. Pass ``threshold=0.3`` for the predictions of 0.4.2; a model saved by an earlier version keeps its
  threshold. Tuning adds one prediction pass over the training samples to ``fit``, which asks the ``supervisor``
  where one is set.
- ``VerifiableRL(threshold_metric="balanced_accuracy")`` tunes the threshold for balanced accuracy instead of F-beta,
  for when most positives must be found or both classes matter equally. With rare positives it calls several samples
  positive for each real one.
- ``VerifiableRL(resample_threshold=True)`` tunes the threshold over 60 bootstrap resamples of the training samples.
  In the same fits the share of samples called positive varied 20% to 40% less between seeds, and scores rose by
  about 0.002 (0.006 to 0.010 when the threshold was chosen on 150 samples). It is off by default. The class's docs
  say when to use each setting.

0.4.2
-----
Works on Windows, and fixes for gateway errors and misspelt settings.

- An error sent with HTTP 200 is now a failed call. Some gateways report a provider's failure as status 200 with
  ``{"error": {...}}`` and no answer. Chat models (OpenAI-compatible) and System One decision models read that as an
  empty reply: the call was not retried, its answers counted as NO, and a model that failed every call this way never
  raised ``ProviderDownError``. Such a reply now fails as a reply with the error's own status would: a 429 or a server
  error is retried, and a 401 or 403 stops the run as a rejected key. A reply with usable output is kept as before.
- ``import think_reason_learn`` failed on Windows with ``AttributeError: module 'os' has no attribute
  'register_at_fork'``. The hook that gives a forked child its own event loop is now registered only where Python has
  that function. Nothing changes on Linux or macOS.
- A misspelt choice setting is refused before any call. ``RRF(combiner=)``, ``PolicyInduction(predictor=)``,
  ``GPTree(criterion=)``, ``ReasonedRuleMining(harsh_level=)`` and ``LLM(kind=)`` took any value, and an unknown one
  ran another method without a word: ``combiner="Vote"`` ran the elastic net. ``fit`` and ``estimate_cost`` now raise
  a ``ValueError`` that names the setting and its allowed values, and ``LLM`` raises when it is written.

0.4.1
-----
Works with scikit-learn 1.10.

- ``import think_reason_learn`` failed with ``KeyError: 'penalty'`` on scikit-learn 1.10, which a fresh install
  gets. 1.10 removed ``LogisticRegression``'s ``penalty`` argument, and ``l1_ratio`` now picks the penalty alone. The
  logistic regression that weighs features now leaves ``penalty`` out when scikit-learn has no such argument. Fits
  on 1.7 to 1.9 are unchanged.
- CI also runs the tests with the newest scikit-learn the package allows, as well as the locked 1.7.2.
- No deprecation warnings on scikit-learn 1.10. It renames the regularisation strength ``C`` to ``alpha``
  (``1 / C``) and drops ``use_legacy_attributes``, both removed in later versions. The logistic regression that weighs
  features now passes ``alpha`` where scikit-learn has it. Fits are identical on 1.7 to 1.10.

0.4.0
-----
Reasoned Rule Mining asks rule questions, and fixes for decision models, the cost cap, cancelling a run and Claude
through OpenRouter.

- **Reasoned Rule Mining asks rule questions.** The generator merges the mined rules into at most
  ``n_rule_questions=30`` yes/no conditions, in one more call. The answerer answers each one for every sample, and
  the logistic regression weighs the answers beside its judgement under the policy. ``rule_questions_`` holds them.
  The single policy question can rank samples weakly, because one answer has to carry every rule. The rule
  questions cost one answering call more for each sample (more for a model that answers few questions a call).
  ``n_rule_questions=0`` asks none, as before.
- **Reasoned Rule Mining's harsh second look is off by default** (``use_harsh=False``; it was ``True``). It rarely
  changes the ranking, and with few calibration samples it can take the weight from the first pass: one fit with 550
  calibration samples fell from ROC AUC 0.66 to 0.51. ``use_harsh=True`` runs it as before, and ``harsh_answerer``
  is only used with it (a warning says so when it is given without).
- A Reasoned Rule Mining model saved by 0.3 loads and predicts as it did, with no rule questions.
- ``max_cost_usd`` no longer stops a run that fits under it. Each call in flight holds its worst-case estimate of
  the cap, and many at once could hold all of it with nothing spent. A call that would fit but for what others hold
  now waits for them to finish and checks again. It is refused only when what is already spent plus its own estimate
  passes the cap.
- Writing calls hold a reply of their own size. ``LLMSession.generate`` takes ``reply_tokens``, the most a reply
  writes besides thinking (2,000 by default, as before), and later calls are sized by what earlier ones of the same
  size wrote.
- Claude through OpenRouter with ``reasoning_effort="none"`` works. OpenRouter refuses ``"none"`` for Claude, so
  ``"none"`` and ``"minimal"`` now ask for ``"low"``, Claude's lowest, as they already did when Claude is called
  directly. A model that answers that reasoning is mandatory is now called without an effort, with a warning.
- Failures say why. A reply that is cut off, refused, empty, or not the JSON asked for now says which, with how the
  reply began, and ``NoOutputError`` lists each model's reason (also in its new ``reasons``).
- Claude through OpenRouter caches a long shared prompt. The OpenAI-compatible adapter marks the prefix with
  ``cache_control``, as the Anthropic adapter already did, so repeated calls read it from the cache.
- ``think_reason_learn.testing``: a fake's text reply to a structured request is parsed as JSON, as a real model's
  is.
- The one-line package description on PyPI now opens with the website's headline and says what the library is.
- ``ChoiceQuestion`` takes optional ``descriptions``, by label, of what each option means. System One models get
  them in ``criteria`` (``null`` used to be sent for every option), OpenAI's Decisions API on each choice, and
  reasoning models in the prompt. A decision model trained or prompted with descriptions can now be asked with the
  same ones. Without descriptions, requests and cached answers are unchanged.
- A System One decision model called without a key, such as one on your own server
  (``LLM(..., base_url=..., kind="decision")`` with no ``api_key``) or a saved model loaded again, now gets no key
  header. It used to get an empty ``Bearer`` value, an illegal header that stopped every call.
- Cancelling ``afit``, ``apredict`` or ``apredict_proba``, or Ctrl-C in ``fit`` and ``predict``, now starts no
  call after the cancel and returns once the run has stopped. Before, calls already queued on the library's loop
  could still start just after the cancel returned. Calls cut off in flight are now in ``usage_`` at their
  estimated cost (``cost_source="estimate"``) instead of not at all.
- ``max_cost_usd`` holds for writers that think long. A call checks the cap again once it has its rate-limit or
  concurrency slot, right before it is sent, so no call starts once spending passes the cap; the bill passes it by
  at most what the calls in flight when it was crossed cost. Before, a $0.20 cap with a writer thinking 15,000
  tokens a reply spent $0.36, since calls queued before the cap was crossed were sent after it.
- Writing calls are estimated by their reasoning effort, from no thinking at ``"none"`` to 32,000 tokens of it at
  ``"xhigh"`` (6,000 when unset), in ``estimate_cost`` and in what a call holds of the cap. Within a run, later
  writing calls hold what the earlier ones wrote, plus a quarter.
- When one of several writing calls stops the run (the cap, a rejected key), the others are cancelled instead of
  running on. Those already sent are counted at their estimated cost (``cost_source="estimate"``), like calls cut
  off by a cancelled run.

0.3.0
-----
The redesign: one way to call every model, on one provider layer, as scikit-learn classifiers, with each model
checked against its paper. The defaults stay 0.2's, tuned in practice since the papers; each paper's settings are a
few parameters away, and every model is seeded with ``random_state=42``. See :doc:`getting_started/migration` for every rename. 0.2.0 was never published to PyPI;
0.3.0 is the first release there.

- ``think_reason_learn.llm``: one interface to every model. A model is a ``"provider:model"`` string
  (``"openai:gpt-5-mini"``, ``"anthropic:claude-sonnet-5-5"``, ``"ollama:qwen3:8b"``, ``"jev"``) or an
  ``LLM(...)`` with settings (temperature, reasoning effort, base URL, key, price). One OpenAI-compatible adapter
  covers OpenAI, Gemini, xAI, OpenRouter, Groq, Together, DeepSeek, Mistral, Azure, Ollama, vLLM, LM Studio and
  llama.cpp; Anthropic, Jev's System One format (also Microsoft-Decision-1 and every decision model on OpenRouter) and OpenAI's
  Decisions API have their own. Decision models answer and cannot write: a role that writes rejects them. Which
  models are decision models is never guessed from names: Typesafe serves only decision models, OpenRouter's come
  from its public catalog (with their prices), and ``LLM(..., kind="decision")`` asks for any other model's
  decision API.
- ``LLMSession`` makes every call: fallbacks, retries that honour ``Retry-After``, a shared limiter per model and
  account (``set_limits``; concurrency halves on a rate limit and recovers), a disk cache so no answer is paid
  for twice (its location is logged once), one usage record per call with tokens and cost (``Usage``), and a run
  budget for every provider (``config_context(max_cost_usd=...)``), which refuses a model with no known price
  before any call; models on your own machine or network are free. A failed call is retried within
  ``max_retry_time`` (5 minutes) of its first failure, and when the last model left fails 5 calls in a row the run
  stops with ``ProviderDownError`` instead of failing every sample. Every missing answer is counted in a warning,
  and each model counts it as NO (GPTree sends the sample down the largest branch). A reasoning model answers at
  temperature 0 unless one is set, and writes or casts votes to average at its default; a model that rejects a
  temperature (OpenAI's reasoning models, Claude with thinking) is called without one for the rest of the process,
  with one warning, so it answers at its own default. A ``base_url`` you set gets only an ``api_key`` you pass,
  never the provider's key from the environment, Azure's included (a saved model can carry a ``base_url``; set
  ``AZURE_OPENAI_BASE_URL`` instead), a key sent over plain http to another host is warned
  of, and a key or URL password a server echoes in an error is scrubbed before it is logged or kept. Large runs are
  answered in chunks of about 200,000 answers, so memory stays bounded, and replies reach the cache in batches
  (always before a pass returns or stops), each answer a row with a 16-byte key. Calls run on one event loop owned
  by the library, so sync code works in notebooks too.
- ``estimate_cost(X, y)`` on every LLM model counts the calls, tokens and dollars of ``fit(X, y)``, or of
  ``predict(X)`` without ``y``, without calling a model or needing its API key, priced like real calls. Each
  ``fit`` and ``predict`` logs this estimate first, as a warning above $1.
- ``think_reason_learn.testing``: ``FakeLLM`` and ``fake_llms`` fit and check models offline, with scripted
  replies and injected failures.
- ``TRLClassifier`` (and ``BinaryTRLClassifier`` for two-class models): the scikit-learn base of every model; the
  old ``TRLModel`` is removed. ``fit``, ``predict`` and ``predict_proba`` work in
  scripts and notebooks, with ``afit``, ``apredict`` and ``apredict_proba`` for async code; settings are stored
  untouched so ``clone``, ``get_params`` and grid search work; any labels; ``usage_`` records every call;
  ``save``/``load`` write one readable ``model.json`` (VerifiableRL adds ``weights.pt``) with the save format and
  library version; loading rebuilds the model without running code from the file (no pickle), and API keys are
  never stored. A folder saved by 0.2 gives an error that says to refit; a damaged or altered file is refused.
  ``think_reason_learn.testing.check_classifier`` checks a model against this contract offline.
- **GPTree, rebuilt** on ``TRLClassifier``: ``GPTree(task=..., generator=..., answerer="jev")`` with ``fit``,
  ``predict``, ``predict_proba``, ``apply``, ``plot``, ``export_graphviz``, ``prune`` and ``write_instructions``.
  Closer to the paper: insights per class before growing. The defaults stay 0.2's: the tree grows until its
  leaves are pure, a question may have up to 3 answers (``max_choices=3``) and each leaf predicts its most likely
  class; the paper's tree is ``max_depth=18, min_samples_leaf=0.005`` (a fraction of the samples, as in
  scikit-learn), ``max_choices=2`` and ``beta=0.5``. Fixes: earlier
  answers no longer leak into prompts, a sample whose answer fails follows the largest branch instead of
  vanishing, an empty branch no longer disqualifies a question, a split must decrease impurity, and each random draw
  has its own generator seeded from ``random_state``, so a node's examples no longer change when insights are
  turned on or off (a seed shows different examples than before this fix). Faster: the
  nodes of a level grow at once and answers are reused across nodes and between fit and predict. ``export_graphviz``
  escapes every label, so written text cannot add Graphviz attributes. New
  ``min_samples_split``, ``min_impurity_decrease``, ``max_leaf_nodes`` and ``criterion="entropy"``; the critic is
  ``use_critic=True``, with ``critic=`` defaulting to the generator. ``beta`` replaces ``decision_threshold``: for
  two classes, leaves are then called positive above the share of positives tuned for F-beta on the training
  samples (``threshold_``), as the paper does; a tree that never split keeps the majority. Without a depth limit
  ``estimate_cost`` counts a tree whose splits halve its nodes. Removed: ``qgen_instr_llmc`` (unused),
  ``fit_iter``, ``resume_fit``, ``stop`` and the code question type.
- **RRF, rebuilt** on ``TRLClassifier``, keeping 0.2's tuned defaults: 10 prompts of 30 examples and 10 questions,
  written from the samples that score them, and an elastic net on the answerer's probabilities (C of 1, L1 ratio 0.1
  or 0.5 by 3-fold cross-validation, F1 threshold on out-of-fold probabilities) that weighs every question. The
  paper's settings are a parameter away: ``combiner="vote"`` predicts positive when at least T of the top N questions
  say YES, with (N, T) tuned by cross-validation, after dropping questions at or below the positive rate and
  near-duplicates by Hamming distance (``hamming_threshold=0.15``); ``beta=0.5`` ranks by F0.5; and
  ``generation_size=500`` writes questions from a held-out set, never scored, with ``n_prompts=25`` and
  ``n_examples=20``. Prediction answers only the questions used. Fixes: large datasets no longer
  get zero questions, ranking and tuning use one ``beta``, and fit and predict ask questions the same way.
  ``screening_size`` keeps the cost-saving screening step; ``answers(X)`` shows each rule's answers. Question
  writing changed from 0.2 in two ways: prompts no longer pass notes to each other (they run at once), and they show
  300 samples in all (10 prompts of 30) rather than every sample, which is what left 0.2 asking each prompt for no
  questions above about 3,000 rows. Removed:
  ``predict_founder_level`` (use ``predict``/``predict_proba``), ``cross_validate_aggregation`` (refitting reuses
  cached questions and answers, and scikit-learn's ``cross_val_score`` works), prompt presets, cumulative memory and
  embedding-based filtering.
- **Policy Induction, rebuilt** on the new base, keeping 0.2's defaults: a first policy written from 40 balanced
  examples (or ``initial_policy`` from an expert) is refined with batches of 10 of 240 balanced cases, and each
  answerer answers every rule for a sample; an L1 logistic regression weighs the rules, with its F0.5 threshold
  tuned by cross-validation on samples the policy was not written from. The answerer's question is 0.2's again:
  the task and one rule, "guidance, not a strict rule". The paper's method is a few parameters away:
  ``memory=True`` keeps a refinement only when it scores a higher F-beta on the cases (the paper's memory step;
  it judges every case after each refinement), ``predictor="policy"`` judges each sample under the whole policy,
  and the paper refines one case at a time over 4 rounds (``batch_size=1, n_rounds=4``). Removed:
  ``confirm_requests`` (it called ``input()``), checkpoints (the cache resumes), ``WeightTrainerConfig`` (plain
  parameters).
- **Reasoned Rule Mining, rebuilt** on the new base. It mines one IF-THEN rule per labelled sample (reasoning and
  rule in one call instead of two), compiles them into a policy, and applies the paper's cascade: the answerer
  judges the task under the policy for each sample, and samples it rates at or above ``harsh_gate=0.8`` (0.2's
  confidence threshold; the paper uses 0.95) get a harsh second look, by ``harsh_answerer`` if given (the paper's cheap-then-strong cascade, which could not be configured before).
  Probabilities come from decision models or an ensemble's vote share instead of token log probabilities, so every
  provider works (OpenAI and Anthropic could not fit before). One logistic regression, fitted on samples the miner
  never saw, calibrates and weighs both stages, replacing Platt scaling plus a weight grid that was 95% redundant.
  The harsh look's instructions weigh the evidence for and against, for any domain, instead of strengths, weaknesses
  and being "exceptional". Removed: ``RRMConfig`` (plain parameters), the perplexity filter and the rolling memory.
- **VerifiableRL, rebuilt** as a scikit-learn classifier: ``VerifiableRL(slots={"education": 384, ...})`` takes a
  2-D array (or one array per slot) and any two labels. Fixes from the audit: prediction never re-asks a slot it has
  seen (paths repeated one slot before), the policy has the paper's two-part head (softmax over slots, sigmoid for
  STOP), the supervisor sees only revealed slots' text (its pick still gets 0.2's added 0.05), training no longer
  touches torch's global random state, and ``min_queries`` holds in training as well as prediction. The decision
  threshold stays 0.2's 0.3; ``threshold=None`` tunes it for F-beta on the training samples. The supervisor is asked only when its pick could change the
  action, and a step's questions go out together. New ``slot_costs`` make the reward cost-aware per slot. Rollouts
  run batched: fitting is about 5 times faster (15 ms per sample at 6 slots of 384 features, from 81), and runs on
  CUDA and MPS devices. Classifier pretraining is part of ``fit``
  (``pretrain_epochs``). PyTorch is now an extra: ``pip install 'think-reason-learn[rl]'``. Removed:
  ``VerifiableRLConfig`` (plain parameters), ``pretrain_classifier``, ``from_state_dicts``, ``predict_paths``
  (``decision_paths``) and non-greedy prediction.
- ``core._combine``: one logistic combiner and F-beta threshold search shared by the models. ``C`` is chosen by
  log loss (average precision ties on separable data and picked an over-regularised model) over three shuffles of
  the folds, since one split of a small dataset can make every weight look useless, and thresholds are tuned on
  out-of-fold scores of the final model's settings, midway between scores so they are not knife-edged.
- Robustness: ``timeout`` bounds a whole call, not each read, so a server sending a byte at a time is cut off; 20
  bad requests in a row mean the model, not the samples, is at fault; a reply reporting an absurd token count
  delays later calls by seconds, not hours. A GPTree whose root gets no usable questions or answers raises instead
  of returning a one-leaf tree. Reasoned Rule Mining raises when no rule is mined. VerifiableRL refuses missing
  values and slots of the wrong width, and seeds its networks per fit, so fits at once agree. A pickle keeps an
  ``LLM``'s key, so worker processes can call it; ``save`` never stores one.
- **Removed the old provider layer** (``think_reason_learn.core.llms``, the ``*Choice`` classes, ``TRLModel``,
  ``core.exceptions``; exceptions live in ``think_reason_learn.exceptions``). ``JevAuthError`` and
  ``JevCostCapError`` are now ``ProviderAuthError`` and ``BudgetExceededError`` for every provider;
  ``CorruptionError`` is removed. The library no longer reads ``.env``.
- **Lighter install**: the Google and xAI SDKs, ``pydantic-settings``, ``orjson``, ``pyarrow`` and ``httpx`` are no
  longer needed; Anthropic (``[anthropic]``) and PyTorch (``[rl]``) are extras, and ``[all]`` installs both. The
  ``genai-prices`` table is included, so costs and ``max_cost_usd`` work for every listed model. pandas 3 is supported. License metadata uses an SPDX expression.
- **Lambda features**: ``FeatureGenerator(schema, helpers, generator="openai:gpt-5-mini")`` with ``generate`` and
  ``agenerate``, on the new layer. Model-written rules may only read a record: methods that change a list, dict or
  set are refused, like attributes outside built-in data types. The prompt is domain-neutral: samples are tagged
  positive or negative with their own label instead of ``[SUCCESS]`` and ``[FAIL]``, and the reasoning modes no
  longer suggest startup themes. ``GeneratedRule`` and ``GeneratedRules``, the writer's reply format, are no longer
  exported; rules are ``Rule``.
- Docs: new quick start, installation guide and a migration guide; the API reference covers the new modules and
  builds without warnings (enforced in CI). Examples: one notebook per model, run by the test suite with fake
  models so they keep working.
- Requires ``openai`` 3.x (and ``anthropic`` 1.x for Claude).

0.2.0
-----
**Breaking:** code that relied on answers defaulting to the generation model now answers with Jev and needs
``TYPESAFE_API_KEY`` (or pass the chat model as ``qanswer_llmc`` / ``predict_llmc``), and new Random Rule Forest
instances use the elastic-net combiner unless ``aggregation_method="vote"`` is passed.

- Jev, Typesafe's System One model, is the default answering model: ``qanswer_llmc`` in Random Rule Forest and
  GPTree and ``predict_llmc`` in Policy Induction default to ``[JevChoice()]`` instead of the generation model.
  Question and policy generation, critics and instructions still use chat models.
- Jev answers need ``TYPESAFE_API_KEY``. Without it, constructing a method that answers with Jev raises
  ``MissingAPIKeyError`` with a message showing how to answer with a chat model instead. Saved models keep the
  answering model they were saved with, and load without the key so they can be inspected.
- Jev sends each sample once with all its questions. Random Rule Forest records Jev's probability of YES as YES at or
  above 0.5 and keeps the probabilities (``get_answer_probabilities()``); Policy Induction records its policy scores
  as YES/NO at 0.5 the same way, without keeping the probabilities; GPTree asks Jev multiple-choice questions whose
  labels are the question's choices.
- Jev must come first in the answering models when it is used; chat models may follow it as fallbacks. A Jev run in
  which every request fails raises ``LLMError`` instead of fitting on no answers.
- Random Rule Forest keeps answers aligned with their samples when ``X`` has an index other than ``0..n-1``; the
  answers tables are indexed by position.
- Every ``fit()`` and ``predict()`` prints its estimated Jev cost before spending (250 tokens per request plus request
  bytes / 4.2, with each non-ASCII character counted as a token; calibrated on billed usage) and stops if the estimate or the actual spend passes
  ``JevChoice(max_cost_usd=10)``. Paid answers are cached in ``~/.cache/think_reason_learn/jev``;
  ``JevChoice(cache=False)`` turns the cache off.
- Random Rule Forest's default combiner is now elastic-net (``aggregation_method="elasticnet"``) instead of the
  top-K / T vote, so by default the founder-level model is learned from Jev's probabilities.
  ``aggregation_method="vote"`` keeps the vote; saved models load with their saved method, or ``"vote"`` if none was
  saved. ``predict_founder_level()`` on an elastic-net model returns ``prediction``, ``probability`` and
  ``threshold``; ``yes_count``, ``k`` and ``t`` belong to the vote, and passing ``k`` or ``t`` to an elastic-net model
  raises. Its decision threshold is now chosen among the fitted probabilities, so rare positives are not all predicted
  NO, and inner CV uses no more folds than the smaller class has samples. Prediction asks only the questions the
  fitted model weighs, so questions added, filtered or excluded after ``fit()`` change nothing until the model is
  refitted; a warning says so.
- Elastic-net's default ``elasticnet_cs`` is now ``(1.0,)`` instead of ``(0.05, 0.1, 0.5)``. On twelve benchmark
  datasets a fixed C=1 gave a mean test AUC of 0.687 with Jev's probabilities against 0.673 (better on 10 of 12) and
  0.665 against 0.663 with YES/NO answers; the inner CV over the old grid chose too much regularisation on small
  training sets and sometimes zeroed every weight. Those datasets had 14 to 16 questions each; with many questions
  relative to training rows, or a large training set, pass a grid, e.g. ``elasticnet_cs=(0.01, 0.1, 1.0, 10.0)``.
- Random Rule Forest's elastic-net combiner (``aggregation_method="elasticnet"``) uses Jev's probability of YES as
  each question's feature (``answer_features="probability"``, the default); ``answer_features="binary"`` keeps
  YES/NO at 0.5. The vote combiner still counts YES answers, question metrics and similarity filters still use
  YES/NO, ``predict()`` still yields YES/NO, and models saved before this setting load with ``"binary"``.
- New ``LLM.answer`` and ``LLM.answer_many`` answer typed questions (``NoulQuestion``, ``ChoiceQuestion``) with Jev,
  falling back to chat models.
- ``httpx`` is now a direct dependency.
- ``cross_validate_aggregation(method="elasticnet")`` cross-validates the elastic-net combiner.
- Elastic-net (Random Rule Forest, ``cross_validate_aggregation``) and Policy Induction's weight fit pick their
  scikit-learn arguments by version, so they keep working on scikit-learn 1.8 and later.
- Policy Induction answering with a chat model judges a sample against up to ``policy_batch_size`` policies (default
  10) in one call, for scoring and ``predict()`` alike; ``policy_batch_size=1`` keeps one call per policy. Answers
  missing from a batched reply are asked again one policy at a time. Models saved before this load with
  ``policy_batch_size=1``, the way they were fitted.
- Policy Induction's new ``max_gen_batches`` caps the generation rounds; the default ``None`` runs until a class
  runs out, as before.
- Policy Induction's ``predict()`` skips a sample for which no policy answer could be obtained, instead of predicting
  from an all-NO vector, and keeps its checkpoint so a later run retries it. A checkpoint is resumed only for the same
  samples. Scoring warns how many (policy, sample) cells got no answer; they count as NO.
- ``save()`` on Random Rule Forest and GPTree writes to ``save_path`` itself, as Policy Induction already did,
  instead of ``<save_path>/<name>``. By default that is ``./rrfs/<name>`` or ``./gptrees/<name>`` (previously one level
  deeper), and a loaded model saves back to the directory it was loaded from instead of nesting a new directory
  inside it on every load and save. Pass ``dir_path`` to ``save()`` to choose another directory. A loaded Reasoned Rule
  Mining model also saves back to the directory it was loaded from instead of its parent.
- Policy Induction accepts ``yes`` / ``no`` labels in any case, as Random Rule Forest does.
- **Breaking:** Random Rule Forest, GPTree, Policy Induction and Reasoned Rule Mining subclass the new abstract base
  class ``think_reason_learn.core.TRLModel``, which requires ``set_task``, ``fit``, ``predict``, ``save`` and ``load``.
  For one API across the four:

  - ``GPTree.fit()`` builds the whole tree and returns it instead of yielding nodes. Replace
    ``async for node in tree.fit(X, y)`` with ``await tree.fit(X, y)``, or with
    ``async for node in tree.fit_iter(X, y)`` to keep getting each node as it is built, for example to ``stop()`` the
    tree or give it ``advice()`` between nodes. ``resume_fit()`` still yields nodes.
  - Random Rule Forest and GPTree take their task with ``set_task(task_description, instructions_template=None)``, as
    Policy Induction does. ``set_tasks(instructions_template, task_description)``, with the arguments in the old
    order, still works but is deprecated and warns.
  - ``GPTree.load()`` takes ``dir_path`` instead of ``path``. Positional calls are unchanged; replace
    ``GPTree.load(path=...)`` with ``GPTree.load(dir_path=...)``.
- A chat model's empty or refused reply (no structured answer, blank text, or text where a structured answer was
  asked for) now falls back to the next model in the priority list instead of being returned as the answer. If every
  model replies that way, the response has ``response=None``, as callers already expect. The returned reply's
  ``total_tokens`` includes the replies discarded before it, so token usage still counts them. Anthropic replies are read
  from the tool call or text blocks wherever they are in the message, and an Anthropic reply with neither raises an
  ``LLMError`` naming its stop reason instead of an ``IndexError``.
- GPTree's question critic now works: with ``use_critic=True``, ``critic_llmc`` reviews each node's candidate questions
  (one extra call per node, seeing the same samples as generation) and may drop, merge or reword questions that can't
  be answered from a sample's text, leak the label, are ambiguous or compound, or duplicate another, and fix choices
  that overlap or miss cases. It never adds questions; if it fails, or returns none or more than it was given, the
  generated questions are kept with a warning. ``use_critic`` still defaults to ``False``, which changes nothing.
- GPTree rejects Jev in ``qgen_llmc``, ``qgen_instr_llmc`` or ``critic_llmc`` when the tree is created; Jev only
  answers questions.
- GPTree's ``critic_llmc`` and ``qgen_instr_llmc`` are optional and default to ``qgen_llmc``, so
  ``GPTree(qgen_llmc=[...])`` is enough to build a tree.
- Samples with the same text and questions are sent to Jev and paid for once when they are answered together (e.g.
  rows repeated in one ``predict()``), and each copy gets the answers. The cost estimate and cap count them once, and
  the cost line says how many duplicates were not sent.
- A run whose Jev answers come from two releases (with ``model="jev-latest"``, cached answers keep the release that
  gave them) logs one warning naming both, and how to answer with one release.
- ``predict_founder_level()`` adds an ``n_answered`` column with how many of the questions asked for each sample
  were answered. Unanswered questions (e.g. a failed Jev request) count as NO, and a warning says how many samples
  have them.
- **Behaviour change:** ``cross_validate_aggregation`` now evaluates Random Rule Forest's default model by default:
  ``method="elasticnet"`` instead of ``"vote"``, and ``elasticnet_cs=(1.0,)`` instead of ``(0.05, 0.1, 0.5)``, with
  ``method``, ``metric`` (now ``"f1"`` instead of ``"f_beta"``), ``elasticnet_cs``, ``elasticnet_l1_ratios`` and
  ``elasticnet_cv`` defaulting to Random Rule Forest's own. Pass ``method="vote"`` for the top-K / T vote, or
  ``metric="f_beta", beta=0.5`` (or ``"recall"``, ``"precision"``, ...) to tune for another metric. Its elastic-net fit is now Random Rule Forest's (the threshold
  is chosen among the fitted probabilities instead of a 0.05 to 0.95 grid), so each fold's model is the one
  ``RRF(aggregation_method="elasticnet")`` fits on that fold's training split.
- ``cross_validate_aggregation`` accepts Jev's probabilities (``RRF.get_answer_probabilities()``) as well as YES/NO
  answers. Elastic-net uses the probabilities as features, as ``answer_features="probability"`` does; the vote counts a
  probability at or above 0.5 as YES. Values that are neither, a mix of the two, or labels other than one ``"YES"`` or
  ``"NO"`` (any case) per row with both present raise ``ValueError``; missing answers still count as NO.
- ``cross_validate_aggregation(method="elasticnet")`` skips, with a warning, a fold whose training split holds one
  class instead of failing in scikit-learn, and fits without inner CV when the smaller class has one training sample.
- A temperature of ``0`` now reaches OpenAI, Anthropic, Google and xAI models. It was treated as "not given", so
  those calls ran at the provider's default temperature (usually 1) instead. A model that rejects a temperature, such
  as OpenAI's reasoning models, is retried once without it and then uses its default for the rest of the process,
  with a warning.
- Reasoned Rule Mining reads token log probabilities, which OpenAI and Anthropic models do not return here. With
  one of them as ``extract_llmc`` or ``predict_llmc``, ``fit`` dropped every rule, scored every vote 0.5 and then
  failed. ``fit`` and ``predict`` now raise ``ValueError`` before any call, and a model that returns no log
  probabilities raises ``LLMError`` instead of being scored 0.5.

0.1.0
-----
- Initial public release of Think Reason Learn.


