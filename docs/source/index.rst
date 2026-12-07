.. Think-Reason-Learn documentation home.

Documentation
=============

.. meta::
   :description: Documentation for Think-Reason-Learn (TRL), the open-source decision harness for predictions from Vela Research and the University of Oxford.

.. raw:: html

   <p class="trl-lede">Think-Reason-Learn (TRL) is the decision harness for predictions. Install it, fit a model on a few examples, and read the reasons behind every call.</p>

   <div class="trl-install"><code>pip install think-reason-learn</code><button class="trl-copy" type="button" data-copy="pip install think-reason-learn">Copy</button></div>

   <p class="trl-k">Start here</p>
   <div class="trl-steps">
  <a class="trl-step" href="getting_started/installation_guide.html"><span class="trl-n">1</span><span class="trl-sname">Install</span><span class="trl-sdesc">Python 3.13 or newer, from PyPI.</span></a>
  <a class="trl-step" href="getting_started/quick_start.html"><span class="trl-n">2</span><span class="trl-sname">Quick start</span><span class="trl-sdesc">Fit a small GPTree on six founder profiles.</span></a>
  <a class="trl-step" href="modules.html"><span class="trl-n">3</span><span class="trl-sname">API reference</span><span class="trl-sdesc">Every class, setting and method.</span></a>
   </div>

   <p class="trl-k">Methods</p>
   <div class="trl-methods">
  <a class="trl-method" href="think_reason_learn.gptree.html"><svg class="trl-fig" viewBox="0 0 64 40" aria-hidden="true"><circle cx="32" cy="7" r="4" class="a"/><path d="M32 11v6M32 17 16 25M32 17l16 8"/><circle cx="16" cy="29" r="4"/><circle cx="48" cy="29" r="4"/><path d="M16 33v3M48 33v3"/></svg><span class="trl-kind">Question tree</span><span class="trl-name">GPTree</span><span class="trl-desc">Decision trees whose questions a language model writes.</span></a>
  <a class="trl-method" href="think_reason_learn.rrf.html"><svg class="trl-fig" viewBox="0 0 64 40" aria-hidden="true"><rect x="6" y="6" width="7" height="7" rx="1.5" class="a"/><rect x="17" y="6" width="7" height="7" rx="1.5"/><rect x="28" y="6" width="7" height="7" rx="1.5"/><rect x="39" y="6" width="7" height="7" rx="1.5" class="a"/><rect x="50" y="6" width="7" height="7" rx="1.5"/><rect x="6" y="17" width="7" height="7" rx="1.5"/><rect x="17" y="17" width="7" height="7" rx="1.5" class="a"/><rect x="28" y="17" width="7" height="7" rx="1.5" class="a"/><rect x="39" y="17" width="7" height="7" rx="1.5"/><rect x="50" y="17" width="7" height="7" rx="1.5"/><rect x="6" y="28" width="7" height="7" rx="1.5"/><rect x="17" y="28" width="7" height="7" rx="1.5" class="a"/><rect x="28" y="28" width="7" height="7" rx="1.5"/><rect x="39" y="28" width="7" height="7" rx="1.5" class="a"/><rect x="50" y="28" width="7" height="7" rx="1.5"/></svg><span class="trl-kind">Question ensemble</span><span class="trl-name">Random Rule Forest</span><span class="trl-desc">Many yes-or-no questions combined into one transparent model.</span></a>
  <a class="trl-method" href="think_reason_learn.policy_induction.html"><svg class="trl-fig" viewBox="0 0 64 40" aria-hidden="true"><path d="M8 9h4M8 20h4M8 31h4"/><path d="M18 9h34M18 20h26" class="a"/><path d="M18 31h30"/></svg><span class="trl-kind">Written policies</span><span class="trl-name">Policy Induction</span><span class="trl-desc">Short policies learned from examples, plain enough to check.</span></a>
  <a class="trl-method" href="think_reason_learn.reasoned_rule_mining.html"><svg class="trl-fig" viewBox="0 0 64 40" aria-hidden="true"><rect x="4" y="12" width="22" height="16" rx="3"/><path d="M29 20h8M34 16l4 4-4 4"/><rect x="40" y="12" width="20" height="16" rx="3" class="a"/></svg><span class="trl-kind">Weighted rules</span><span class="trl-name">Reasoned Rule Mining</span><span class="trl-desc">If-then rules with calibrated confidence, cheap checks first.</span></a>
  <a class="trl-method" href="think_reason_learn.verifiable_rl.html"><svg class="trl-fig" viewBox="0 0 64 40" aria-hidden="true"><circle cx="8" cy="30" r="3"/><path d="M11 29 24 20"/><circle cx="27" cy="18" r="3"/><path d="M30 17 43 12"/><circle cx="47" cy="11" r="4" class="a"/><path d="M47 18v14" stroke-dasharray="2 3"/></svg><span class="trl-kind">Next best question</span><span class="trl-name">Verifiable RL</span><span class="trl-desc">Learns what to check next, and stops when it is sure.</span></a>
  <a class="trl-method" href="think_reason_learn.features.html"><svg class="trl-fig" viewBox="0 0 64 40" aria-hidden="true"><path d="M18 8c-5 0-5 4-5 8s-4 4-4 4 4 0 4 4 0 8 5 8M46 8c5 0 5 4 5 8s4 4 4 4-4 0-4 4 0 8-5 8"/><path d="M27 11l11 18M32.5 19.5 26 29" class="a"/></svg><span class="trl-kind">Rules as code</span><span class="trl-name">Feature Generation</span><span class="trl-desc">Rules written as small Python functions that run without a model.</span></a>
   </div>

   <p class="trl-res"><a href="changelog.html">Changelog</a><a href="contributing.html">Contributing</a><a href="getting_started/migration.html">Migrating from 0.2</a><a href="license.html">Licence</a><a href="https://thinkreasonlearn.com/research">Papers</a><a href="https://github.com/vela-research/think-reason-learn">GitHub</a></p>

.. toctree::
   :maxdepth: 2
   :hidden:

   getting_started/about
   getting_started/installation_guide
   getting_started/quick_start
   getting_started/migration
   modules
   contributing
   changelog
   license
