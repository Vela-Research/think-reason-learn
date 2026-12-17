"""Rules with a time limit: run in a Python process of their own, which can be ended.

``run_rules`` starts this file as a script. Nothing inside one process can stop
a rule that is in a single C call, such as ``sum(range(10**12))``: no thread,
signal or trace gets a turn until it returns. So the new process ends itself,
with faulthandler's watchdog, a C thread that needs no turn. It does so even if
the process that started it is gone, so no endless rule is left running.

Import only the standard library here: importing ``think_reason_learn`` would
add seconds to every start.
"""

from __future__ import annotations

import faulthandler
import marshal
import os
import pickle
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from types import FunctionType
from typing import Final

RAISED: Final = 2
"""A rule's answer on a record it raised on; otherwise 1 or 0."""

_FAILED: Final = 2
"""Exit code for an error that is not one of the rule errors; the watchdog's is 1."""

_NO_WINDOW: Final[int] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
"""Keeps Windows from opening a console when the caller has none, as in a notebook."""


def run_rules(
    rules: Sequence[Callable[..., object]],
    scope: object,
    errors: tuple[type[Exception], ...],
    records: Sequence[object],
    timeout: float,
) -> list[bytes | str]:
    """Each rule's answers, one byte for each record, or why it was stopped.

    A rule that ends its process is tried once more in a new one, since a
    computer that stalls can make any rule run over.

    Args:
        rules: Compiled rules, each a lambda of one argument.
        scope: The names rules may use, a mapping; each rule gets its own copy.
        errors: What a rule may raise; the answer is then ``RAISED``.
        records: What to run them on; at least one.
        timeout: Seconds one rule may take on one record.

    Raises:
        RuntimeError: The process could not start or read what it was sent, or
            a rule raised something else than ``errors``.
    """
    codes = [marshal.dumps(rule.__code__) for rule in rules]
    data = pickle.dumps((scope, errors)) + pickle.dumps(records)
    results: list[bytes | str] = []
    retried = False
    while len(results) < len(codes):
        left = pickle.dumps((sys.path, codes[len(results) :], timeout))
        ran = subprocess.run(
            [sys.executable, "-P", __file__],
            input=left + data,
            capture_output=True,
            check=False,
            creationflags=_NO_WINDOW,
        )
        if not ran.stdout or ran.returncode == _FAILED:
            why = ran.stderr.decode(errors="replace").strip() or ran.returncode
            raise RuntimeError(f"Rules could not run in their own process: {why}")
        answers, size = ran.stdout[1:], len(records)
        done = len(answers) // size
        results += [answers[i * size : (i + 1) * size] for i in range(done)]
        if len(results) == len(codes):
            break
        if done or not retried:  # the next rule ended the process for the first time
            retried = True
            continue
        over = f"ran longer than {timeout:g} s on one record"
        ended = f"ended its process (exit code {ran.returncode})"
        results.append(over if ran.returncode == 1 else ended)
        retried = False
    return results


def _main() -> None:
    """Read the rules and records, and write each rule's answers as it ends."""
    source, out = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # what a helper prints must not mix with the answers
    path, codes, timeout = pickle.load(source)
    sys.path[:] = path  # before reading helpers and records, which may need it
    scope, errors = pickle.load(source)
    records = pickle.load(source)
    out.write(b".")  # started: from here on, an early end is a rule's doing
    out.flush()
    for code in codes:
        out.write(_answers(code, scope, errors, records, timeout))
        out.flush()


def _answers(
    code: bytes,
    scope: Mapping[str, object],
    errors: tuple[type[Exception], ...],
    records: Sequence[object],
    timeout: float,
) -> bytes:
    rule = FunctionType(marshal.loads(code), dict(scope))
    answers = bytearray()
    renew = 0.0
    for record in records:
        # A new watchdog costs a thread, so one lasts for many records: it is
        # renewed every tenth of the limit, and gives each record at least all of it.
        if (now := time.perf_counter()) >= renew:
            faulthandler.dump_traceback_later(timeout * 1.1, exit=True)
            renew = now + timeout / 10
        try:
            answers.append(1 if rule(record) else 0)
        except errors:
            answers.append(RAISED)
    faulthandler.cancel_dump_traceback_later()
    return bytes(answers)


if __name__ == "__main__":
    try:
        _main()
    except BaseException:  # noqa: BLE001  # run_rules raises it in the caller
        traceback.print_exc()
        sys.exit(_FAILED)
