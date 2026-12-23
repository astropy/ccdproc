# Licensed under a 3-clause BSD style license - see LICENSE.rst

import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock, get_ident
from types import SimpleNamespace

import pytest

from ccdproc import conftest as escape_log
from ccdproc.tests import _escape_triage


def test_escape_wrapper_guard_is_thread_local(monkeypatch):
    first_entered = Event()
    release_first = Event()
    inspected = []
    logged = []
    original_calls = []

    def original(value):
        original_calls.append(value)
        return value

    guard = escape_log._ReentrancyGuard()
    wrapper = escape_log._make_escape_logging_wrapper(original, "numpy.asarray", guard)
    nested_wrapper = escape_log._make_escape_logging_wrapper(
        original, "numpy.asanyarray", guard
    )

    def foreign_namespace(value):
        if not isinstance(value, str) or value not in ("first", "second"):
            return None
        inspected.append(value)
        if value == "first":
            assert nested_wrapper("nested") == "nested"
            first_entered.set()
            assert release_first.wait(timeout=5)
        return "foreign"

    def record_escape(_frame, funcname):
        logged.append(funcname)

    monkeypatch.setattr(escape_log, "_foreign_namespace", foreign_namespace)
    monkeypatch.setattr(escape_log, "_escape_site_frame", lambda: None)
    monkeypatch.setattr(escape_log, "record_escape_log", record_escape)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(wrapper, "first")
        try:
            assert first_entered.wait(timeout=5)
            unrelated = object()
            assert wrapper(unrelated) is unrelated
            second = executor.submit(wrapper, "second")
            assert second.result(timeout=5) == "second"
        finally:
            release_first.set()
        assert first.result(timeout=5) == "first"

    assert inspected == ["first", "second"]
    assert logged == ["numpy.asarray", "numpy.asarray"]
    assert original_calls == ["nested", unrelated, "second", "first"]


def test_escape_log_tally_increment_is_serialized(monkeypatch):
    class TrackingLock:
        """Track which thread owns the lock used by the tally."""

        def __init__(self):
            self.lock = Lock()
            self.owner = None

        def __enter__(self):
            self.lock.acquire()
            self.owner = get_ident()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self.owner = None
            self.lock.release()

        def held_by_current_thread(self):
            return self.owner == get_ident()

    class GuardedCounts(dict):
        """Assert every tally read and write happens while holding the lock."""

        def __init__(self, lock):
            super().__init__()
            self.lock = lock

        def __getitem__(self, key):
            assert self.lock.held_by_current_thread()
            return self.get(key, 0)

        def __setitem__(self, key, value):
            assert self.lock.held_by_current_thread()
            super().__setitem__(key, value)

    lock = TrackingLock()
    counts = GuardedCounts(lock)
    monkeypatch.setattr(_escape_triage, "_ESCAPE_LOG_COUNTS", counts)
    monkeypatch.setattr(_escape_triage, "_ESCAPE_LOG_COUNTS_LOCK", lock)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(_escape_triage.record_escape_log, None, "numpy.asarray")
            for _ in range(20)
        ]
        for future in futures:
            future.result(timeout=5)

    key = ("<unknown location>", 0, "", "numpy.asarray")
    assert counts.get(key) == 20


def test_escape_in_a_test_body_is_blamed_on_the_test(monkeypatch):
    """
    Pin that the tooling's own frames are skipped when blaming an escape.

    The logger looks up the site from inside its numpy wrapper, so the
    innermost frames are always its own. When a test converts an array itself
    there is no library frame to blame, and a site inside ``conftest.py``
    would not tell the reader which test to look at.
    """
    monkeypatch.setattr(_escape_triage, "_ESCAPE_LOG_COUNTS", defaultdict(int))
    monkeypatch.setattr(escape_log, "_foreign_namespace", lambda _: "foreign")
    asarray = escape_log._make_escape_logging_wrapper(
        lambda value: value, "numpy.asarray", escape_log._ReentrancyGuard()
    )

    asarray("a foreign array")

    ((relfile, _, function, _),) = _escape_triage._ESCAPE_LOG_COUNTS
    assert relfile == "tests/test_escape_triage.py"
    assert function == "test_escape_in_a_test_body_is_blamed_on_the_test"


def _use_baseline(monkeypatch, path, text, observed):
    """
    Point the ratchet at a throwaway baseline file holding ``text`` and make
    it see ``observed``, a list of (file, function) library escape sites.
    """
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(_escape_triage, "_BASELINE_PATH", str(path))
    counts = {(file, 1, function, "numpy.asarray"): 1 for file, function in observed}
    monkeypatch.setattr(_escape_triage, "_ESCAPE_LOG_COUNTS", counts)


def test_write_mode_only_appends_to_the_baseline(tmp_path, monkeypatch):
    """
    Pin that write mode appends new escapes and leaves existing lines alone.

    An entry a run does not hit may only mean its tests did not run (a subset
    run, a skipped test), so dropping it would silently loosen the ratchet.
    Hand-written comments and tags would be lost if the file were rebuilt.
    """
    baseline = tmp_path / "baseline.txt"
    old = (
        "combiner.py  gone  numpy.asarray  BOUNDARY: hand tag\n"
        "# a hand-written comment\n"
        "core.py  gone_too  numpy.asarray  TODO\n"
    )
    _use_baseline(monkeypatch, baseline, old, [("core.py", "_to_numpy")])
    _escape_triage._write_escape_baseline()
    assert baseline.read_text(encoding="utf-8") == (
        old + "core.py  _to_numpy  numpy.asarray  TODO\n"
    )


def test_write_mode_errors_when_no_escapes_were_observed(tmp_path, monkeypatch):
    """
    Pin that write mode is an error, not a quiet success, if nothing was seen.

    That is what happens when the backend was left at numpy. Without the error
    the developer would be told the baseline is up to date when nothing was
    checked.
    """
    _use_baseline(
        monkeypatch,
        tmp_path / "baseline.txt",
        "core.py  _to_numpy  numpy.asarray  TODO\n",
        [],
    )
    with pytest.raises(pytest.UsageError, match="Select a non-numpy"):
        _escape_triage._write_escape_baseline()


def test_enforce_mode_fails_the_session_only_for_a_new_escape(tmp_path, monkeypatch):
    """
    Pin the ratchet itself: an escape outside the baseline turns a passing
    session into a failing one, and a listed escape does not.

    This is what the CI enforce job relies on, and nothing else tests the
    failing direction.
    """
    monkeypatch.setattr(_escape_triage, "ENFORCE_BASELINE", True)
    monkeypatch.setattr(_escape_triage, "WRITE_BASELINE", False)
    listed = "core.py  _to_numpy  numpy.asarray  TODO\n"

    session = SimpleNamespace(exitstatus=0)
    _use_baseline(monkeypatch, tmp_path / "b.txt", listed, [("core.py", "_to_numpy")])
    _escape_triage.pytest_sessionfinish(session, 0)
    assert session.exitstatus == 0

    _use_baseline(
        monkeypatch,
        tmp_path / "b.txt",
        listed,
        [("core.py", "_to_numpy"), ("combiner.py", "average_combine")],
    )
    _escape_triage.pytest_sessionfinish(session, 0)
    assert session.exitstatus == 1


def test_usage_is_checked_when_the_conftest_is_registered_late(tmp_path, monkeypatch):
    """
    Pin that a conftest loaded during collection still gets its usage checks.

    In a ``--pyargs`` run from a directory that does not contain ccdproc,
    which is how the ``test``-factor tox envs run, ``ccdproc/conftest.py`` is
    registered only during collection, after ``pytest_sessionstart`` has
    fired. Enforce mode without the escape logger must still be rejected
    there; otherwise it passes without checking anything.
    """
    source_root = Path(escape_log.__file__).parents[1]
    monkeypatch.setenv("PYTHONPATH", str(source_root), prepend=os.pathsep)
    monkeypatch.setenv("CCDPROC_ENFORCE_ESCAPE_BASELINE", "1")
    # These may be set in the run this test is part of.
    monkeypatch.delenv("CCDPROC_LOG_ARRAY_ESCAPES", raising=False)
    monkeypatch.delenv("CCDPROC_WRITE_ESCAPE_BASELINE", raising=False)
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--pyargs", "ccdproc.tests.test_gain"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "CCDPROC_ENFORCE_ESCAPE_BASELINE=1 requires the escape logger" in (
        result.stdout + result.stderr
    )
