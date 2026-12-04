"""
pipeline_log.py — progress checkpoints shared by the per-site pipeline (01 / 01b / 02 / 04 / 05).

Why this exists: the per-site scripts are run unattended at other sites, and the only thing
that comes back is a console log. A log of bare `print("Analysis 3...")` lines cannot answer
the two questions that actually get asked — *where* did it stop, and *what* was slow — because
it has no clock and no position. This module adds both, in one greppable format:

    [CHK 04 | 7/19 | +00:04:12] Analysis 2_D: NEE component drugs pre-vaso stacked bar
    [CHK 04 | 7/19 done 1m03s] Analysis 2_D: NEE component drugs pre-vaso stacked bar

      CHK 04     the tag `grep CHK` finds, and which script emitted it
      7/19       position in the script's checkpoint list, so a truncated log still
                 says how far it got
      +00:04:12  wall time since the script started

The `done` line is emitted when the NEXT stage starts, and only for stages that took longer
than `DONE_THRESHOLD_S` (1 s) - so the log stays short but every slow stage is named next to
its own duration. An earlier version put the duration on the following stage's start line
instead, which reads as if that stage were the slow one; it is not worth the saved line.

Nothing here reads or writes data, and no call can raise: a broken checkpoint must never be
the reason a site's extract fails. `install_crash_reporter()` additionally prints the last
checkpoint reached when the script dies, so an unhandled exception in a 3,000-line flat
script names the analysis block it came from and not just a line number.

Usage (per script, once near the top):

    import pipeline_log as plog
    plog.configure("04", total=19)
    plog.install_crash_reporter()

then at each boundary:

    plog.checkpoint("Analysis 1: KM by pre-vaso NEE dose bin")
    plog.detail("Saved analysis1_km_nee_dose.png")      # indented, uncounted
    plog.finish()                                        # once, at the end

Set PIPELINE_LOG_QUIET=1 in the environment to silence everything except failures.
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from contextlib import contextmanager

__all__ = [
    "configure", "checkpoint", "detail", "banner", "finish", "require_inputs",
    "install_crash_reporter", "step", "last_checkpoint", "elapsed",
]

_T0: float = time.perf_counter()
_TAG: str = "pipeline"
_TOTAL: int | None = None
_N: int = 0
_LAST_LABEL: str | None = None
_LAST_T: float = _T0
_QUIET: bool = bool(os.environ.get("PIPELINE_LOG_QUIET"))

#: Stages faster than this get no `done` line; they are never the reason a run is slow.
DONE_THRESHOLD_S: float = 1.0


# ── formatting ────────────────────────────────────────────────────────────────

def _hms(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _dur(seconds: float) -> str:
    """Compact duration for the 'previous step took' field."""
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def _emit(line: str) -> None:
    """Print to stdout, flushed, and never raise (a log line is not worth a crash)."""
    try:
        print(line, flush=True)
    except Exception:                                   # pragma: no cover - console encoding
        try:
            sys.stdout.write(line.encode("ascii", "replace").decode("ascii") + "\n")
            sys.stdout.flush()
        except Exception:
            pass


# ── public API ────────────────────────────────────────────────────────────────

def configure(tag: str, total: int | None = None, *, reset_clock: bool = False) -> None:
    """Name the emitting script and (optionally) how many checkpoints it will emit.

    `total` is only used to render `7/19`; it is deliberately not enforced, so adding an
    analysis without updating the count degrades to `20/19` rather than to an exception.
    """
    global _TAG, _TOTAL, _N, _T0, _LAST_T, _LAST_LABEL
    _TAG = str(tag)
    _TOTAL = total
    _N = 0
    _LAST_LABEL = None
    if reset_clock:
        _T0 = time.perf_counter()
    _LAST_T = time.perf_counter()


def elapsed() -> float:
    """Seconds since the script started (or since the last configure(reset_clock=True))."""
    return time.perf_counter() - _T0


def last_checkpoint() -> str | None:
    """The most recent checkpoint label, for crash reporting."""
    return _LAST_LABEL


def _emit_done(now: float) -> None:
    """Close out the stage that was running, naming it with its own duration."""
    if _LAST_LABEL is None or _QUIET:
        return
    dt = now - _LAST_T
    if dt < DONE_THRESHOLD_S:
        return
    pos = f"{_N}/{_TOTAL}" if _TOTAL else str(_N)
    _emit(f"[CHK {_TAG} | {pos} done {_dur(dt)}] {_LAST_LABEL}")


def checkpoint(label: str) -> None:
    """Mark the start of a numbered stage, closing out the previous one."""
    global _N, _LAST_LABEL, _LAST_T
    now = time.perf_counter()
    _emit_done(now)
    _N += 1
    _LAST_LABEL = label
    _LAST_T = now
    if _QUIET:
        return
    pos = f"{_N}/{_TOTAL}" if _TOTAL else str(_N)
    _emit(f"[CHK {_TAG} | {pos} | +{_hms(now - _T0)}] {label}")


def detail(msg: str, indent: int = 1) -> None:
    """Sub-step line under the current checkpoint. Not counted, not timed."""
    if _QUIET:
        return
    _emit(f"{'  ' * indent}{msg}")


def banner(title: str, **fields) -> None:
    """Run header: what this process is, and the inputs it resolved.

    Printed before the first checkpoint so a site's log opens with the versions and paths
    needed to reproduce it. Missing input paths are flagged here rather than at first use.
    """
    if _QUIET:
        return
    _emit("=" * 72)
    _emit(f"{title}")
    _emit("=" * 72)
    try:
        import numpy
        import pandas
        _emit(f"  python {sys.version.split()[0]}  |  pandas {pandas.__version__}"
              f"  |  numpy {numpy.__version__}")
    except Exception:
        pass
    for key, value in fields.items():
        label = key.replace("_", " ")
        _emit(f"  {label:<17} {value}")
    _emit("=" * 72)


def require_inputs(**paths) -> list[str]:
    """Report which named input paths are missing, up front. Returns the missing names.

    Does not raise: some inputs are legitimately optional per site, and the caller decides.
    """
    missing = []
    for name, path in paths.items():
        try:
            ok = path is not None and os.path.exists(str(path))
        except Exception:
            ok = False
        if not ok:
            missing.append(name)
            _emit(f"  MISSING INPUT  {name}: {path}")
    return missing


def finish(note: str = "") -> None:
    """Closing line: total wall time and how many checkpoints were reached."""
    if _QUIET:
        return
    now = time.perf_counter()
    _emit_done(now)
    pos = f"{_N}/{_TOTAL}" if _TOTAL else str(_N)
    _emit(f"[CHK {_TAG} | DONE {pos} | +{_hms(now - _T0)}] {note}".rstrip())


@contextmanager
def step(label: str):
    """checkpoint() that also reports failure attribution for an indented block.

    Only usable where the work is already inside a function or block; the flat top-level
    sections of 04 use bare checkpoint() calls plus install_crash_reporter() instead, so
    that adding instrumentation never requires re-indenting an analysis.
    """
    checkpoint(label)
    try:
        yield
    except BaseException as exc:
        _emit(f"[CHK {_TAG} | FAILED at {_N}/{_TOTAL or '?'} | +{_hms(elapsed())}] "
              f"{label} -- {type(exc).__name__}: {exc}")
        raise


def install_crash_reporter() -> None:
    """Make an unhandled exception name the checkpoint it died in.

    A flat analysis script gives a traceback at module level, where the line number alone
    does not say which analysis block was running. This appends that, once, after the
    traceback (so the traceback is still the last thing a human reads being wrong).
    """
    previous = sys.excepthook

    def _hook(exc_type, exc, tb):
        try:
            previous(exc_type, exc, tb)
        except Exception:                               # pragma: no cover
            traceback.print_exception(exc_type, exc, tb)
        pos = f"{_N}/{_TOTAL}" if _TOTAL else str(_N)
        _emit(f"\n[CHK {_TAG} | FAILED after {pos} | +{_hms(elapsed())}] "
              f"last checkpoint reached: {_LAST_LABEL or '(none - failed during setup)'}")
        _emit(f"[CHK {_TAG}] {exc_type.__name__}: {exc}")

    sys.excepthook = _hook
