"""
Project package. Importing it makes console output behave identically on
Windows and Linux; see :func:`configure_stdio`.

Deliberately stdlib-only and side-effect-light: ``import src.config`` must stay
cheap, so nothing here pulls in pandas, matplotlib, or torch.
"""

from __future__ import annotations

import sys

__all__ = ["configure_stdio"]


def configure_stdio() -> None:
    """
    Force ``sys.stdout`` / ``sys.stderr`` to UTF-8, so a script's console
    output does not depend on the operating system.

    Idempotent, and a no-op wherever the streams are already UTF-8 (every
    Linux locale this project runs under, and a live Windows console).

    Notes
    -----
    On Windows, Python picks the stream encoding from the *destination*: an
    attached console gets UTF-8 through the console API, but a redirected
    stream (a pipe, a file, ``subprocess`` capture, a CI log) falls back to
    the ANSI code page, cp1252 here. The project's scripts print arrows, minus
    signs and box-drawing characters in their summaries, none of which exist
    in cp1252, so a script died with ``UnicodeEncodeError`` the moment its
    output was redirected. ``src/33`` was the worst case: the crash landed
    between its last ``print`` and its ``to_csv``, so on Windows it could not
    write its table at all.

    88 files under ``src/``, ``scripts/`` and ``tests/`` hold characters
    outside cp1252 in string literals, so transliterating them to ASCII would
    be a large, permanently re-litigated diff that also degrades the output on
    the platform where it already renders correctly. Fixing the stream instead
    is one change in one place.

    ``errors="backslashreplace"`` is the safety net for the case this cannot
    control: a stream that will not take UTF-8. Printing ``\\u2192`` is ugly,
    but it is recoverable, and it never takes a long analysis down at the last
    ``print`` before the write.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:  # pytest capture, StringIO, a closed stream
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (ValueError, OSError):
            # Detached or otherwise unreconfigurable stream. Printing is a
            # diagnostic, never a result, so this must not be fatal.
            pass


configure_stdio()
