"""Where this package keeps files it can make again, and writing one so a reader never sees half of it."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

__all__ = ['cache_directory', 'write_atomic']

#: The directory under the user's cache directory that holds this package's downloads and caches.
NAME = 'openglcontext-people'


def cache_directory() -> Path:
    """The directory for this package's cached files, which can be made again.

    Windows: ``%LOCALAPPDATA%``. Elsewhere: ``$XDG_CACHE_HOME``, or ``~/.cache`` when it is unset.
    """
    if sys.platform == 'win32' and os.environ.get('LOCALAPPDATA'):
        base = Path(os.environ['LOCALAPPDATA'])
    elif os.environ.get('XDG_CACHE_HOME'):
        base = Path(os.environ['XDG_CACHE_HOME'])
    else:
        base = Path.home() / '.cache'
    return base / NAME


def write_atomic(path: Path, data: bytes) -> Path:
    """Write ``data`` to ``path`` whole or not at all: a temporary file beside it, then one rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name('%s.%s.part' % (path.name, uuid.uuid4().hex))
    try:
        # An ordinary open, so the file has the permissions a new file gets (mkstemp makes it private).
        with open(staged, 'xb') as stream:
            stream.write(data)
        os.replace(staged, path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return path
