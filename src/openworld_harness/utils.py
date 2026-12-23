"""Shared helpers for the proximus package."""

import errno
import logging
import os
import stat
from pathlib import Path
from typing import TextIO

_PACKAGE_DIR = Path(__file__).parent


def open_log(path: Path, *, append: bool = False) -> TextIO:
    """``path`` opened for writing as text, as ``Path.open`` in mode a
    (``append``) or w would, except that a symlink is never followed and
    only a regular file is written. The logs directory can be bind-mounted into
    the sandbox (Harbor's Docker environment), so a name in it may be a link to
    a host file or a FIFO the agent made there. Either raises OSError, as a
    failed write does, and nothing is written."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
    if append:
        flags |= os.O_APPEND
    fd = os.open(path, flags, 0o666)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        os.set_blocking(fd, True)
        if not append:
            os.ftruncate(fd, 0)  # only now: never truncate what was refused
        return os.fdopen(fd, "a" if append else "w")
    except BaseException:
        os.close(fd)
        raise


def read_template(name: str) -> str:
    """A prompt template from ``templates/``."""
    return (_PACKAGE_DIR / "templates" / name).read_text()


def read_script(name: str) -> str:
    """A shell script from ``scripts/``, run in the sandbox as is."""
    return (_PACKAGE_DIR / "scripts" / name).read_text()


def write_artifact(
    logs_dir: Path,
    name: str,
    content: str,
    logger: logging.Logger,
    *,
    level: int = logging.DEBUG,
) -> None:
    """Best-effort: a failed log write must never kill the run."""
    try:
        with open_log(logs_dir / name) as f:
            f.write(content)
    except OSError as e:
        logger.log(level, f"Failed to write {name}: {e}")
