import asyncio
import contextlib
import errno
import json
import logging
import os
import re
import secrets
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment

from openworld_harness import tools, utils

# The baseline commit hashes the whole fresh workspace; large-input excludes
# keep it small, and this bound is the backstop (sentinel2's 1.33 GB of inputs
# overran the old 60 s in every cell).
GIT_TIMEOUT_SEC = 600
EXPORT_TIMEOUT_SEC = 900
# Sandbox staging directory of an export (export_submission.sh).
# Under a root-only parent, never /tmp/proximus, which the agent user owns.
EXPORT_SANDBOX_DIR = "/var/lib/proximus/export"
# Harness git writes loose objects uncompressed: zlib was most of the time of
# staging large incompressible outputs (a 3.4 GB checkpoint took 4.7 min per
# submit). Halves `git add` time on such files; the model's own git and gc are
# unaffected.
_GIT_CONFIG = (
    ("core.compression", "0"),
    ("core.looseCompression", "0"),
    # Harness git runs as root in a repository the agent user owns, so nothing
    # the model wrote into its config may run a command: no hook, fsmonitor,
    # attributes file, commit signing or signature check, or submodule (whose
    # own config the drivers below do not cover). Filter drivers are named by
    # the model, so _NO_FILTER_DRIVERS finds and empties them; the scripts'
    # porcelain diffs pass --no-ext-diff --no-textconv.
    ("core.hooksPath", "/dev/null"),
    ("core.fsmonitor", "false"),
    ("core.attributesFile", "/dev/null"),
    ("commit.gpgSign", "false"),
    ("log.showSignature", "false"),
    ("submodule.recurse", "false"),
    ("diff.ignoreSubmodules", "dirty"),
)
# Run before every harness git script. Every filter driver the repository's
# config defines (its includes too) is overridden as empty and not required,
# at command scope, which outranks the repository's own config, so no clean,
# smudge or process command it names runs as root. Subsection names cannot
# hold a newline, and are only ever data here. Command-scope config
# (GIT_CONFIG_COUNT, as safe.directory is passed) needs git 2.31 or later.
_NO_FILTER_DRIVERS = r"""_owh_n=${GIT_CONFIG_COUNT:-0}
_owh_drivers=$(cd "$wd" 2>/dev/null && git config --name-only --get-regexp '^filter\.' 2>/dev/null |
    sed -n 's/^\(filter\..*\)\.[^.]*$/\1/p' | sort -u)
while IFS= read -r _owh_d; do
    [ -n "$_owh_d" ] || continue
    for _owh_kv in clean= smudge= process= required=false; do
        export "GIT_CONFIG_KEY_$_owh_n=$_owh_d.${_owh_kv%%=*}" "GIT_CONFIG_VALUE_$_owh_n=${_owh_kv#*=}"
        _owh_n=$((_owh_n + 1))
    done
done <<OWH_DRIVERS
$_owh_drivers
OWH_DRIVERS
export GIT_CONFIG_COUNT=$_owh_n
"""
DEFAULT_SUBMISSION_TIMEOUT_SEC = 600
# Of a submission's time, what staging the live workspace may not use: the
# commit, pin and chown still need it.
STAGE_RESERVE_SEC = 60
MIN_STAGE_TIMEOUT_SEC = 30
RESTORE_TIMEOUT_SEC = 300
_FULL_COMMIT_OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


# Files of an export, besides its manifest.
EXPORT_FILES = ("sub.tar", "deleted.z")


def _create_in(dir_fd: int, name: str):
    """A new file ``name`` in ``dir_fd``, opened for writing; refuses an existing one.
    O_EXCL|O_NOFOLLOW: a name planted there (a file or a symlink) fails the create
    rather than being written through."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    return os.fdopen(os.open(name, flags, 0o644, dir_fd=dir_fd), "wb")


def _open_regular(path: Path):
    """``path`` opened for reading if it is a regular file, never through a
    symlink. A download can be a link the sandbox made (Harbor's Docker
    transport keeps links), and copying through it would read a host file into
    an export the sandbox can read back; anything but a regular file raises
    OSError, which fails the export."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{path.name} is not a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


# os.link errors that mean "no hard link here", not "the name is taken".
_NO_LINK = {
    errno.EXDEV,
    errno.EPERM,
    errno.EMLINK,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.ENOSYS,
}


def _place(src, source: Path, dir_fd: int, name: str) -> None:
    """Put the download ``src``, open from ``source``, into ``dir_fd`` as ``name``.
    A hard link when ``source`` is on the same filesystem as ``dir_fd`` (the
    host staging directory and the logs on one volume), so an export of up to
    ``submission_export_max_mb`` is never held twice while it is assembled; a
    copy otherwise. Either way a name already there fails (EEXIST, as
    ``_create_in``'s O_EXCL does), and the link is checked to be the inode that
    was opened as a regular file."""
    try:
        os.link(source, name, dst_dir_fd=dir_fd, follow_symlinks=False)
    except OSError as e:
        if e.errno not in _NO_LINK:
            raise
        with _create_in(dir_fd, name) as out:
            shutil.copyfileobj(src, out)
        return
    opened = os.fstat(src.fileno())
    linked = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    if (linked.st_dev, linked.st_ino) != (opened.st_dev, opened.st_ino):
        raise OSError(errno.EINVAL, "the download changed while it was placed", name)
    os.fchmod(src.fileno(), 0o644)  # as _create_in makes a copy


def _open_parent(dest: Path) -> int:
    """``dest``'s parent directory, made if missing and opened without following
    a link at its name. Every step of an export inside it then goes through this
    fd, so an agent that swaps the parent for a link (it is in, or one below,
    ``logs_dir``, which Harbor's Docker environment mounts into the sandbox)
    gets a failed export, never one written where the link points. ``logs_dir``
    itself is the mount point, which the sandbox cannot replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    return os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def _write_export(
    parent_fd: int, prefix: str, files: dict[str, Path], manifest: bytes
) -> str:
    """The name of a new directory in ``parent_fd`` holding ``files`` (linked or
    copied, see ``_place``) and ``manifest.json``. It is made fresh (an
    unpredictable name, mode 0700, refused if anything is there), and every file
    is placed through its fd, refusing a name already there, so nothing planted
    beside it is ever written through or in the way."""
    built = f"{prefix}{secrets.token_hex(8)}"
    os.mkdir(built, 0o700, dir_fd=parent_fd)
    try:
        fd = os.open(
            built, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd
        )
        try:
            for name, source in files.items():
                with _open_regular(source) as src:
                    _place(src, source, fd, name)
            with _create_in(fd, "manifest.json") as out:
                out.write(manifest)
            os.fchmod(fd, 0o755)  # through the fd, not a path the agent could swap
        finally:
            os.close(fd)
    except BaseException:
        _remove(built, parent_fd)
        raise
    return built


def _install(built: str, dest: str, parent_fd: int) -> None:
    """Make ``built`` the directory at ``dest``, both names in ``parent_fd``.
    Whatever is at ``dest`` -- the previous export, or a file, symlink or tree
    planted there, removable or not -- is first renamed aside (a rename in the same
    parent never follows a link or looks inside). A name planted at ``dest``
    between the two renames fails the second; it is moved aside too and the
    install is tried again, and one that is gone again before it is moved aside
    is simply passed over. Once ``built`` is in place every set-aside name is
    removed as far as it can be. If the install fails, the first one set aside
    (the previous export) is put back, or left aside if ``dest`` is taken, never
    discarded."""
    asides: list[str] = []
    try:
        for attempt in range(3):
            if _exists(dest, parent_fd):
                aside = f".{dest}.old-{secrets.token_hex(8)}"
                try:
                    os.rename(dest, aside, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                except FileNotFoundError:
                    pass  # gone since; nothing to set aside
                else:
                    asides.append(aside)
            try:
                os.rename(built, dest, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            except OSError:
                if attempt < 2:
                    continue
                raise
            for aside in asides:
                _remove(aside, parent_fd)
            return
    except BaseException:
        # On any failure, not only the last rename's.
        if asides:
            previous, *planted = asides
            # dest taken: the previous export stays aside, not discarded.
            with contextlib.suppress(OSError):
                os.rename(previous, dest, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            for name in planted:
                _remove(name, parent_fd)
        _remove(built, parent_fd)
        raise


def _exists(name: str, dir_fd: int) -> bool:
    """Whether ``name`` is in ``dir_fd``, a symlink counting as itself."""
    try:
        os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _remove(name: str, dir_fd: int) -> None:
    """Remove ``name`` in ``dir_fd`` as far as it can be, following no symlink."""
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except OSError:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(name, dir_fd=dir_fd, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            os.unlink(name, dir_fd=dir_fd)


def _assemble(
    dest: Path, manifest: dict[str, Any], staging: Path, stop: threading.Event
) -> dict[str, Any]:
    """Write the export downloaded into ``staging`` to ``dest`` (the tail of
    ``export``, run in a thread), then remove ``staging``. With ``stop`` set
    before the install starts, nothing is installed; an install already under
    way finishes."""
    try:
        if stop.is_set():
            return manifest
        parent_fd = _open_parent(dest)
        try:
            prefix = f".{dest.name}.new-"
            files = (
                {name: staging / name for name in EXPORT_FILES}
                if manifest["ok"]
                else {}
            )
            try:
                built = _write_export(
                    parent_fd, prefix, files, json.dumps(manifest, indent=2).encode()
                )
            except OSError as e:
                if not files:
                    raise
                # Only a name planted in the fresh directory, or a download that
                # is not a regular file, gets here. Leave a failed export's
                # manifest instead, so dest still describes this attempt.
                manifest["ok"] = False
                manifest["reason"] = f"{type(e).__name__}: {e}"[:300]
                built = _write_export(
                    parent_fd, prefix, {}, json.dumps(manifest, indent=2).encode()
                )
            if stop.is_set():
                _remove(built, parent_fd)
                return manifest
            _install(built, dest.name, parent_fd)
            return manifest
        finally:
            os.close(parent_fd)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


@dataclass
class Submission:
    """A recorded submission."""

    hash: str
    description: str
    duration_sec: float
    # True when the harness itself made the commit (a commitless submit on
    # a dirty tree); mirrored to the record row as ``harness_commit``.
    harness_committed: bool = False
    # The row's number, as list_submissions shows it (failed calls count).
    index: int = 0


class SubmissionError(Exception):
    """A submit call that could not be recorded."""


class Submissions:
    """Prepares the workspace repository, pins submitted commits, and
    records one ``submissions.jsonl`` row per submit call.

    All harness git runs as root. Empty/HEAD submit snapshots the live
    workspace so a model that cannot invoke git still has a pin; when
    that snapshot makes a commit, the row is flagged ``harness_commit``."""

    def __init__(
        self,
        logs_dir: Path,
        environment: BaseEnvironment,
        *,
        workdir: str,
        elapsed_sec: Callable[[], float],
        logger: logging.Logger,
        git_excludes: list[str] | None = None,
        submission_timeout_sec: int = DEFAULT_SUBMISSION_TIMEOUT_SEC,
    ):
        self._record_path = logs_dir / "submissions.jsonl"
        self._environment = environment
        self._workdir = workdir
        self._elapsed_sec = elapsed_sec
        self._logger = logger
        self._git_excludes = list(git_excludes or [])
        self._submission_timeout_sec = int(submission_timeout_sec)
        self._submissions: list[dict[str, Any]] = []

    async def _git_exec(self, script: str, env: dict[str, str], timeout_sec: int):
        """Run a harness git script as root, not as the agent user. A result
        from a stopped container raises EnvironmentGoneError.

        Root git refuses the agent-owned workspace repo ("dubious ownership")
        unless safe.directory covers it. Injected as GIT_CONFIG_* env — every
        git subcommand in every script inherits it, on any task image, without
        mutating the image's git config. Without it, every submit fails on
        an image that lacks the setting, and the trial is left ungradable."""
        config = (("safe.directory", self._workdir), *_GIT_CONFIG)
        git_env = {"GIT_CONFIG_COUNT": str(len(config))}
        for i, (key, value) in enumerate(config):
            git_env[f"GIT_CONFIG_KEY_{i}"] = key
            git_env[f"GIT_CONFIG_VALUE_{i}"] = value
        result = await self._environment.exec(
            _NO_FILTER_DRIVERS + script,
            env={**git_env, **env},
            timeout_sec=timeout_sec,
            user="root",
        )
        tools.raise_if_exec_result_gone(result)
        return result

    async def ensure_git(self) -> None:
        """Make the workspace a git repository."""
        result = await self._git_exec(
            utils.read_script("ensure_git.sh"),
            {
                "wd": self._workdir,
                # Newline-joined: gitwildmatch patterns cannot contain
                # newlines, so the join is unambiguous for the script.
                "exclude_patterns": "\n".join(self._git_excludes),
            },
            GIT_TIMEOUT_SEC,
        )
        if result.return_code != 0:
            detail = tools.format_exec_output(result.stdout, result.stderr)
            raise RuntimeError(
                f"workspace cannot host submissions: "
                f"{tools.truncate_middle(detail, 300)}"
            )
        for line in str(result.stdout or "").splitlines():
            if line.startswith("gitlinks:"):
                self._logger.warning(
                    "Workspace contains nested git repositories (%s): submissions "
                    "do not capture their files and the end-of-run restore does "
                    "not touch them.",
                    line.removeprefix("gitlinks:").strip(),
                )

    async def submit(self, ref: str, *, auto: bool = False) -> Submission:
        """Pin ``ref`` as the next submission and record the row. Raises
        ``SubmissionError`` after recording the failure; a dead sandbox
        propagates as ``EnvironmentGoneError`` before anything is recorded.
        ``auto`` marks the harness's end-of-run submission so analysis can
        tell it from ones the model chose to make; it is committed without
        moving HEAD or the index."""
        started = time.monotonic()
        try:
            # Pinned under the row's number, the one the model is shown.
            hash_, description, harness_committed = await self._resolve_and_pin(
                len(self._submissions) + 1, ref, keep_head=auto
            )
        except SubmissionError as e:
            failure: dict[str, Any] = {
                "event": "submission",
                "index": len(self._submissions) + 1,
                "ok": False,
                "hash": "",
                "record_sec": self._since(started),
                "elapsed_sec": round(self._elapsed_sec(), 1),
                "error": str(e),
            }
            if auto:
                failure["auto"] = True
            self._append(failure)
            raise
        submission = Submission(
            hash_,
            description,
            self._since(started),
            harness_committed,
            index=len(self._submissions) + 1,
        )
        entry: dict[str, Any] = {
            "event": "submission",
            "index": submission.index,
            "ok": True,
            "hash": submission.hash,
            "record_sec": submission.duration_sec,
            "elapsed_sec": round(self._elapsed_sec(), 1),
        }
        if auto:
            entry["auto"] = True
        if submission.harness_committed:
            # The harness committed the live workspace for this pin (the
            # model gave no commit); flagged like ``auto`` so analysis can
            # tell harness-made commits from ones the model created.
            entry["harness_commit"] = True
        if submission.description:
            entry["description"] = submission.description
        self._append(entry)
        return submission

    async def matches_winner(self, ref: str, winner: str) -> bool:
        """True when a confirming submit names the current ``winner``: a
        bare/HEAD ref must match the live tree (the agent often cannot
        commit, so HEAD may be stale); an explicit ref must resolve to it.
        A dead sandbox propagates; any other failure reads as "does not
        match" so confirm records a fresh snapshot."""
        try:
            result = await self._git_exec(
                utils.read_script("matches_winner.sh"),
                {"wd": self._workdir, "winner": winner, "commit": ref},
                self._submission_timeout_sec,
            )
        except tools.EnvironmentGoneError:
            raise
        except Exception as e:
            tools.raise_if_environment_gone(e)
            return False
        return result.return_code == 0

    async def _resolve_and_pin(
        self, index: int, ref: str, *, keep_head: bool = False
    ) -> tuple[str, str, bool]:
        """Run ``record_commit.sh``; returns (hash, subject,
        harness_committed). ``keep_head`` snapshots without moving HEAD or
        the index (the exit snapshot). Raises ``SubmissionError`` with
        model-readable guidance."""
        try:
            result = await self._git_exec(
                utils.read_script("record_commit.sh"),
                {
                    "wd": self._workdir,
                    "commit": ref,
                    "idx": str(int(index)),
                    "stage_timeout": self._stage_timeout_sec(),
                    "keep_head": "1" if keep_head else "",
                },
                self._submission_timeout_sec,
            )
        except TimeoutError as e:
            # Modal's SandboxTimeoutError subclasses TimeoutError but means
            # the sandbox died — classify before recording a failure.
            tools.raise_if_environment_gone(e)
            raise SubmissionError(
                f"recording timed out after {self._submission_timeout_sec:g}s"
            ) from None
        except tools.EnvironmentGoneError:
            raise
        except Exception as e:
            tools.raise_if_environment_gone(e)
            raise SubmissionError(f"recording failed: {e}") from e
        if result.return_code != 0:
            detail = tools.format_exec_output(result.stdout, result.stderr)
            raise SubmissionError(tools.truncate_middle(detail, 500))
        return self._parse_record_output(str(result.stdout or ""))

    def _stage_timeout_sec(self) -> str:
        """Seconds staging may take, or "" (unbounded) when the submission's
        time cannot fit the bound plus its cleanup: the exec's own timeout
        would then kill git first and skip the cleanup."""
        stage = int(self._submission_timeout_sec - STAGE_RESERVE_SEC)
        return str(stage) if stage >= MIN_STAGE_TIMEOUT_SEC else ""

    @staticmethod
    def _parse_record_output(stdout: str) -> tuple[str, str, bool]:
        """Lenient on purpose: a zero exit already means the ref was pinned,
        so a malformed line degrades to empty fields, never to a failure."""
        hash_ = ""
        description = ""
        harness_committed = False
        for line in stdout.strip().splitlines():
            if line.startswith("subject="):
                description = line.removeprefix("subject=").strip()
            elif line.startswith("hash="):
                hash_ = line.removeprefix("hash=").strip()
            elif line.startswith("committed="):
                harness_committed = line.removeprefix("committed=").strip() == "1"
        return hash_, description, harness_committed

    @staticmethod
    def _since(started: float) -> float:
        return round(time.monotonic() - started, 3)

    def _append(self, entry: dict[str, Any]) -> None:
        """In memory always, to the JSONL best-effort."""
        self._submissions.append(entry)
        try:
            self._record_path.parent.mkdir(parents=True, exist_ok=True)
            with utils.open_log(self._record_path, append=True) as f:
                f.write(json.dumps({"ts": time.time(), **entry}) + "\n")
        except Exception as e:
            self._logger.warning(f"Could not write submissions.jsonl: {e}")

    def valid_hash_count(self) -> int:
        """Successful rows that carry a complete Git object id."""
        return len(self._restorable())

    def _restorable(self) -> list[dict[str, Any]]:
        return [
            entry
            for entry in self._submissions
            if entry.get("ok")
            and isinstance(entry.get("hash"), str)
            and _FULL_COMMIT_OID.fullmatch(entry["hash"]) is not None
        ]

    def summary(self) -> list[dict[str, Any]]:
        """Per-submission rows for run metadata and ``list_submissions``."""
        return [
            {k: v for k, v in entry.items() if k != "event"}
            for entry in self._submissions
        ]

    def _winner(self) -> dict[str, Any] | None:
        winners = self._restorable()
        chosen = [entry for entry in winners if not entry.get("auto")] or winners
        return chosen[-1] if chosen else None

    def winner_hash(self) -> str | None:
        """The commit grading restores: the newest successful submission the
        model made, else the newest end-of-run auto-submission. A run that
        times out after submitting is graded on the tracked files the model
        submitted, not on its later edits to them; files it created after that
        submission stay in place (restore_winner.sh), and the auto row stays
        on the record."""
        winner = self._winner()
        return None if winner is None else winner["hash"]

    def winner_index(self) -> int | None:
        """The ``index`` of the row ``winner_hash`` comes from."""
        winner = self._winner()
        return None if winner is None else winner["index"]

    async def export(
        self, index: int, commit: str, dest: Path, max_mb: int | None
    ) -> dict[str, Any]:
        """Copy submission #``index`` off the sandbox into ``dest`` for a
        regrade after a sandbox death: ``sub.tar`` (the files it adds or
        changes against the run's baseline, from the commit) and
        ``deleted.z``, plus ``manifest.json``. ``dest`` always describes the
        newest export attempt: a failed one leaves only its manifest
        (``ok: false``), never an older submission's files. A dead sandbox
        raises EnvironmentGoneError and leaves ``dest`` as it was."""
        manifest: dict[str, Any] = {
            "index": index,
            "commit": commit,
            # Where a replay unpacks sub.tar (paths in it are relative to it).
            "workdir": self._workdir,
            "ok": False,
            "started_elapsed_sec": round(self._elapsed_sec(), 1),
        }
        # dest can sit in a directory bind-mounted into the sandbox: downloads
        # land in a host-only directory, and the export is assembled in a fresh
        # one beside dest (_write_export), never in a fixed path the agent can
        # plant names in.
        staging = Path(tempfile.mkdtemp(prefix="proximus-export-"))
        try:
            await self._export_into(commit, max_mb, manifest, staging)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        # The assembly copies up to the whole export again, so it runs in a
        # thread, off the event loop the model's timed loop shares. A cancel sets
        # a stop flag the thread checks before writing and again before
        # installing: one that lands before the install installs nothing, one
        # that lands later lets the install finish (renames only), so dest holds
        # a complete export, the previous one or this one.
        # Either way the cancellation waits for the thread, so nothing lands
        # after the caller moved on. The thread owns staging.
        stop = threading.Event()
        work = asyncio.ensure_future(
            asyncio.to_thread(_assemble, dest, manifest, staging, stop)
        )
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            stop.set()
            with contextlib.suppress(BaseException):
                await work
            raise

    async def _export_into(
        self,
        commit: str,
        max_mb: int | None,
        manifest: dict[str, Any],
        staging: Path,
    ) -> None:
        """Run the export in the sandbox and download it into ``staging``,
        filling ``manifest``; ``_assemble`` writes it to ``dest``."""
        started = time.monotonic()
        sandbox_alive = True
        try:
            result = await self._git_exec(
                utils.read_script("export_submission.sh"),
                {
                    "wd": self._workdir,
                    "commit": commit,
                    "out_dir": EXPORT_SANDBOX_DIR,
                    "max_kb": str(int(max_mb) * 1024) if max_mb else "",
                },
                EXPORT_TIMEOUT_SEC,
            )
            if result.return_code != 0:
                detail = tools.format_exec_output(result.stdout, result.stderr)
                manifest["reason"] = tools.truncate_middle(detail, 300)
                manifest["exit_code"] = result.return_code
            else:
                for line in str(result.stdout or "").splitlines():
                    key, _, value = line.partition("=")
                    if key in ("bytes", "files", "deleted"):
                        manifest[key] = int(value) if value.isdigit() else value
                    elif key == "base":
                        manifest["base"] = value
                for name in EXPORT_FILES:
                    await self._environment.download_file(
                        f"{EXPORT_SANDBOX_DIR}/{name}", staging / name
                    )
                manifest["ok"] = True
        except Exception as e:
            try:
                if isinstance(e, tools.EnvironmentGoneError):
                    raise
                tools.raise_if_environment_gone(e)
            except tools.EnvironmentGoneError:
                sandbox_alive = False
                raise
            manifest["reason"] = f"{type(e).__name__}: {e}"[:300]
        except BaseException:
            # Cancelled (the run is ending): no export written, no sandbox calls.
            sandbox_alive = False
            raise
        finally:
            if sandbox_alive:
                with contextlib.suppress(Exception):
                    await self._environment.exec(
                        f"rm -rf {EXPORT_SANDBOX_DIR}", timeout_sec=60, user="root"
                    )
        manifest["export_sec"] = self._since(started)

    async def restore_winner(self) -> bool:
        """Restore the winning commit; True once the workspace holds it. A
        dead sandbox raises EnvironmentGoneError; other failures are logged."""
        winner = self.winner_hash()
        if not winner:
            self._logger.warning("Winner restore skipped: no valid submission exists.")
            return False
        try:
            result = await self._git_exec(
                utils.read_script("restore_winner.sh"),
                {"wd": self._workdir, "winner": winner},
                RESTORE_TIMEOUT_SEC,
            )
        except tools.EnvironmentGoneError:
            raise
        except Exception as e:
            tools.raise_if_environment_gone(e)
            self._logger.warning(f"Winner restore failed: {e}")
            return False
        if result.return_code != 0:
            detail = tools.format_exec_output(result.stdout, result.stderr)
            self._logger.warning(
                f"Winner restore failed: {tools.truncate_middle(detail, 300)}"
            )
            return False
        self._logger.info(f"Restored winning submission {winner[:12]}.")
        return True
