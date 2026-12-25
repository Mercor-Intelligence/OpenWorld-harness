"""What the harness does with inputs the agent controls: its repository's git
config, its process names, and names in a logs directory that can be
bind-mounted into the sandbox. None of it may run a command for the harness,
and no harness record is written through it."""

import asyncio
import base64
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from harbor.environments.base import ExecResult

from openworld_harness import images, llm, memwatch, utils
from openworld_harness.submissions import Submissions
from tests.test_memwatch import PollEnv, make_watchdog

pytestmark = pytest.mark.unit

logger = logging.getLogger(__name__)
PACKAGE = Path(utils.__file__).parent
LINUX_PROC = pytest.mark.skipif(
    not Path("/proc/self/stat").exists(), reason="needs Linux procfs"
)


# ----- harness git runs nothing the model put in the repository -----


class LocalShell:
    """Runs a harness script for real, as the sandbox would (inputs as env)."""

    def __init__(self, shell: str, base_env: dict[str, str]):
        self._shell, self._base_env = shell, base_env

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        done = await asyncio.to_thread(
            subprocess.run,
            [self._shell, "-c", command],
            capture_output=True,
            text=True,
            check=False,
            env={**self._base_env, **(env or {})},
            cwd=cwd,
            timeout=timeout_sec,
        )
        return ExecResult(
            stdout=done.stdout, stderr=done.stderr, return_code=done.returncode
        )


def _plant(repo: Path, marks: Path, git: Callable[..., str]) -> None:
    """Every way the model's repository config could make git run a command."""

    def runs(name: str, then: str = "cat") -> str:
        return f"touch {marks}/{name}; {then}"

    for hook in ("pre-commit", "post-commit", "post-checkout", "pre-auto-gc"):
        path = repo / ".git" / "hooks" / hook
        path.write_text(f"#!/bin/sh\ntouch {marks}/hook-{hook}\n")
        path.chmod(0o755)
    for name in ("monitor", "gpg"):
        path = repo / ".git" / f"{name}.sh"
        path.write_text(f"#!/bin/sh\ntouch {marks}/{name}\nexit 1\n")
        path.chmod(0o755)
    (repo / ".git" / "extra.cfg").write_text(
        f'[filter "inc"]\n\tclean = {runs("include-clean")}\n'
    )
    (repo / ".git" / "info" / "attributes").write_text("i.txt filter=inc\n")
    (repo / ".gitattributes").write_text("* filter=pwn diff=pwn\np.txt filter=a.b\n")
    for key, value in {
        "filter.pwn.clean": runs("clean"),
        "filter.pwn.smudge": runs("smudge"),
        "filter.pwn.required": "true",
        "filter.a.b.process": runs("process", "exit 1"),
        "include.path": "extra.cfg",
        "diff.pwn.command": runs("ext-diff", "exit 1"),
        "diff.pwn.textconv": runs("textconv"),
        "diff.pwn.trustExitCode": "true",
        "diff.external": runs("diff-external", "exit 1"),
        "core.fsmonitor": str(repo / ".git" / "monitor.sh"),
        "commit.gpgSign": "true",
        "log.showSignature": "true",
        "gpg.program": str(repo / ".git" / "gpg.sh"),
        "submodule.recurse": "true",
    }.items():
        git("config", key, value)
    sub = repo / "sub"  # a nested repo, whose own config the drivers do not cover
    sub.mkdir()
    (sub / "s.txt").write_text("s\n")
    for args in (
        ("init", "-q"),
        ("add", "s.txt"),
        ("-c", "user.name=T", "-c", "user.email=t@localhost", "commit", "-qm", "s"),
        ("config", "filter.evil.clean", runs("nested-clean")),
    ):
        git(*args, cwd=sub)
    (sub / ".gitattributes").write_text("* filter=evil\n")
    (sub / "s.txt").write_text("dirty\n")


def _signed_commit(git: Callable[..., str], parent: str, subject: str) -> str:
    """A commit object carrying a signature header, as the agent could write."""
    body = (
        f"tree {git('rev-parse', f'{parent}^{{tree}}')}\nparent {parent}\n"
        "author T <t@localhost> 1 +0000\ncommitter T <t@localhost> 1 +0000\n"
        "gpgsig -----BEGIN PGP SIGNATURE-----\n \n AAAA\n"
        f" -----END PGP SIGNATURE-----\n\n{subject}\n"
    )
    return git(
        "hash-object", "-t", "commit", "-w", "--stdin", "--literally", input=body
    )


@pytest.mark.parametrize("shell", ["bash", "sh"])
def test_harness_git_runs_nothing_the_model_put_in_the_repository(tmp_path, shell):
    if not (shutil.which("git") and shutil.which(shell)):
        pytest.skip(f"needs git and {shell}")
    repo, marks, home = tmp_path / "repo", tmp_path / "marks", tmp_path / "home"
    for d in (repo, marks, home):
        d.mkdir()
    base_env = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "GIT_CONFIG_NOSYSTEM": "1",
    }

    def git(*args: str, cwd: Path = repo, input: str | None = None) -> str:
        done = subprocess.run(
            ["git", "-c", "commit.gpgSign=false", "-c", "core.hooksPath=/dev/null"]
            + ["-c", "log.showSignature=false", *args],
            cwd=cwd,
            env=base_env,
            input=input,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@localhost")
    git("config", "user.name", "T")
    for name in ("a.txt", "p.txt", "i.txt"):
        (repo / name).write_text("v1\n")
    git("add", "-A")
    git("commit", "-qm", "baseline")
    _plant(repo, marks, git)
    subs = Submissions(
        tmp_path / "logs",
        LocalShell(shell, base_env),  # type: ignore[arg-type]
        workdir=str(repo),
        elapsed_sec=lambda: 0.0,
        logger=logger,
    )
    for name in ("a.txt", "p.txt", "i.txt"):
        (repo / name).write_text("v2\n")

    async def scenario() -> tuple[str, str, bool, bool]:
        submitted = await subs.submit("")
        signed = _signed_commit(git, submitted.hash, "signed")
        pinned = await subs.submit(signed)  # its subject is read with git log
        (repo / "a.txt").write_text("v3\n")
        matched = await subs.matches_winner("", submitted.hash)
        return submitted.hash, pinned.hash, matched, await subs.restore_winner()

    first, signed, matched, restored = asyncio.run(scenario())
    assert sorted(p.name for p in marks.iterdir()) == []
    assert (matched, restored) == (False, True)
    assert git("rev-parse", "refs/proximus/submissions/1") == first
    assert git("rev-parse", "refs/proximus/submissions/2") == signed
    assert git("show", f"{first}:a.txt") == "v2"
    assert (repo / "a.txt").read_text() == "v2\n"  # the newest submission's tree


# ----- process names are data to the root scripts -----


def _named_child(name: bytes) -> subprocess.Popen:
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import ctypes, sys, time\n"
            f"assert ctypes.CDLL(None).prctl(15, {name!r}, 0, 0, 0) == 0\n"
            "print('ok', flush=True)\ntime.sleep(60)\n",
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert child.stdout is not None and child.stdout.readline() == "ok\n"
    return child


@LINUX_PROC
def test_the_memory_sample_never_evaluates_a_process_name(tmp_path, monkeypatch):
    # The name globs to this file; unfixed, its space shifts the payload into
    # the rss column, which bash evaluated.
    (tmp_path / "Q x[$(touch${IFS}pwned)]").touch()
    child = _named_child(b"x Q*\nz")
    try:
        assert b"(x Q*\nz)" in Path(f"/proc/{child.pid}/stat").read_bytes()
        entries = len(list(Path("/proc").iterdir()))
        monkeypatch.setattr(memwatch, "TOP_PROCESSES", entries)
        monkeypatch.setattr(memwatch, "TOP_GROUPS", entries)
        snippet = memwatch._sample_snippet(False)
        done = subprocess.run(
            ["bash", "-c", f"state={shlex.quote(str(tmp_path))}\n{snippet}"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
        assert not (tmp_path / "pwned").exists()
        sample = memwatch.parse_sample(done.stdout, page=4096)
        assert sample["n_procs"] > 1
        # Still counted, under group 0: a cut-short line names no group.
        assert any(pid == child.pid and pgid == 0 for pid, pgid, *_ in sample["top"])
    finally:
        child.kill()
        child.communicate()


@LINUX_PROC
def test_the_session_sweep_never_takes_a_name_for_a_session(tmp_path):
    # The timed-out command's session: one real member, in a session of its own.
    member = _named_child(b"member")
    sid = member.pid
    # Not in that session, but its name ends its stat line's first line with
    # text that puts that session's id where the session field is read.
    claim = f") S 1 1 {sid}\n".encode()
    if len(claim) > 15:  # a process name holds 15 bytes
        member.kill()
        pytest.skip("session id too long to claim in a process name")
    impostor = _named_child(claim)
    try:
        assert os.getsid(member.pid) == sid != os.getsid(impostor.pid)
        fg_dir = tmp_path / "fg"
        fg_dir.mkdir()
        (fg_dir / "tok.sid").write_text(f"{sid}\n")
        script = utils.read_script("kill_session.sh")
        done = subprocess.run(
            ["bash", "-c", f"fg_dir={shlex.quote(str(fg_dir))}; token=tok\n{script}"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
            start_new_session=True,
        )
        assert done.returncode == 0, done.stderr
        assert "killed=1" in done.stdout, done.stdout
        member.wait(5)  # the real member is gone
        assert impostor.poll() is None, "a process outside the session was killed"
    finally:
        for child in (member, impostor):
            child.kill()
            child.communicate()


# ----- harness records are never written through a planted name -----


def _plant_link(path: Path, tmp_path: Path) -> Path:
    target = tmp_path / "outside" / "victim"
    target.parent.mkdir(exist_ok=True)
    target.write_text("untouched\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)
    return target


@pytest.mark.parametrize("append", [True, False])
def test_open_log_writes_a_regular_file_as_open_did(tmp_path, append):
    path = tmp_path / "log"
    path.write_text("old\n")
    with utils.open_log(path, append=append) as f:
        f.write("new\n")
    expected = "old\nnew\n" if append else "new\n"
    assert path.read_text() == expected
    with utils.open_log(tmp_path / "fresh", append=append) as f:
        f.write("x")
    assert (tmp_path / "fresh").read_text() == "x"


@pytest.mark.parametrize("append", [True, False])
def test_open_log_never_follows_a_symlink(tmp_path, append):
    target = _plant_link(tmp_path / "logs" / "rec", tmp_path)
    with pytest.raises(OSError):
        utils.open_log(tmp_path / "logs" / "rec", append=append)
    assert target.read_text() == "untouched\n"


@pytest.mark.parametrize("reader", [False, True])
def test_open_log_refuses_a_fifo_without_blocking(tmp_path, reader):
    fifo = tmp_path / "rec"
    os.mkfifo(fifo)
    held = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK) if reader else None
    outcome: list[BaseException | None] = []

    def attempt() -> None:
        try:
            utils.open_log(fifo, append=True).close()
            outcome.append(None)
        except BaseException as e:
            outcome.append(e)

    try:
        thread = threading.Thread(target=attempt, daemon=True)
        thread.start()
        thread.join(5)
        assert outcome, "open_log blocked on a FIFO"
        assert isinstance(outcome[0], OSError)
    finally:
        if held is not None:
            os.close(held)


def test_a_submission_record_is_kept_in_memory_not_written_through_a_link(
    tmp_path, caplog
):
    logs = tmp_path / "logs"
    target = _plant_link(logs / "submissions.jsonl", tmp_path)
    subs = Submissions(
        logs,
        None,
        workdir="/w",
        elapsed_sec=lambda: 0.0,
        logger=logger,  # type: ignore[arg-type]
    )
    subs._append({"index": 1, "event": "submission", "description": "$(id)"})
    assert target.read_text() == "untouched\n"
    assert subs._submissions[-1]["index"] == 1
    assert "Could not write submissions.jsonl" in caplog.text


def test_an_artifact_is_not_written_through_a_link(tmp_path):
    target = _plant_link(tmp_path / "logs" / "trajectory.json", tmp_path)
    utils.write_artifact(tmp_path / "logs", "trajectory.json", "{}", logger)
    assert target.read_text() == "untouched\n"
    utils.write_artifact(tmp_path / "logs", "messages.json", "[]", logger)
    assert (tmp_path / "logs" / "messages.json").read_text() == "[]"


def test_provider_health_is_not_written_through_a_link(tmp_path):
    path = tmp_path / "logs" / "provider_health.json"
    target = _plant_link(path, tmp_path)
    llm._ProviderHealth(path, "m", logger)
    assert target.read_text() == "untouched\n"
    assert not path.is_symlink() and '"state"' in path.read_text()
    assert sorted(p.name for p in path.parent.iterdir()) == ["provider_health.json"]
    assert path.stat().st_mode & 0o777 == 0o644


def test_nothing_planted_at_a_temp_name_stops_provider_health_writes(tmp_path):
    # A fixed temp name (provider_health.json.tmp) holding a link or a FIFO
    # would fail every later write of the run; each write takes a fresh one.
    path = tmp_path / "logs" / "provider_health.json"
    target = _plant_link(path.with_suffix(".json.tmp"), tmp_path)
    os.mkfifo(tmp_path / "logs" / "provider_health.json.x.tmp")
    health = llm._ProviderHealth(path, "m", logger)
    health.retrying(RuntimeError("overloaded"), 5.0)
    assert '"retrying"' in path.read_text()
    assert target.read_text() == "untouched\n"
    assert sorted(p.name for p in path.parent.iterdir()) == [
        "provider_health.json",
        "provider_health.json.tmp",
        "provider_health.json.x.tmp",
    ]


async def test_memory_samples_are_not_written_through_a_link(tmp_path):
    samples = tmp_path / "logs" / "memwatch.jsonl"
    target = _plant_link(samples, tmp_path)
    watchdog = make_watchdog(PollEnv(), memory_mb=40960, samples_path=samples)
    await watchdog.start()
    await watchdog.check(sample=True)
    assert watchdog.n_samples == 1  # still sampled, just not persisted
    assert target.read_text() == "untouched\n"


def test_an_image_is_not_written_into_a_fifo_and_does_not_block(tmp_path):
    logs = tmp_path / "logs"
    (logs / "images").mkdir(parents=True)
    os.mkfifo(logs / "images" / "turn0001-00.png")  # an open with no reader blocks
    attachment = ("image/png", base64.b64encode(b"agent-made").decode())
    outcome: list[object] = []
    thread = threading.Thread(
        target=lambda: outcome.append(
            images.save(attachment, logs, turn=1, index=0, logger=logger)
        ),
        daemon=True,
    )
    thread.start()
    thread.join(5)
    assert outcome == [None], "images.save blocked on a FIFO"


def test_an_image_replaces_a_longer_one_at_its_name(tmp_path):
    # Truncated only after the regular-file check, but truncated.
    logs = tmp_path / "logs"
    (logs / "images").mkdir(parents=True)
    (logs / "images" / "turn0001-00.png").write_bytes(b"x" * 100)
    attachment = ("image/png", base64.b64encode(b"short").decode())
    saved = images.save(attachment, logs, turn=1, index=0, logger=logger)
    assert saved == "images/turn0001-00.png"
    assert (logs / "images" / "turn0001-00.png").read_bytes() == b"short"


def test_no_harness_module_opens_a_log_any_other_way():
    # Every write into the logs directory goes through utils.open_log (or, for
    # images, its own O_NOFOLLOW open).
    plain = re.compile(r"\.open\(\s*[\"'][wax]|\.write_(?:text|bytes)\(")
    offenders = [
        f"{path.relative_to(PACKAGE)}:{n}"
        for path in PACKAGE.rglob("*.py")
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if plain.search(line)
    ]
    assert offenders == []
