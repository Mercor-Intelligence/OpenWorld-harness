"""A timed-out command's exit code is read as its own user, never by root."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from harbor.environments.base import ExecResult

from openworld_harness.tools import ToolExecutor, parse_kill_session

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


class LocalEnv:
    """Runs each exec with local bash and records the user it asked for."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls.append((command, user))
        done = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
        return ExecResult(
            stdout=done.stdout, stderr=done.stderr, return_code=done.returncode
        )


async def kill_session(fg_dir: Path) -> tuple[str | None, LocalEnv]:
    env = LocalEnv()
    executor = ToolExecutor(env, foreground_sessions=True, fg_dir=str(fg_dir))  # type: ignore[arg-type]
    return (await executor._kill_session("tok")).rc, env


@pytest.mark.parametrize("rc", ["0", "137"])
async def test_an_exit_code_is_passed_on(tmp_path, rc):
    (tmp_path / "tok.rc").write_text(f"{rc}\n")
    assert (await kill_session(tmp_path))[0] == rc


async def test_the_rc_is_read_as_the_commands_own_user(tmp_path):
    (tmp_path / "tok.rc").write_text("0\n")
    _, env = await kill_session(tmp_path)
    assert [user for command, user in env.calls if "tok.rc" in command] == [None]


@pytest.mark.parametrize("sid", [None, "999999"])
async def test_root_never_opens_the_rc(tmp_path, sid):
    _, env = await kill_session(tmp_path)
    root_script = next(command for command, user in env.calls if user == "root")
    if sid is not None:
        (tmp_path / "tok.sid").write_text(f"{sid}\n")
    os.mkfifo(tmp_path / "tok.rc")  # any open of a FIFO with no writer blocks
    done = subprocess.run(
        ["bash", "-c", root_script], capture_output=True, text=True, timeout=20
    )
    assert done.returncode == 0, done.stderr
    assert "rc=\n" in done.stdout and not (tmp_path / "tok.rc").exists()
    # After its rm the agent could put the .rc back, so no later line may name it.
    code = [ln for ln in root_script.splitlines() if not ln.lstrip().startswith("#")]
    assert [ln.split()[0] for ln in code if ".rc" in ln] == ["rm"]


async def test_an_rc_that_is_no_exit_code_is_dropped(tmp_path):
    (tmp_path / "tok.rc").write_text("PROTECTED=line\n")
    assert (await kill_session(tmp_path))[0] is None
    assert parse_kill_session("rc=PROTECTED=line\n").rc is None
