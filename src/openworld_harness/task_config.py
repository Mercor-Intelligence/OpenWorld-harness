"""Agent settings declared by a task, under ``[agent.openworld]`` in task.toml.

``[agent.proximus]``, the table name of the upstream Proximus harness, is read when
``[agent.openworld]`` is absent; a task may declare only one of them.

Upstream Harbor ignores unknown keys in ``[agent]`` and does not give a custom
agent its task directory, so the runner reads this table and passes the result
as ``AgentConfig.kwargs``::

    [agent]
    timeout_sec = 72000.0

    [agent.openworld]
    task_provides_timer = true

    [agent.openworld.models."anthropic/claude-opus-5"]
    reasoning_effort = "max"
    api_key_env = "ANTHROPIC_API_KEY"

Layers, later wins: the caller's defaults, the task's table, the table for
the run's model under ``models``, then the caller's overrides. Nested tables such as
``llm_call_kwargs`` merge per key, so overriding one ``extra_body`` field keeps
the rest. ``time_budget_sec`` defaults to ``[agent].timeout_sec``, a relative
``prompt_template_path`` is resolved against the task directory, and
``workspace_git_excludes`` defaults to the excludes of the task's ``/app``
artifact, so submissions never commit what grading would drop anyway.
"""

import tomllib
from pathlib import Path
from typing import Any

from openworld_harness.config import (
    RUN_ONLY_LLM_CALL_KWARGS,
    RUN_ONLY_OPTIONS,
    WEB_OPTION_PREFIX,
    OpenWorldConfig,
)
from openworld_harness.submissions import (
    DEFAULT_SUBMISSION_TIMEOUT_SEC,
    RESTORE_TIMEOUT_SEC,
)

# Slack above the exit auto-submit and restore limits.
FINALIZE_MARGIN_SEC = 300

TABLE = "openworld"
LEGACY_TABLE = "proximus"


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _normalize_exclude(pattern: str) -> str:
    """Git-wildmatch form of an artifact exclude; "" for whole-workspace forms.
    A leading ``./`` never matches in git, and ``dir/**`` is ``dir``."""
    while pattern.startswith("./"):
        pattern = pattern[2:]
    while pattern.endswith("/**"):
        pattern = pattern[: -len("/**")]
    pattern = pattern.rstrip("/")
    return "" if pattern in ("", ".", "*", "**") else pattern


def _app_artifact_excludes(data: dict[str, Any]) -> list[str]:
    for entry in data.get("artifacts") or []:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("source", "")).rstrip("/") != "/app":
            continue
        excludes: list[str] = []
        patterns = entry.get("exclude") or []
        for pattern in patterns if isinstance(patterns, list) else []:
            normalized = _normalize_exclude(str(pattern))
            if normalized and normalized not in excludes:
                excludes.append(normalized)
        return excludes
    return []


def task_agent_kwargs(
    task_dir: Path,
    model_name: str,
    overrides: dict[str, Any] | None = None,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Agent kwargs for running ``model_name`` on the task in ``task_dir``.

    Only explicitly set options are returned; everything else keeps the
    OpenWorldConfig default. Raises ValueError on an unknown or invalid option.
    """
    data = tomllib.loads((Path(task_dir) / "task.toml").read_text())
    agent = data.get("agent") or {}
    if TABLE in agent and LEGACY_TABLE in agent:
        raise ValueError(
            f"{task_dir}: declare [agent.{TABLE}] or [agent.{LEGACY_TABLE}], not both"
        )
    name = LEGACY_TABLE if LEGACY_TABLE in agent else TABLE
    if not isinstance(agent.get(name, {}), dict):
        raise ValueError(f"[agent.{name}] must be a table")
    table = dict(agent.get(name) or {})
    models = table.pop("models", {})
    if not isinstance(models, dict):
        raise ValueError(f"[agent.{name}.models] must be a table of model names")
    model_table = models.get(model_name, {})
    if not isinstance(model_table, dict):
        raise ValueError(f'[agent.{name}.models."{model_name}"] must be a table')

    for where, layer in (
        (f"[agent.{name}]", table),
        (f'[agent.{name}.models."{model_name}"]', model_table),
    ):
        run_only = sorted(
            key
            for key in layer
            if key.startswith(WEB_OPTION_PREFIX) or key in RUN_ONLY_OPTIONS
        )
        call_kwargs = layer.get("llm_call_kwargs")
        if isinstance(call_kwargs, dict):
            run_only += sorted(
                f"llm_call_kwargs.{key}"
                for key in call_kwargs
                if key in RUN_ONLY_LLM_CALL_KWARGS
            )
        if run_only:
            # Whether a run may search the web, and as of when, which host
            # files it copies into the sandbox, and which key it sends to which
            # server, are the runner's call.
            raise ValueError(
                f"{where} in {task_dir} sets {', '.join(run_only)}: web options, "
                "host paths and model credentials are run options, passed as "
                "overrides"
            )
    # Template paths in the task's own tables are task-relative, and must stay
    # inside the task: the template is read on the host.
    task_root = Path(task_dir).resolve()
    for where, layer in (
        (f"[agent.{name}]", table),
        (f'[agent.{name}.models."{model_name}"]', model_table),
    ):
        template = layer.get("prompt_template_path")
        if isinstance(template, str):
            resolved = (task_root / template).resolve()
            if Path(template).is_absolute() or not resolved.is_relative_to(task_root):
                raise ValueError(
                    f"{where} in {task_dir} sets prompt_template_path {template!r}, "
                    "which is not a path inside the task directory"
                )
            layer["prompt_template_path"] = str(resolved)
    kwargs = _merge(defaults or {}, table)
    kwargs = _merge(kwargs, dict(model_table))
    kwargs = _merge(kwargs, overrides or {})
    if "time_budget_sec" not in kwargs and agent.get("timeout_sec") is not None:
        kwargs["time_budget_sec"] = float(agent["timeout_sec"])
    if "workspace_git_excludes" not in kwargs:
        excludes = _app_artifact_excludes(data)
        if excludes:
            kwargs["workspace_git_excludes"] = excludes
    try:
        OpenWorldConfig.model_validate(kwargs)
    except Exception as e:
        raise ValueError(f"invalid [agent.{name}] in {task_dir}: {e}") from e
    return kwargs


def hard_timeout_sec(kwargs: dict[str, Any]) -> float | None:
    """Harbor's hard agent timeout (``AgentConfig.override_timeout_sec``) for
    these kwargs: the work budget plus room for the exit auto-submit and
    restore, so Harbor's kill never cuts finalization short. None without a
    budget."""
    budget = kwargs.get("time_budget_sec")
    if budget is None:
        return None
    submission = kwargs.get("submission_timeout_sec", DEFAULT_SUBMISSION_TIMEOUT_SEC)
    return float(budget) + float(submission) + RESTORE_TIMEOUT_SEC + FINALIZE_MARGIN_SEC
