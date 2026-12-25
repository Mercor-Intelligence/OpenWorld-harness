"""A malformed tool call is replayed in a form every provider takes.

A provider can check every past tool call on each request: Fireworks 400s one
whose arguments are not a JSON object, Anthropic one whose name is outside its
pattern. Replayed as it came, one malformed call ends the run on the next turn.
Its result already told the model the call failed; only what history carries
changes.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import pytest

from openworld_harness.config import ProximusConfig
from openworld_harness.llm import (
    INVALID_TOOL_NAME,
    LLM,
    NormalizedToolCall,
    ParsedResponse,
    replayable_arguments,
    replayable_function,
)

pytestmark = pytest.mark.unit

# A command cut where the reply wrote tool-call markup into it.
CUT_ARGUMENTS = '{"command": "cat > data.jsonl <<EOF\\n<tool_call>'
# The markup a tool-call parser made a call of its own from.
PHANTOM_NAME = '\n{"name": "get_position", "arguments": {}}\n'


def _strict_json(text: str) -> Any:
    """Parse as a strict JSON parser does: NaN and the infinities refused."""

    def refuse(token: str) -> Any:
        raise ValueError(token)

    return json.loads(text, parse_constant=refuse)


@pytest.mark.parametrize("raw", ['{"command": "make"}', '{"a": {"b": [1, 2]}}'])
def test_a_json_object_is_replayed_byte_for_byte(raw):
    assert replayable_arguments(raw) == raw


@pytest.mark.parametrize("raw", [CUT_ARGUMENTS, "[1, 2]", '"make"', "null"])
def test_arguments_that_are_not_a_json_object_are_replayed_as_one(raw):
    assert _strict_json(replayable_arguments(raw)) == {"_invalid_arguments": raw}


@pytest.mark.parametrize(
    "raw", ['{"command": "make", "n": NaN}', '{"n": Infinity}', '{"n": -Infinity}']
)
def test_an_object_holding_a_number_json_has_no_name_for_is_wrapped(raw):
    # Python's decoder accepts these tokens; a strict parser does not.
    assert _strict_json(replayable_arguments(raw)) == {"_invalid_arguments": raw}


@pytest.mark.parametrize("raw", ["", "   "])
def test_blank_arguments_are_replayed_as_the_empty_object_they_ran_as(raw):
    assert replayable_arguments(raw) == "{}"


@pytest.mark.parametrize("name", [PHANTOM_NAME, "", "functions.bash", "x" * 65])
def test_a_name_no_provider_takes_is_replayed_renamed(name):
    function = replayable_function(name, '{"a": 1}')
    assert function["name"] == INVALID_TOOL_NAME
    assert _strict_json(function["arguments"]) == {
        "_invalid_name": name,
        "_invalid_arguments": '{"a": 1}',
    }


@pytest.mark.parametrize("name", ["bash", "list_submissions", "web-fetch", "x" * 64])
def test_a_name_every_provider_takes_is_kept(name):
    assert replayable_function(name, '{"a": 1}') == {
        "name": name,
        "arguments": '{"a": 1}',
    }


def test_history_carries_only_replayable_calls():
    llm = LLM(
        model_name="openai/gpt-5.4",
        config=ProximusConfig(),
        remaining_sec=lambda: None,
        logger=logging.getLogger("test"),
    )
    parsed = ParsedResponse(
        tool_calls=[
            NormalizedToolCall("c1", "bash", CUT_ARGUMENTS),
            NormalizedToolCall("c2", PHANTOM_NAME, "{}"),
            NormalizedToolCall("c3", "bash", '{"command": "ls"}'),
        ]
    )
    (message,) = llm.assistant_messages(parsed)
    calls = message["tool_calls"]
    # Still answered by id, so each result pairs with its call.
    assert [c["id"] for c in calls] == ["c1", "c2", "c3"]
    for call in calls:
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", call["function"]["name"])
        assert isinstance(_strict_json(call["function"]["arguments"]), dict)
    assert [c["function"]["name"] for c in calls] == ["bash", INVALID_TOOL_NAME, "bash"]
    assert calls[2]["function"]["arguments"] == '{"command": "ls"}'
