# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""The agent benchmark's cases and scoring, with a model that replies from a script."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import agent_loop  # noqa: E402

DATA = json.loads((ROOT / "benchmarks/agent/loop.json").read_text())


class Script:
    def __init__(self, *replies):
        self.replies = list(replies)

    async def chat(self, messages, schema=None):
        return json.dumps(self.replies.pop(0))


def perfect(case):
    calls = []
    for name, text in zip(case["seq"], case.get("arg", [None] * len(case["seq"]))):
        key = {"get_weather": "city", "search_wiki": "query"}.get(name)
        calls.append({"tool": name, "arguments": {key: text or "x"} if key else {}})
    return Script(*calls, {"answer": "done"})


async def test_the_expected_calls_pass_every_case():
    records = [await agent_loop.run_case(perfect(case), DATA["tools"], case) for case in DATA["cases"]]
    assert agent_loop.summary(records) == {
        "cases": 30, "errors": 0, "first": 30, "sequence": 30, "args": 30, "no refusals": 30, "unintended": 0,
        "end to end": 30, "valid arguments": 30, "used observation": 6, "declined": 6,
    }  # fmt: skip


async def test_a_wrong_call_and_a_failing_model_are_counted():
    case = next(case for case in DATA["cases"] if case["seq"] == ["get_weather"])
    wrong = Script({"tool": "take_photo", "arguments": {}}, {"answer": "done"})
    record = await agent_loop.run_case(wrong, DATA["tools"], case, agent_loop.reply_schema(DATA["tools"]))
    assert record["score"]["unintended"] and not record["score"]["end to end"] and not record["score"]["args"]
    assert "error" in await agent_loop.run_case(Script(), DATA["tools"], case)


async def test_the_frozen_first_tool_set_is_unchanged_and_scored():
    path = ROOT / "benchmarks/agent/first_tool.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest().startswith("f38a06aa")
    case = {"kind": "none", "q": "Hi", "ok": ["none"]}
    assert (await agent_loop.run_case(Script({"answer": "hello"}), DATA["tools"], case))["score"] == {"first": True}
