# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Run the agent benchmark cases through ``ToolRunner`` and score them. Runs in the kernel: no browser or file access."""

import time

from lmlite import Tool, ToolRunner


def reply_schema(tools):
    """The JSON Schema of the replies ``ToolRunner`` accepts, for ``schema=``."""

    def choice(properties):
        return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}

    calls = [
        choice({"tool": {"const": t["name"]}, "arguments": {**t["parameters"], "additionalProperties": False}})
        for t in tools
    ]
    return {"anyOf": [*calls, choice({"answer": {"type": "string"}})]}


class Timed:
    """A generator as ``ToolRunner`` sees it: ``chat()``, with an optional schema, timed."""

    def __init__(self, llm, schema=None):
        self.llm, self.options, self.seconds = llm, {"schema": schema} if schema else {}, []

    async def chat(self, messages):
        start = time.perf_counter()
        try:
            return await self.llm.chat(messages, **self.options)
        finally:
            self.seconds.append(time.perf_counter() - start)

    async def cancel(self):
        return await self.llm.cancel()


def score(case, result):
    calls = [step for step in result.steps if "tool" in step]
    names = [step["tool"] for step in calls]
    # A first-tool case lists acceptable first tools ("none" for no call); a loop case lists the whole sequence.
    expected = case.get("seq")
    if expected is None:
        return {"first": (names[:1] or ["none"])[0] in case["ok"]}
    args = all(
        text is None or (i < len(calls) and text in " ".join(map(str, calls[i]["arguments"].values())).lower())
        for i, text in enumerate(case.get("arg", []))
    )
    unintended = any(name not in expected for name in names)
    scores = {
        "first": names[:1] == expected[:1],
        "sequence": names == expected,
        "args": args,
        "no refusals": not any(step["outcome"] == "invalid" for step in result.steps),
        "unintended": unintended,
        "valid arguments": not any(
            str(step.get("detail", "")).startswith("arguments") for step in result.steps if step["outcome"] == "invalid"
        ),
        "end to end": names == expected and args and not unintended and result.stopped == "answer",
    }
    if case["kind"] == "two":  # the second call, or its argument, comes from the first result
        scores["used observation"] = names == expected and args
    if not expected:
        scores["declined"] = not names and result.stopped == "answer"
    return scores


async def run_case(llm, tools, case, schema=None):
    def fake(name):
        return lambda **arguments: case.get("obs", {}).get(name, {"error": "nothing to report"})

    model = Timed(llm, schema)
    runner = ToolRunner(
        model,
        [Tool(t["name"], t["description"], fake(t["name"]), t["parameters"]) for t in tools],
        max_steps=4 if "seq" in case else 1,
    )
    record = {"kind": case["kind"], "q": case["q"]}
    try:
        result = await runner.run(case["q"])
    except Exception as error:  # a model that fails on one case is a result, not the end of the benchmark
        return {**record, "error": f"{type(error).__name__}: {error}", "seconds": model.seconds}
    record.update(stopped=result.stopped, steps=result.steps, seconds=model.seconds, score=score(case, result))
    return record


def summary(records):
    """How many cases count in each column, plus errors."""
    totals = {"cases": len(records), "errors": sum("error" in r for r in records)}
    for record in records:
        for name, passed in record.get("score", {}).items():
            totals[name] = totals.get(name, 0) + bool(passed)
    return totals
