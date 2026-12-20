# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Tool dispatch and the stop conditions of ToolRunner, with a model that replies from a script."""

import asyncio
import io
import json
import re
import urllib.error
import urllib.parse

import pytest

from lmlite.tools import EmbeddingRouter, Tool, ToolRunner, model_tool, wiki_search_tool


class FakeModel:
    def __init__(self, *replies, delay=0):
        self.replies, self.delay, self.seen, self.cancelled = list(replies), delay, [], False

    async def chat(self, messages):
        self.seen.append(list(messages))
        await asyncio.sleep(self.delay)
        return self.replies.pop(0)

    async def cancel(self):
        self.cancelled = True


def call(name, **arguments):
    return json.dumps({"tool": name, "arguments": arguments})


def answer(text):
    return json.dumps({"answer": text})


@pytest.fixture
def calls():
    return []


@pytest.fixture
def tools(calls):
    def get_weather(city, unit="celsius"):
        calls.append((city, unit))
        return f"18 degrees in {city}"

    async def search(query):
        calls.append(query)
        return {"hits": [query]}

    return [
        Tool(
            "get_weather",
            "Weather of a city.",
            get_weather,
            {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"enum": ["celsius", "fahrenheit"]}},
                "required": ["city"],
            },
        ),
        model_tool(search, "search", "Search the wiki."),
    ]


async def test_a_tool_call_returns_its_observation_to_the_model_and_the_model_answers(tools, calls):
    model = FakeModel(call("get_weather", city="Lisbon"), answer("Mild: 18 degrees."))
    result = await ToolRunner(model, tools).run("Weather in Lisbon?")

    assert (result.answer, result.stopped) == ("Mild: 18 degrees.", "answer")
    assert calls == [("Lisbon", "celsius")]
    assert [(s["outcome"], s.get("tool")) for s in result.steps] == [("ok", "get_weather"), ("answer", None)]
    assert "18 degrees in Lisbon" in model.seen[1][-1]["content"]
    assert "get_weather" in model.seen[0][0]["content"]  # the system message lists the tools


async def test_an_async_tool_made_with_model_tool_gets_the_string_and_its_result_is_json(tools, calls):
    model = FakeModel(call("search", text="cats"), answer("done"))
    result = await ToolRunner(model, tools).run("q")

    assert calls == ["cats"] and result.steps[0]["detail"] == '{"hits": ["cats"]}'


@pytest.mark.parametrize(
    "reply, reason",
    [
        (call("launch_missiles"), "unknown tool"),
        (call("get_weather"), "missing 'city'"),
        (call("get_weather", city=5), "must be of type string"),
        (call("get_weather", city="Rome", unit="kelvin"), "must be one of"),
        (call("get_weather", city="Rome", extra=1), "unexpected property 'extra'"),
        (json.dumps({"tool": "get_weather", "arguments": ["Rome"]}), "must be of type object"),
        ("I think it is sunny.", "not a JSON object"),
        ("[1, 2]", "not a JSON object"),
        (json.dumps({"answer": 5}), "answer must be a string"),
        (json.dumps({"tool": ["get_weather"], "arguments": {}}), "unknown tool"),
        (json.dumps({"tool": {"name": "search"}}), "unknown tool"),
    ],
)
async def test_an_invalid_reply_never_runs_a_tool_and_the_model_may_correct_it(tools, calls, reply, reason):
    model = FakeModel(reply, answer("sorry"))
    result = await ToolRunner(model, tools).run("q")

    assert calls == []
    assert result.steps[0]["outcome"] == "invalid" and reason in result.steps[0]["detail"]
    assert "Refused" in model.seen[1][-1]["content"]
    assert result.answer == "sorry"


async def test_json_wrapped_in_prose_or_a_code_fence_is_read(tools, calls):
    model = FakeModel("Sure!\n```json\n" + call("get_weather", city="Oslo") + "\n```", answer("ok"))
    await ToolRunner(model, tools).run("q")

    assert calls == [("Oslo", "celsius")]


async def test_a_number_is_not_a_boolean_and_a_boolean_is_not_a_number():
    tool = Tool("t", "d", lambda **a: "ok", {"type": "object", "properties": {"n": {"type": "integer"}}})
    model = FakeModel(call("t", n=True), answer("a"))
    result = await ToolRunner(model, [tool]).run("q")

    assert result.steps[0]["outcome"] == "invalid"


async def test_a_failing_tool_is_an_observation_and_the_run_goes_on():
    def broken():
        raise RuntimeError("camera busy")

    model = FakeModel(call("broken"), answer("I could not."))
    result = await ToolRunner(model, [Tool("broken", "d", broken)]).run("q")

    assert result.steps[0]["outcome"] == "error" and "RuntimeError: camera busy" in result.steps[0]["detail"]
    assert "camera busy" in model.seen[1][-1]["content"] and result.answer == "I could not."


async def test_a_slow_tool_times_out_as_an_error():
    async def slow():
        await asyncio.sleep(5)

    model = FakeModel(call("slow"), answer("gave up"))
    result = await ToolRunner(model, [Tool("slow", "d", slow)], tool_timeout=0.01).run("q")

    assert result.steps[0]["outcome"] == "error" and "TimeoutError" in result.steps[0]["detail"]


async def test_the_step_limit_stops_a_model_that_keeps_calling_tools(tools, calls):
    model = FakeModel(*[call("get_weather", city="A")] * 5)
    result = await ToolRunner(model, tools, max_steps=3).run("q")

    assert (result.answer, result.stopped, len(result.steps), len(calls)) == (None, "step_limit", 3, 3)


async def test_invalid_replies_count_against_the_step_limit(tools):
    model = FakeModel("no", "no", "no")
    result = await ToolRunner(model, tools, max_steps=2).run("q")

    assert result.stopped == "step_limit" and [s["outcome"] for s in result.steps] == ["invalid", "invalid"]


async def test_the_timeout_ends_the_run_with_the_steps_so_far_and_stops_the_generation(tools):
    model = FakeModel(call("get_weather", city="A"), call("get_weather", city="B"), delay=0.2)
    result = await ToolRunner(model, tools, timeout=0.3).run("q")

    assert result.stopped == "timeout" and result.answer is None
    assert [s["outcome"] for s in result.steps] == ["ok"]  # the second reply never arrived
    assert model.cancelled


async def test_cancelling_the_task_stops_the_generation_and_raises(tools):
    model = FakeModel(answer("never"), delay=5)
    task = asyncio.ensure_future(ToolRunner(model, tools).run("q"))
    await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert model.cancelled


async def test_a_long_observation_is_cut(tools):
    tool = Tool("big", "d", lambda: "x" * 100)
    model = FakeModel(call("big"), answer("a"))
    result = await ToolRunner(model, [tool], max_observation=10).run("q")

    assert result.steps[0]["detail"] == "x" * 10 + " ...[truncated]"


def test_bad_setup_is_refused(tools):
    with pytest.raises(ValueError, match="distinct"):
        ToolRunner(FakeModel(), [tools[0], tools[0]])
    with pytest.raises(ValueError, match="max_steps"):
        ToolRunner(FakeModel(), tools, max_steps=0)


def test_a_schema_the_validator_cannot_apply_is_refused_at_setup():
    for bad in (
        {"type": "null"},
        {"type": ["string", "null"]},
        {"type": "object", "properties": {"x": {"type": "null"}}},
    ):
        with pytest.raises(ValueError, match="Unsupported schema type"):
            ToolRunner(FakeModel(), [Tool("t", "d", lambda **a: "", bad)])


async def test_an_object_argument_without_properties_takes_any_keys():
    seen = []
    schema = {"type": "object", "properties": {"filters": {"type": "object"}}}
    model = FakeModel(call("t", filters={"a": 1}), answer("ok"))
    await ToolRunner(model, [Tool("t", "d", lambda **a: seen.append(a) or "ok", schema)]).run("q")

    assert seen == [{"filters": {"a": 1}}]


async def test_tools_may_be_a_generator(tools):
    result = await ToolRunner(FakeModel(answer("hi")), (tool for tool in tools)).run("q")

    assert result.answer == "hi"


async def test_a_timeout_that_is_not_the_runs_is_an_error():
    class Stalled:
        async def chat(self, messages):
            raise asyncio.TimeoutError("connection stalled")

    with pytest.raises(asyncio.TimeoutError):
        await ToolRunner(Stalled(), []).run("q")


async def test_plain_text_after_a_tool_result_is_the_answer(tools, calls):
    model = FakeModel(call("get_weather", city="Lisbon"), "It is 18 degrees in Lisbon.")
    result = await ToolRunner(model, tools).run("Weather in Lisbon?")

    assert (result.answer, result.stopped) == ("It is 18 degrees in Lisbon.", "answer")
    assert result.steps[-1]["plain_text"] is True and calls == [("Lisbon", "celsius")]


async def test_a_tool_error_also_lets_the_model_answer_in_plain_text():
    def broken():
        raise RuntimeError("busy")

    result = await ToolRunner(FakeModel(call("broken"), "Sorry, it was busy."), [Tool("broken", "d", broken)]).run("q")

    assert result.answer == "Sorry, it was busy."


async def test_plain_text_is_still_refused_before_any_tool_ran(tools):
    model = FakeModel("It is sunny.", "Still no JSON.", answer("ok"))
    result = await ToolRunner(model, tools).run("q")

    assert [s["outcome"] for s in result.steps] == ["invalid", "invalid", "answer"] and result.answer == "ok"
    assert "plain_text" not in result.steps[-1]


@pytest.mark.parametrize(
    "reply",
    [
        "",
        '{"error": {"message": "Unknown tool"}}',
        call("launch_missiles"),
        '{"tool": "get_weather", "arguments": {"city": "Rome", ',  # cut off at the token limit
        '{"tool": "get_weather", "arguments": {"city": "Rome",}}',  # a trailing comma
        "See {city} for details",  # braces: it looks like JSON, so it is not taken as the answer
        "```json\n" + call("get_weather", city="Rome")[:-3] + "\n```",  # a broken call in a code fence
    ],
)
async def test_after_a_tool_result_only_prose_counts_as_an_answer(tools, reply):
    model = FakeModel(call("get_weather", city="Rome"), reply, answer("fine"))
    result = await ToolRunner(model, tools).run("q")

    assert result.steps[1]["outcome"] == "invalid" and result.answer == "fine"


class FakeEmbedder:
    """A unit vector per word in a small vocabulary: two messages are near when they share words."""

    VOCAB = ["rain", "weather", "wiki", "who", "joke", "photo"]

    async def embed(self, text):
        vector = [float(word in text.lower()) for word in self.VOCAB]
        norm = sum(x * x for x in vector) ** 0.5 or 1.0
        return [x / norm for x in vector]


EXAMPLES = {
    "get_weather": ["Will it rain today", "weather in Rome"],
    "search": ["who wrote Dracula", "wiki Napoleon"],
    None: ["tell me a joke"],
}


async def test_the_router_picks_the_tool_with_the_nearest_example_and_none_for_no_tool():
    router = EmbeddingRouter(FakeEmbedder(), EXAMPLES)

    assert await router.route("is there rain in Oslo") == "get_weather"
    assert await router.route("who painted this") == "search"
    assert await router.route("a joke please") is None


async def test_k_nearest_examples_vote_and_the_nearest_breaks_a_tie():
    examples = {"a": ["rain", "weather"], "b": ["rain weather"]}  # for "rain weather", b is nearest, then two a

    assert await EmbeddingRouter(FakeEmbedder(), examples, k=1).route("rain weather") == "b"
    assert await EmbeddingRouter(FakeEmbedder(), examples, k=2).route("rain weather") == "b"  # one each: nearest wins
    assert await EmbeddingRouter(FakeEmbedder(), examples, k=3).route("rain weather") == "a"  # two votes against one


def test_a_router_needs_examples_and_a_positive_k():
    with pytest.raises(ValueError, match="at least one"):
        EmbeddingRouter(FakeEmbedder(), {"a": []})
    with pytest.raises(ValueError, match="k must"):
        EmbeddingRouter(FakeEmbedder(), EXAMPLES, k=0)


def test_a_router_with_examples_for_an_unregistered_tool_is_refused(tools):
    with pytest.raises(ValueError, match="unregistered"):
        ToolRunner(FakeModel(), tools[:1], router=EmbeddingRouter(FakeEmbedder(), EXAMPLES))


async def test_a_routed_tool_with_no_required_argument_runs_without_the_model_choosing_it(calls):
    def take_photo():
        calls.append("photo")
        return "a photo of two cats"

    tool = Tool("take_photo", "Take a photo.", take_photo)
    model = FakeModel(answer("Two cats."))
    router = EmbeddingRouter(FakeEmbedder(), {"take_photo": ["take a photo"], None: ["tell me a joke"]})
    result = await ToolRunner(model, [tool], router=router).run("please take a photo")

    assert calls == ["photo"]
    assert [(s["step"], s["outcome"], s.get("router")) for s in result.steps] == [
        (0, "ok", "take_photo"),
        (1, "answer", None),
    ]
    assert len(model.seen) == 1 and "two cats" in model.seen[0][-1]["content"]  # the model only saw the result


async def test_a_routed_tool_that_needs_more_arguments_is_named_to_the_model(tools, calls):
    model = FakeModel(call("get_weather", city="Rome"), answer("Mild."))
    router = EmbeddingRouter(FakeEmbedder(), EXAMPLES)
    result = await ToolRunner(model, tools, router=router).run("is it rain in Rome")

    assert "Use the tool get_weather" in model.seen[0][0]["content"]
    assert calls == [("Rome", "celsius")] and result.steps[0]["step"] == 1  # no router step


async def test_a_message_the_router_sends_to_no_tool_goes_to_the_model_as_without_a_router(tools, calls):
    model = FakeModel(answer("Why did the chicken cross the road?"))
    result = await ToolRunner(model, tools, router=EmbeddingRouter(FakeEmbedder(), EXAMPLES)).run("a joke")

    assert calls == [] and result.stopped == "answer" and "Use the tool" not in model.seen[0][0]["content"]


async def test_a_routed_tool_that_fails_is_an_observation_and_the_router_step_is_not_counted():
    def broken():
        raise RuntimeError("offline")

    model = FakeModel(answer("Sorry, the camera is offline."))
    router = EmbeddingRouter(FakeEmbedder(), {"take_photo": ["take a photo"]})
    result = await ToolRunner(model, [Tool("take_photo", "Take a photo.", broken)], router=router, max_steps=1).run(
        "photo"
    )

    assert result.steps[0]["outcome"] == "error" and "offline" in result.steps[0]["detail"]
    assert result.answer == "Sorry, the camera is offline."  # max_steps=1 still allows the model's one reply


async def test_a_tool_with_a_message_argument_gets_the_whole_message_and_the_model_only_answers(calls):
    async def search(query):
        calls.append(query)
        return {"hits": [query]}

    tool = model_tool(search, "search", "Search the wiki.", "query", message=True)
    model = FakeModel(answer("Bram Stoker."))
    router = EmbeddingRouter(FakeEmbedder(), {"search": ["who wrote Dracula"]})
    result = await ToolRunner(model, [tool], router=router).run("who wrote Dracula and when?")

    assert calls == ["who wrote Dracula and when?"]
    assert result.steps[0]["arguments"] == {"query": "who wrote Dracula and when?"} and len(model.seen) == 1


async def test_a_tool_without_a_message_argument_still_has_its_arguments_written_by_the_model(tools, calls):
    model = FakeModel(call("get_weather", city="Rome"), answer("Mild."))
    await ToolRunner(model, tools, router=EmbeddingRouter(FakeEmbedder(), EXAMPLES)).run("is it rain in Rome")

    assert calls == [("Rome", "celsius")]  # the city, not the whole message


def test_a_message_argument_must_be_the_only_required_string_property():
    schema = {
        "type": "object",
        "properties": {"q": {"type": "string"}, "n": {"type": "integer"}},
        "required": ["q", "n"],
    }
    for tool in (
        Tool("a", "A.", print, schema, "q"),
        Tool("b", "B.", print, schema, "missing"),
        Tool("c", "C.", print, schema, "n"),
    ):
        with pytest.raises(ValueError, match="message_argument"):
            ToolRunner(FakeModel(), [tool])


def fake_wiki(monkeypatch, body=None, error=None):
    sent = []

    def urlopen(request, timeout):
        sent.append((request.full_url, timeout))
        if error:
            raise error
        return io.BytesIO(body)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return sent


def test_wiki_search_sends_only_the_query_to_the_named_host_and_returns_text(monkeypatch):
    hits = [{"title": "Dracula", "snippet": 'a <span class="searchmatch">novel</span> by Stoker &amp; co'}]
    sent = fake_wiki(monkeypatch, json.dumps({"query": {"search": hits}}).encode())
    tool = wiki_search_tool("en.wikipedia.org", timeout=7)

    assert "en.wikipedia.org" in tool.description
    assert tool.func(query="Who wrote Dracula?", limit=2) == "Dracula: a novel by Stoker & co"
    url, timeout = sent[0]
    parts = urllib.parse.urlparse(url)
    assert (parts.netloc, timeout) == ("en.wikipedia.org", 7)
    assert sorted(urllib.parse.parse_qs(parts.query)) == ["action", "format", "list", "origin", "srlimit", "srsearch"]


@pytest.mark.parametrize("query", ["", "   ", "x" * 201])
def test_wiki_search_refuses_an_empty_or_long_query_before_any_request(monkeypatch, query):
    sent = fake_wiki(monkeypatch, b"{}")
    with pytest.raises(ValueError, match="1 to 200"):
        wiki_search_tool().func(query=query)
    assert sent == []


@pytest.mark.parametrize(
    ("error", "body", "message"),
    [
        (urllib.error.HTTPError("u", 503, "busy", {}, None), None, "answered HTTP 503"),
        (urllib.error.URLError("offline"), None, "could not reach en.wikipedia.org: offline"),
        (TimeoutError("timed out"), None, "could not reach en.wikipedia.org: timed out"),
        (None, b"<html>", "unexpected response"),
        (None, b'{"query": {}}', "unexpected response"),
    ],
)
def test_wiki_search_failures_are_tool_errors_the_model_sees(monkeypatch, error, body, message):
    fake_wiki(monkeypatch, body, error)

    class Router:
        names = {"search_wiki"}

        async def route(self, text):
            return "search_wiki"

    runner = ToolRunner(FakeModel(json.dumps({"answer": "sorry"})), [wiki_search_tool()], router=Router())
    result = asyncio.run(runner.run("Who wrote Dracula?"))

    assert (result.steps[0]["outcome"], result.answer) == ("error", "sorry")
    assert re.search(message, result.steps[0]["detail"])


def test_wiki_search_with_a_router_runs_at_once_and_the_model_answers_from_the_result(monkeypatch):
    fake_wiki(monkeypatch, json.dumps({"query": {"search": []}}).encode())

    class Router:
        names = {"search_wiki"}

        async def route(self, message):
            return "search_wiki"

    model = FakeModel(json.dumps({"answer": "nothing found"}))
    result = asyncio.run(ToolRunner(model, [wiki_search_tool()], router=Router()).run("Who wrote Dracula?"))

    assert [(s["step"], s["outcome"], s["detail"]) for s in result.steps[:1]] == [(0, "ok", "no results")]
    assert "Result of search_wiki (data): no results" in model.seen[0][-1]["content"]
