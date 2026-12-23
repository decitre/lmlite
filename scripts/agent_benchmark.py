# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Run the agent benchmark (benchmarks/agent) in the installed Chrome and print a Markdown table (#277).

pixi run python scripts/agent_benchmark.py --user-data-dir ~/.lmlite-chrome
"""

import argparse
import functools
import http.server
import json
import statistics
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests/browser"))
from kernels import run_in_pyodide, webgpu_args  # noqa: E402

PROMPT_API_ARGS = ["--enable-features=PromptAPIForGeminiNano,OptimizationGuideOnDeviceModel:BypassPerfRequirement"]
QWEN = {
    "generator_model": "onnx-community/Qwen3.5-0.8B-Text-ONNX",
    "backend": "webgpu",
    "dtype": "q4f16",
    "backend_fallback": False,
    "do_sample": False,
    "max_new_tokens": 400,  # an answer cut off mid-JSON would count as a refused reply
}
# top_k=1: as close to greedy as the Prompt API gets
NANO = {"generator_model": "gemini-nano", "backend": "chrome-prompt-api", "temperature": 0.0, "top_k": 1}
ROWS = [  # (label, options for TextGenerator.create, constrain the replies with schema=)
    ("Qwen3.5-0.8B", QWEN, False),
    ("Gemini Nano", NANO, False),
    ("Gemini Nano + schema", NANO, True),
]

KERNEL = r"""
import json, sys, time
from pyodide.http import pyfetch
from lmlite import TextGenerator

config = json.loads(%r)


async def fetch(path):
    return await (await pyfetch(config["server"] + path)).string()


with open("/lib/agent_loop.py", "w") as file:
    file.write(await fetch("/scripts/agent_loop.py"))
import agent_loop, js

data = json.loads(await fetch("/benchmarks/agent/loop.json"))
tools, cases = data["tools"], data["cases"]
if config["set"] == "first_tool":
    cases = json.loads(await fetch("/benchmarks/agent/first_tool.json"))["questions"]
elif config["set"] == "clarify":
    cases = json.loads(await fetch("/benchmarks/agent/clarify.json"))["cases"]
cases = cases[: config["limit"]]
start = time.perf_counter()
llm = await TextGenerator.create(quiet=True, **config["options"])
load = time.perf_counter() - start
await llm.chat([{"role": "user", "content": "Say hello."}])  # warm-up: shaders and session setup
schema = agent_loop.reply_schema(tools) if config["schema"] else None
records = [await agent_loop.run_case(llm, tools, case, schema) for case in cases]
await llm.dispose()
print("RESULT" + json.dumps({"load": load, "browser": str(js.navigator.userAgent), "records": records,
                             "summary": agent_loop.summary(records)}))
"""


def table(results):
    columns = list(dict.fromkeys(name for _, result in results for name in result["summary"]))
    lines = [f"| model | {' | '.join(columns)} | load (s) | per action (s) | per task (s) |"]
    lines.append("|---" * (len(columns) + 4) + "|")
    for label, result in results:
        actions = [s for record in result["records"] for s in record["seconds"]]
        tasks = [sum(record["seconds"]) for record in result["records"]]
        cells = [str(result["summary"].get(name, "")) for name in columns]
        times = [result["load"], statistics.median(actions or [0]), statistics.median(tasks or [0])]
        lines.append(f"| {label} | {' | '.join(cells)} | {' | '.join(f'{t:.1f}' for t in times)} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user-data-dir", required=True, help="a Chrome profile with the built-in model")
    parser.add_argument("--set", choices=["loop", "first_tool", "clarify"], default="loop")
    parser.add_argument("--limit", type=int, help="run only the first N cases")
    parser.add_argument("--only", help="run the rows whose label contains this text")
    parser.add_argument("--json", help="also write every reply, step and time to this file")
    options = parser.parse_args()

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    results = []
    for label, row, schema in ROWS:
        if options.only and options.only.lower() not in label.lower():
            continue
        config = {"server": url, "options": row, "schema": schema, "set": options.set, "limit": options.limit}
        print(f"running {label} ...", file=sys.stderr)
        try:
            args = webgpu_args(row["backend"]) + PROMPT_API_ARGS
            result = run_in_pyodide(url, KERNEL % json.dumps(config), args=args, user_data_dir=options.user_data_dir)
        except Exception as error:  # keep the other rows
            print(f"FAILED {label}: {str(error)[-1500:]}", file=sys.stderr)
            continue
        results.append((label, result))
        if options.json:  # after each row, so a later failure loses nothing
            Path(options.json).write_text(json.dumps(dict(results), indent=1))
    server.shutdown()
    print(table(results))


if __name__ == "__main__":
    main()
