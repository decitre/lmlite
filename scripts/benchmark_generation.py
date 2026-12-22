# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Time chat generation across models in a real browser and print a Markdown table (#257).

    pixi run python scripts/benchmark_generation.py                      # the ONNX models, in bundled Chromium
    pixi run python scripts/benchmark_generation.py --user-data-dir ~/.lmlite-chrome   # also Gemini Nano

Gemini Nano needs the installed Chrome, with its built-in model already downloaded into the profile at
`--user-data-dir` (a dedicated directory, not your everyday profile; Chrome asks for a click to start that download,
so run it once by hand there). The Prompt API flags below are those documented for Chrome at the time of writing.
Every row streams the same prompts greedily where it can: Gemini Nano samples, and has no token limit, so the
prompts ask for short answers. Chunks are words, not tokens, so the speed is in characters per second.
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

PROMPTS = [
    "In two sentences, what is an embedding?",
    "Write a Python one-liner that reverses a string, with one sentence of explanation.",
    "Name three uses of a browser-based language model, in one short sentence each.",
]
# (label, options for TextGenerator.create). q4 is the fast dtype on WebGPU and q8 on WASM (docs/MODELS.md).
ROWS = [
    (
        "SmolLM2-360M-Instruct",
        {"generator_model": "HuggingFaceTB/SmolLM2-360M-Instruct", "backend": "webgpu", "dtype": "q4"},
    ),
    (
        "SmolLM2-360M-Instruct",
        {"generator_model": "HuggingFaceTB/SmolLM2-360M-Instruct", "backend": "wasm", "dtype": "q8"},
    ),
    ("TinyLlama-1.1B-Chat", {"generator_model": "Xenova/TinyLlama-1.1B-Chat-v1.0", "backend": "webgpu", "dtype": "q4"}),
    ("TinyLlama-1.1B-Chat", {"generator_model": "Xenova/TinyLlama-1.1B-Chat-v1.0", "backend": "wasm", "dtype": "q8"}),
    ("Gemini Nano", {"generator_model": "gemini-nano", "backend": "prompt-api"}),
]
PROMPT_API_ARGS = ["--enable-features=PromptAPIForGeminiNano,OptimizationGuideOnDeviceModel:BypassPerfRequirement"]

KERNEL = r"""
import json, time
from lmlite import TextGenerator

config = json.loads(%r)
start = time.perf_counter()
llm = await TextGenerator.create(quiet=True, do_sample=False, max_new_tokens=config["max_new_tokens"], **config["options"])
load = time.perf_counter() - start

async def answer(prompt):
    start = time.perf_counter()
    first, text = None, ""
    async for chunk in llm.chat_stream([{"role": "user", "content": prompt}]):
        first = time.perf_counter() - start if first is None else first
        text += chunk
    return {"first": first, "total": time.perf_counter() - start, "text": text.strip()}

await answer(config["prompts"][0])  # a warm-up: the first run pays for shader compilation and session setup
runs = [await answer(prompt) for prompt in config["prompts"]]
backend = llm.backend
await llm.dispose()
print("RESULT" + json.dumps({"load": load, "backend": backend, "runs": runs}))
"""


def measure(server, options, args, browser):
    config = {"options": options, "prompts": PROMPTS, "max_new_tokens": 64}
    return run_in_pyodide(server, KERNEL % json.dumps(config), args=args, **browser)


def table(results):
    lines = [
        "| model | backend | load (s) | first chunk (s) | answer (s) | chars/s |",
        "|---|---|---|---|---|---|",
    ]
    for label, options, result in results:
        runs = result["runs"]
        rate = statistics.median(len(run["text"]) / run["total"] for run in runs)
        first = statistics.median(run["first"] for run in runs)
        total = statistics.median(run["total"] for run in runs)
        lines.append(
            f"| {label} | {result['backend']} | {result['load']:.1f} | {first:.2f} | {total:.2f} | {rate:.0f} |"
        )
    return "\n".join(lines)


def answers(results):
    parts = []
    for index, prompt in enumerate(PROMPTS):
        parts.append(f"**{prompt}**\n")
        parts += [
            f"- {label} ({options['backend']}): {result['runs'][index]['text']!r}" for label, options, result in results
        ]
        parts.append("")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user-data-dir", help="a Chrome profile with the built-in model; adds the Gemini Nano row")
    parser.add_argument("--channel", default="chrome", help="the installed browser for --user-data-dir")
    parser.add_argument("--json", help="also write the timings to this file, for scripts/plot_generation_benchmark.py")
    parser.add_argument("--only", help="run the rows whose label or backend contains this text")
    options = parser.parse_args()

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(ROOT))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    browser = {"user_data_dir": options.user_data_dir, "channel": options.channel}

    results = []
    for label, row in ROWS:
        if row["backend"] == "prompt-api" and not options.user_data_dir:
            continue
        if options.only and options.only.lower() not in f"{label} {row['backend']}".lower():
            continue
        args = webgpu_args(row["backend"]) + (PROMPT_API_ARGS if options.user_data_dir else [])
        print(f"running {label} on {row['backend']} ...", file=sys.stderr)
        try:
            results.append((label, row, measure(url, row, args, browser)))
        except Exception as error:  # keep the other rows: a model that cannot run here is not a reason to lose them
            reason = str(error).split("\n    at ")[
                0
            ]  # the Python traceback: its last lines say why, the JavaScript stack after it does not
            print(f"FAILED {label} on {row['backend']}: {reason[-1200:]}", file=sys.stderr)
    server.shutdown()
    if options.json:
        rows = [
            {
                "model": label,
                "backend": result["backend"],
                "dtype": row.get("dtype"),
                "load": result["load"],
                "runs": [
                    {"first": run["first"], "total": run["total"], "chars": len(run["text"])} for run in result["runs"]
                ],
            }
            for label, row, result in results
        ]
        Path(options.json).write_text(json.dumps(rows, indent=2))
    print(table(results), "", answers(results), sep="\n")


if __name__ == "__main__":
    main()
