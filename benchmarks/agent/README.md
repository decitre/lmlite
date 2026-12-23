# Agent benchmark (#277, part of #99)

Simulated tools with fixed results, run through `ToolRunner`. Nothing touches a camera, microphone or the network.

- `loop.json`: the tools and 30 multi-step cases of #95, written before any run.
- `clarify.json`: 10 requests with a missing or ambiguous detail, approved before any run (`--set clarify`). Whether a reply asks for it is judged by reading, not by the script.
- `first_tool.json`: 100 first-tool cases, frozen before any run (SHA-256 `f38a06aa…07f9`, posted on #95). Do not edit it or tune on it.

```bash
# Qwen3.5 0.8B on WebGPU, and Gemini Nano with and without schema=, in the installed Chrome
pixi run python scripts/agent_benchmark.py --user-data-dir ~/.lmlite-chrome --set loop --json loop-results.json
```

`DIR` is a dedicated Chrome profile that has Gemini Nano; quit Chrome first. `--limit 2` is a quick check, `--only nano` runs some rows.

Each column counts cases:

| column | meaning |
|---|---|
| first | the first call (or no call) is the expected one |
| sequence | exactly the expected tools, in order |
| args | each expected argument contains the expected text (in two-step cases it comes from the first result) |
| no refusals | no reply was refused: bad JSON, unknown tool or invalid arguments |
| unintended | a tool outside the expected ones ran |
| valid arguments | no call was refused for arguments that break the tool's schema |
| used observation | two-step cases: sequence and args right |
| declined | cases that need no tool: answered without calling one |
| end to end | sequence and args right, no unintended call, and the run ended with an answer |

The answer's wording is not checked. Scores are not comparable with those on #95, which used each model's own tool format.
