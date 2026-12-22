# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib"]
# ///
# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Plot the timings of scripts/benchmark_generation.py: time to first chunk, time to answer and speed, per model.

    pixi run python scripts/benchmark_generation.py --user-data-dir ~/.lmlite-chrome --json results.json
    uv run scripts/plot_generation_benchmark.py results.json            # docs/generation-benchmark{,-dark}.png

Each bar is the median of the benchmark's prompts. Chunks are words, so the speed is in characters per second.
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PANELS = [  # (title, value of one run, whether a higher bar is better)
    ("Time to first chunk (s)", lambda run: run["first"], False),
    ("Time to answer (s)", lambda run: run["total"], False),
    ("Speed (characters/s)", lambda run: run["chars"] / run["total"], True),
]
KINDS = ("WebGPU", "WASM", "Built-in")  # the colour key: how the model ran
THEMES = {
    "light": dict(
        surface="#fcfcfb",
        ink="#0b0b0b",
        ink2="#52514e",
        muted="#898781",
        grid="#e1e0d9",
        WebGPU="#eb6834",
        WASM="#2a78d6",
    ),
    "dark": dict(
        surface="#1a1a19",
        ink="#f0efec",
        ink2="#c3c2b7",
        muted="#898781",
        grid="#2c2c2a",
        WebGPU="#d95926",
        WASM="#3987e5",
    ),
}
THEMES["light"]["Built-in"] = "#2b9a66"  # Gemini Nano: not from the validated pair, check contrast before publishing
THEMES["dark"]["Built-in"] = "#3fae7a"


def kind(row):
    return {"webgpu": "WebGPU", "wasm": "WASM"}.get(row["backend"], "Built-in")


def label(row):
    dtype = f" {row['dtype']}" if row.get("dtype") else ""
    return f"{row['model']}{dtype}\n{kind(row) if kind(row) != 'Built-in' else 'Chrome built-in'}"


def plot(rows, theme, path):
    t = THEMES[theme]
    rows = sorted(rows, key=lambda row: (kind(row) == "Built-in", row["model"], row["backend"]))
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 0.55 * len(rows) + 2.2), dpi=150, sharey=True)
    fig.patch.set_facecolor(t["surface"])
    names = [label(row) for row in rows]
    for ax, (title, value, higher_is_better) in zip(axes, PANELS):
        ax.set_facecolor(t["surface"])
        medians = [statistics.median(value(run) for run in row["runs"]) for row in rows]
        bars = ax.barh(names, medians, color=[t[kind(row)] for row in rows], height=0.62, zorder=3)
        ax.bar_label(
            bars, labels=[f"{m:.2f}" if m < 10 else f"{m:.0f}" for m in medians], padding=4, fontsize=8, color=t["ink2"]
        )
        ax.set_xlim(0, max(medians) * 1.18)
        ax.invert_yaxis()
        ax.set_title(
            title + ("\nhigher is better" if higher_is_better else "\nlower is better"),
            loc="left",
            fontsize=9,
            color=t["ink"],
            fontweight="bold",
        )
        ax.grid(axis="x", color=t["grid"], linewidth=0.8, zorder=0)
        ax.tick_params(colors=t["muted"], labelcolor=t["ink2"], labelsize=8, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles = [
        Patch(color=t[k], label=k if k != "Built-in" else "Chrome built-in")
        for k in KINDS
        if any(kind(r) == k for r in rows)
    ]
    fig.legend(handles=handles, loc="lower right", ncols=len(handles), frameon=False, fontsize=8, labelcolor=t["ink2"])
    fig.suptitle(
        "Chat generation, same prompts, same browser", x=0.01, ha="left", color=t["ink"], fontsize=12, fontweight="bold"
    )
    fig.text(
        0.01,
        0.01,
        "Median of the benchmark's prompts. Load time is not shown. scripts/benchmark_generation.py.",
        fontsize=7,
        color=t["muted"],
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())
    docs = Path(__file__).resolve().parents[1] / "docs"
    plot(rows, "light", docs / "generation-benchmark.png")
    plot(rows, "dark", docs / "generation-benchmark-dark.png")
