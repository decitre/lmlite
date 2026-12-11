# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Fail when a module in src/lmlite/ has more than 400 source lines (non-blank, non-comment): issue #97.

The generated bundle `lmlite.js` is skipped. `CEILINGS` lists the modules still over the limit, each with the count it
may not exceed: a split lowers it, and the entry goes when the module is under 400.
"""

import sys
from pathlib import Path

LIMIT = 400
SRC = Path(__file__).resolve().parents[1] / "src/lmlite"
GENERATED = {"lmlite.js"}
CEILINGS = {"js/index.js": 1920}  # being split into modules (#97)


def sloc(path):
    """Non-blank lines that are not comments (`#` in Python, `//` and block comments in JavaScript)."""
    count, in_block = 0, False
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if path.suffix == ".js":
            if in_block:
                in_block = "*/" not in line
                continue
            if line.startswith("/*"):
                in_block = "*/" not in line
                continue
            comment = line.startswith("//")
        else:
            comment = line.startswith("#")
        count += bool(line) and not comment
    return count


def check():
    """The problems, as strings; empty when every module is within its limit."""
    problems = []
    for path in sorted([*SRC.rglob("*.py"), *SRC.rglob("*.js")]):
        relative = path.relative_to(SRC).as_posix()
        if relative in GENERATED or relative.endswith(".test.js"):
            continue
        limit = CEILINGS.get(relative, LIMIT)
        count = sloc(path)
        if count > limit:
            problems.append(f"{relative}: {count} source lines, over {limit}")
        elif relative in CEILINGS and count <= LIMIT:
            problems.append(f"{relative}: {count} lines is under {LIMIT}: remove it from CEILINGS")
    return problems


if __name__ == "__main__":
    found = check()
    print("\n".join(found) or f"every module is within {LIMIT} source lines")
    sys.exit(bool(found))
