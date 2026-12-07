# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Print the dependency graph of the open issues as a Mermaid block (needs the `gh` CLI, logged in).

Solid arrows: a parent and its sub-issues. Dotted arrows: "blocks". Only issues with a relationship are drawn.
Paste the output in an issue or a Markdown file, or run `pixi run issue-graph`.
"""

import json
import subprocess

QUERY = """{repository(owner:"%s",name:"%s"){issues(first:100,states:OPEN){nodes{
number title parent{number} blockedBy(first:50){nodes{number}}}}}}"""


def mermaid(issues):
    """The graph for a list of {number, title, parent, blocked_by} dicts."""
    edges = [(i["parent"], i["number"], "-->") for i in issues if i["parent"]]
    edges += [(b, i["number"], "-.->") for i in issues for b in i["blocked_by"]]
    shown = {n for edge in edges for n in edge[:2]}
    titles = {i["number"]: i["title"] for i in issues}
    lines = ["graph TD"]
    for number in sorted(shown):
        title = titles.get(number, "closed").replace('"', "'")
        lines.append(f'  n{number}["#{number} {title[:45]}"]')
    lines += [f"  n{a} {arrow} n{b}" for a, b, arrow in edges]
    return "\n".join(lines)


def fetch(owner="decitre", name="lmlite"):
    # shortcut: the first 100 open issues, page when there are more
    out = subprocess.run(
        ["gh", "api", "graphql", "-f", f"query={QUERY % (owner, name)}"], check=True, capture_output=True, text=True
    ).stdout
    nodes = json.loads(out)["data"]["repository"]["issues"]["nodes"]
    return [
        {
            "number": n["number"],
            "title": n["title"],
            "parent": (n["parent"] or {}).get("number"),
            "blocked_by": [b["number"] for b in n["blockedBy"]["nodes"]],
        }
        for n in nodes
    ]


if __name__ == "__main__":
    print("```mermaid\n" + mermaid(fetch()) + "\n```")
