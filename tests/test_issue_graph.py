# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

import runpy
from pathlib import Path

mermaid = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/issue_graph.py"))["mermaid"]


def test_the_graph_has_parent_and_blocking_edges_and_skips_unlinked_issues():
    issues = [
        {"number": 1, "title": "Tracking", "parent": None, "blocked_by": []},
        {"number": 2, "title": 'A "quoted" child', "parent": 1, "blocked_by": [3]},
        {"number": 3, "title": "Blocker", "parent": None, "blocked_by": []},
        {"number": 4, "title": "Alone", "parent": None, "blocked_by": []},
    ]
    graph = mermaid(issues)

    assert "n1 --> n2" in graph and "n3 -.-> n2" in graph
    assert "A 'quoted' child" in graph
    assert "#4" not in graph
