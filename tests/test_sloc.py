# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

import runpy
from pathlib import Path

check_sloc = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_sloc.py"))


def test_no_module_is_over_the_source_line_limit():
    assert check_sloc["check"]() == []


def test_comments_and_blank_lines_are_not_counted(tmp_path):
    js = tmp_path / "a.js"
    js.write_text("// note\n\n/* block\nstill block */\nconst a = 1;\n/** doc */\nconst b = 2;\n")
    py = tmp_path / "a.py"
    py.write_text("# note\n\nx = 1\n")
    assert check_sloc["sloc"](js) == 2 and check_sloc["sloc"](py) == 1
