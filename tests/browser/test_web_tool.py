# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""wiki_search_tool in real Pyodide and xeus-python kernels: the search is a cross-origin fetch to Wikipedia."""

import pytest

from kernels import run_in_pyodide, run_in_xeus

pytestmark = pytest.mark.browser

CODE = r"""
import json
from lmlite import wiki_search_tool

res = {}
res["found"] = wiki_search_tool().func(query="Dracula novel Bram Stoker", limit=2)
try:
    wiki_search_tool("unreachable.invalid", timeout=5).func(query="Dracula")
except RuntimeError as error:
    res["unreachable"] = str(error)
print("RESULT" + json.dumps(res))
"""


def check(res):
    assert "Dracula" in res["found"] and len(res["found"].splitlines()) == 2
    assert res["unreachable"].startswith("could not reach unreachable.invalid")


def test_pyodide_search_wiki_fetches_and_reports_a_failure(source_server):
    check(run_in_pyodide(source_server, CODE, packages=("tqdm", "pyodide-http")))


def test_xeus_search_wiki_fetches_and_reports_a_failure(xeus_site):
    check(run_in_xeus(xeus_site, CODE))
