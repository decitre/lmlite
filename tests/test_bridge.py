# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""The conversions between JavaScript proxies and Python objects, with stand-ins for the two bridges."""

import sys
import types

import pytest

from lmlite import _bridge


class Proxy:
    def __init__(self, value):
        self.value = value

    def to_py(self):
        return self.value


@pytest.fixture(autouse=True)
def no_bridge(monkeypatch):
    for name in ("pyodide", "pyodide.ffi", "pyjs", "js"):
        monkeypatch.setitem(sys.modules, name, None)


def test_proxies_become_plain_objects_at_any_depth():
    value = {"a": Proxy([Proxy((1, "x"))]), "b": iter([2])}
    assert _bridge._to_python_deep(value) == {"a": [(1, "x")], "b": [2]}


def test_a_to_py_that_cannot_convert_keeps_the_value():
    class Broken:
        def to_py(self):
            raise TypeError

    broken = Broken()
    assert _bridge._to_python_deep(broken) is broken


@pytest.mark.parametrize("bridge", ["pyodide.ffi", "pyjs"])
def test_each_bridge_converts_both_ways(monkeypatch, bridge):
    fake = types.SimpleNamespace(
        to_py=lambda value: "converted" if isinstance(value, Proxy) else value, to_js=lambda value: ("js", value)
    )
    monkeypatch.setitem(sys.modules, "pyodide", types.SimpleNamespace(ffi=fake))
    monkeypatch.setitem(sys.modules, bridge, fake)
    assert _bridge._to_python_deep(Proxy(None)) == "converted"
    assert _bridge._to_js([1]) == ("js", [1])


def test_without_a_bridge_to_js_and_runtime_say_what_is_needed():
    with pytest.raises(RuntimeError, match="need pyodide.ffi or pyjs"):
        _bridge._to_js({})
    with pytest.raises(ModuleNotFoundError, match="browser kernel"):
        _bridge._runtime()


def test_bytes_come_from_either_kind_of_buffer():
    class Buffer:
        def to_bytes(self):
            return b"pyodide"

    assert _bridge._bytes_of(memoryview(b"raw")) == b"raw"
    assert _bridge._bytes_of(Buffer()) == b"pyodide"
    assert _bridge._bytes_of(Proxy([1, 2])) == b"\x01\x02"


def test_js_callable_without_a_bridge_is_the_function_itself():
    function = print
    with _bridge._js_callable(function) as callback:
        assert callback is function
