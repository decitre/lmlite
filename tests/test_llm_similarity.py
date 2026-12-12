# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestLLMSimilaritySearch:
    """Test TextGenerator similarity search."""

    async def test_similarity_search(self):
        """Test similarity search with mocked JS function."""
        from lmlite import Embedder

        mock_js_instance = MagicMock()
        # Mock embeddings
        mock_js_instance.embed = AsyncMock(
            side_effect=[
                [1.0, 0.0],  # query
                [1.0, 0.0],  # doc1 - perfect match
                [0.0, 1.0],  # doc2 - orthogonal
                [0.7, 0.7],  # doc3 - partial match
            ]
        )

        llm = Embedder(mock_js_instance)

        # Mock the JS cosineSimilarityBatch function
        mock_similarities = [1.0, 0.0, 0.7]

        import sys

        mock_js_module = MagicMock()
        mock_js_module.lmLite.cosineSimilarityBatch = MagicMock(return_value=mock_similarities)
        sys.modules["js"] = mock_js_module

        # Mock to_js to just return the input (simulating successful conversion)
        mock_pyodide_module = MagicMock()
        mock_pyodide_module.ffi = MagicMock()
        mock_pyodide_module.ffi.to_js = MagicMock(side_effect=lambda x: x)

        try:
            # Mock pyodide.ffi module
            sys.modules["pyodide"] = mock_pyodide_module
            sys.modules["pyodide.ffi"] = mock_pyodide_module.ffi

            results = await llm.similarity_search("query", ["doc1", "doc2", "doc3"])

            # Results should be sorted by similarity (descending)
            assert len(results) == 3
            assert results[0] == ("doc1", 1.0)
            assert results[1] == ("doc3", 0.7)
            assert results[2] == ("doc2", 0.0)

            # Verify cosineSimilarityBatch was called
            mock_js_module.lmLite.cosineSimilarityBatch.assert_called_once()
        finally:
            if "js" in sys.modules:
                del sys.modules["js"]
            if "pyodide" in sys.modules:
                del sys.modules["pyodide"]
            if "pyodide.ffi" in sys.modules:
                del sys.modules["pyodide.ffi"]


class TestLLMSimilaritySearchWithK:
    """Test similarity search with k parameter."""

    async def test_similarity_search_with_k(self):
        """Test similarity search returns top k results."""
        from lmlite import Embedder

        mock_js_instance = MagicMock()
        # Mock embeddings - need more for multiple calls
        mock_js_instance.embed = AsyncMock(
            side_effect=[
                # First search call
                [1.0, 0.0],  # query
                [1.0, 0.0],  # doc1 - perfect match
                [0.0, 1.0],  # doc2 - orthogonal
                [0.7, 0.7],  # doc3 - partial match
                # Second search call
                [1.0, 0.0],  # query
                [1.0, 0.0],  # doc1
                [0.0, 1.0],  # doc2
                [0.7, 0.7],  # doc3
            ]
        )

        llm = Embedder(mock_js_instance)

        # Mock the JS cosineSimilarityBatch function
        mock_similarities = [1.0, 0.0, 0.7]

        import sys

        mock_js_module = MagicMock()
        mock_js_module.lmLite.cosineSimilarityBatch = MagicMock(return_value=mock_similarities)
        sys.modules["js"] = mock_js_module

        # Mock to_js to just return the input (simulating successful conversion)
        mock_pyodide_module = MagicMock()
        mock_pyodide_module.ffi = MagicMock()
        mock_pyodide_module.ffi.to_js = MagicMock(side_effect=lambda x: x)

        try:
            # Mock pyodide.ffi module
            sys.modules["pyodide"] = mock_pyodide_module
            sys.modules["pyodide.ffi"] = mock_pyodide_module.ffi

            # Test with k=2
            results = await llm.similarity_search("query", ["doc1", "doc2", "doc3"], k=2)

            # Should only return top 2
            assert len(results) == 2
            assert results[0] == ("doc1", 1.0)
            assert results[1] == ("doc3", 0.7)

            # Test with k=1
            results = await llm.similarity_search("query", ["doc1", "doc2", "doc3"], k=1)
            assert len(results) == 1
            assert results[0] == ("doc1", 1.0)

        finally:
            if "js" in sys.modules:
                del sys.modules["js"]
            if "pyodide" in sys.modules:
                del sys.modules["pyodide"]
            if "pyodide.ffi" in sys.modules:
                del sys.modules["pyodide.ffi"]


class TestSimilaritySearchNoConversion:
    """Test similarity search with no conversion modules."""

    async def test_similarity_search_without_bridge_raises(self, monkeypatch):
        import sys

        from lmlite import Embedder

        monkeypatch.setitem(sys.modules, "pyodide.ffi", None)
        monkeypatch.setitem(sys.modules, "pyjs", None)
        monkeypatch.setitem(sys.modules, "js", MagicMock())
        llm = Embedder(MagicMock(embed=AsyncMock(return_value=[1.0, 0.0])))

        with pytest.raises(RuntimeError, match="pyodide.ffi or pyjs"):
            await llm.similarity_search("query", ["doc1", "doc2"])


class TestConversionFallbacks:
    """Test fallback dict conversion when pyodide/pyjs not available."""

    async def test_create_with_pyjs_fallback(self):
        """Test TextGenerator.create with pyjs module (xeus-python fallback)."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        import sys

        mock_js_module = types.ModuleType("js")

        mock_js_module.lmLite = types.SimpleNamespace()
        mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)

        # Remove pyodide, use pyjs
        pyodide_backup = sys.modules.pop("pyodide", None)
        pyodide_ffi_backup = sys.modules.pop("pyodide.ffi", None)

        mock_pyjs_module = types.ModuleType("pyjs")
        mock_pyjs_module.to_js = MagicMock(side_effect=lambda x: x)

        sys.modules["js"] = mock_js_module
        sys.modules["pyjs"] = mock_pyjs_module

        try:
            with patch("lmlite._bridge.ensure_runtime"):
                llm = await TextGenerator.create(generator_model="gpt2")
                assert llm is not None
                mock_js_module.lmLite.createRuntime.assert_called_once()
                mock_pyjs_module.to_js.assert_called()
        finally:
            if "js" in sys.modules:
                del sys.modules["js"]
            if "pyjs" in sys.modules:
                del sys.modules["pyjs"]
            if pyodide_backup:
                sys.modules["pyodide"] = pyodide_backup
            if pyodide_ffi_backup:
                sys.modules["pyodide.ffi"] = pyodide_ffi_backup

    async def test_create_without_bridge_raises(self, monkeypatch):
        """TextGenerator.create names the missing runtime instead of passing a raw dict to JavaScript."""
        import sys

        from lmlite import TextGenerator

        monkeypatch.setitem(sys.modules, "pyodide.ffi", None)
        monkeypatch.setitem(sys.modules, "pyjs", None)
        monkeypatch.setitem(sys.modules, "js", MagicMock())

        with patch("lmlite._bridge.ensure_runtime"), pytest.raises(RuntimeError, match="pyodide.ffi or pyjs"):
            await TextGenerator.create(generator_model="gpt2", auto_detect_local=False)

    async def test_similarity_search_with_pyjs_fallback(self):
        """Test similarity search with pyjs module fallback."""
        from lmlite import Embedder

        mock_js_instance = MagicMock()
        # Mock embeddings
        mock_js_instance.embed = AsyncMock(
            side_effect=[
                [1.0, 0.0],  # query
                [1.0, 0.0],  # doc1
                [0.0, 1.0],  # doc2
            ]
        )

        llm = Embedder(mock_js_instance)

        import sys

        mock_js_module = MagicMock()
        mock_js_module.lmLite.cosineSimilarityBatch = MagicMock(return_value=[1.0, 0.0])

        # Remove pyodide, use pyjs
        pyodide_backup = sys.modules.pop("pyodide", None)
        pyodide_ffi_backup = sys.modules.pop("pyodide.ffi", None)

        mock_pyjs_module = types.ModuleType("pyjs")
        mock_pyjs_module.to_js = MagicMock(side_effect=lambda x: x)

        sys.modules["js"] = mock_js_module
        sys.modules["pyjs"] = mock_pyjs_module

        try:
            results = await llm.similarity_search("query", ["doc1", "doc2"])
            assert len(results) == 2
            assert results[0] == ("doc1", 1.0)
            assert results[1] == ("doc2", 0.0)
            mock_pyjs_module.to_js.assert_called()
        finally:
            if "js" in sys.modules:
                del sys.modules["js"]
            if "pyjs" in sys.modules:
                del sys.modules["pyjs"]
            if pyodide_backup:
                sys.modules["pyodide"] = pyodide_backup
            if pyodide_ffi_backup:
                sys.modules["pyodide.ffi"] = pyodide_ffi_backup


class TestCreateWithPyodide:
    """Test TextGenerator creation with Pyodide conversion."""

    async def test_create_with_pyodide_to_js(self):
        """Test TextGenerator.create with pyodide.ffi.to_js conversion."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        import sys

        mock_js_module = types.ModuleType("js")

        mock_js_module.lmLite = types.SimpleNamespace()
        mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)

        mock_pyodide_ffi = MagicMock()
        mock_pyodide_ffi.to_js = MagicMock(side_effect=lambda x: x)

        sys.modules["js"] = mock_js_module
        sys.modules["pyodide.ffi"] = mock_pyodide_ffi

        try:
            with patch("lmlite._bridge.ensure_runtime"):
                llm = await TextGenerator.create(generator_model="gpt2")
                assert llm is not None
                mock_pyodide_ffi.to_js.assert_called_once()
        finally:
            if "js" in sys.modules:
                del sys.modules["js"]
            if "pyodide.ffi" in sys.modules:
                del sys.modules["pyodide.ffi"]
