# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

from .classifier import Classifier
from .embedder import Embedder
from .models import (
    Capabilities,
    ModelInfo,
    cached_models,
    capabilities,
    clear_cache,
    hosted_base,
    model_info,
    model_task,
)
from .onnx_model import OnnxModel
from .pipeline import SUPPORTED_TASKS, Pipeline, Speech, pipeline
from .text_generator import TextGenerator
from .tokenizer import Tokenizer, tokenizer
from .tools import AgentResult, EmbeddingRouter, Tool, ToolRunner, model_tool, wiki_search_tool
from .version import __version__


def __getattr__(name):
    """``LLM``, the name of ``TextGenerator`` before 0.19, still works for two minor releases (until 0.21)."""
    if name == "LLM":
        import warnings

        warnings.warn(
            "lmlite.LLM is renamed TextGenerator and will be removed in 0.21", DeprecationWarning, stacklevel=2
        )
        return TextGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AgentResult",
    "Capabilities",
    "Classifier",
    "Embedder",
    "EmbeddingRouter",
    "ModelInfo",
    "OnnxModel",
    "Pipeline",
    "SUPPORTED_TASKS",
    "Speech",
    "TextGenerator",
    "Tokenizer",
    "Tool",
    "ToolRunner",
    "cached_models",
    "capabilities",
    "clear_cache",
    "hosted_base",
    "model_info",
    "model_task",
    "model_tool",
    "pipeline",
    "tokenizer",
    "wiki_search_tool",
    "__version__",
]
