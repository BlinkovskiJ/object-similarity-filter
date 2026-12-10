"""Графический интерфейс приложения отбора релевантных изображений объекта (tkinter)."""

from __future__ import annotations

__all__ = ["SimilarityApp", "main"]


def __getattr__(name: str):
    if name in ("SimilarityApp", "main"):
        from src.gui.app import SimilarityApp, main

        return {"SimilarityApp": SimilarityApp, "main": main}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
