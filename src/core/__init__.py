"""Вычислительное ядро гибридного критерия визуального сходства."""

from __future__ import annotations

from src.core.fusion import compute_integral_score
from src.core.pipeline import (
    SUPPORTED_EXTENSIONS,
    FrameResult,
    GalleryAnalysisResult,
    PipelineConfig,
    QueryPrepared,
    SimilarityPipeline,
    ThresholdResult,
    list_gallery_images,
    load_image_rgb,
    prepare_query,
    recompute_scores_and_threshold,
    render_match_visualization,
)
from src.core.preprocessing import apply_clahe, load_image_bgr
from src.core.thresholding import compute_threshold

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "FrameResult",
    "GalleryAnalysisResult",
    "PipelineConfig",
    "QueryPrepared",
    "SimilarityPipeline",
    "ThresholdResult",
    "apply_clahe",
    "compute_integral_score",
    "compute_threshold",
    "list_gallery_images",
    "load_image_bgr",
    "load_image_rgb",
    "prepare_query",
    "recompute_scores_and_threshold",
    "render_match_visualization",
]
