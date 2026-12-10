"""Глобальная ветвь: CPU-инференс предобученных ONNX-моделей, L2-эмбеддинги и расчёт S_glob."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from src.core.preprocessing import QueryPrepared

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_CONFIG_PATH = MODELS_DIR / "models_config.json"

_CACHE_LOCK = threading.Lock()
_CONFIG_CACHE: dict[str, Any] | None = None
_SESSION_CACHE: dict[str, tuple[ort.InferenceSession, dict[str, Any]]] = {}


def load_models_config() -> dict[str, Any]:
    """Читает и кеширует конфигурацию ONNX-моделей из models/models_config.json."""
    global _CONFIG_CACHE
    with _CACHE_LOCK:
        if _CONFIG_CACHE is None:
            if not MODELS_CONFIG_PATH.is_file():
                raise FileNotFoundError(
                    f"Конфигурация ONNX-моделей не найдена: {MODELS_CONFIG_PATH}"
                )
            with MODELS_CONFIG_PATH.open("r", encoding="utf-8") as fh:
                _CONFIG_CACHE = json.load(fh)
        return _CONFIG_CACHE


def get_onnx_session(model_name: str = "dinov2_small") -> tuple[ort.InferenceSession, dict[str, Any]]:
    """Возвращает закешированную сессию onnxruntime на CPUExecutionProvider и метаданные модели."""
    cfg = load_models_config()
    models_map = cfg.get("models", {})
    key = model_name.strip()
    if key not in models_map:
        raise ValueError(
            f"Неизвестная ONNX-модель '{model_name}'. Доступные: {tuple(models_map.keys())}"
        )

    with _CACHE_LOCK:
        if key not in _SESSION_CACHE:
            model_cfg = models_map[key]
            model_path = MODELS_DIR / model_cfg["local_filename"]
            if not model_path.is_file():
                raise FileNotFoundError(f"Файл ONNX-модели отсутствует: {model_path}")

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            _SESSION_CACHE[key] = (session, model_cfg)
        return _SESSION_CACHE[key]


def crop_rgb_with_padding(
    image_rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    pad_ratio: float = 0.08,
) -> np.ndarray:
    """Вырезает область bbox с относительным отступом pad_ratio в пределах границ кадра."""
    h, w = image_rgb.shape[:2]
    bx, by, bw, bh = bbox
    if bw <= 0 or bh <= 0:
        return image_rgb

    pad = int(round(pad_ratio * float(max(bw, bh))))
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(w, bx + bw + pad)
    y1 = min(h, by + bh + pad)

    if x1 - x0 < 8 or y1 - y0 < 8:
        return image_rgb
    return image_rgb[y0:y1, x0:x1]


def _preprocess_for_onnx(image_rgb: np.ndarray, preprocess_cfg: dict[str, Any]) -> np.ndarray:
    """Выполняет масштабирование короткой стороны, центральный кроп и ImageNet-нормализацию."""
    shortest = int(preprocess_cfg.get("resize_shortest_edge", 256))
    crop_size = int(preprocess_cfg.get("crop_size", 224))
    rescale = float(preprocess_cfg.get("rescale_factor", 1.0 / 255.0))
    mean = np.asarray(preprocess_cfg.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.asarray(preprocess_cfg.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)

    h, w = image_rgb.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Пустое изображение передано в глобальную ветвь ONNX.")

    if h <= w:
        nh = shortest
        nw = max(shortest, int(round(float(w) * float(shortest) / float(h))))
    else:
        nw = shortest
        nh = max(shortest, int(round(float(h) * float(shortest) / float(w))))

    interp = cv2.INTER_AREA if (nh < h and nw < w) else cv2.INTER_CUBIC
    resized = cv2.resize(image_rgb, (nw, nh), interpolation=interp)

    y0 = max(0, (nh - crop_size) // 2)
    x0 = max(0, (nw - crop_size) // 2)
    cropped = resized[y0 : y0 + crop_size, x0 : x0 + crop_size]
    if cropped.shape[0] != crop_size or cropped.shape[1] != crop_size:
        cropped = cv2.resize(cropped, (crop_size, crop_size), interpolation=cv2.INTER_CUBIC)

    arr = cropped.astype(np.float32) * rescale
    arr = (arr - mean) / std
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw[None, :, :, :], dtype=np.float32)


def extract_embedding(image_rgb: np.ndarray, model_name: str = "dinov2_small") -> np.ndarray:
    """Извлекает L2-нормированный вектор признаков из RGB-изображения через ONNX Runtime."""
    session, model_cfg = get_onnx_session(model_name)
    tensor = _preprocess_for_onnx(image_rgb, model_cfg["preprocess"])

    input_name = model_cfg.get("input_name") or session.get_inputs()[0].name
    output_name = model_cfg.get("output_name") or session.get_outputs()[0].name

    out = session.run([output_name], {input_name: tensor})[0]
    pooling = model_cfg.get("pooling", "flat")
    if pooling == "cls":
        vec = np.asarray(out[0, 0, :], dtype=np.float32)
    elif pooling == "flat":
        vec = np.asarray(out.reshape(-1), dtype=np.float32)
    else:
        raise ValueError(f"Неизвестный тип пулинга ONNX-модели: {pooling}")

    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12 or not np.isfinite(norm):
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def extract_query_embedding(query: QueryPrepared, model_name: str = "dinov2_small") -> np.ndarray:
    """Извлекает L2-нормированный эмбеддинг эталона по выделенной области bbox с небольшим отступом."""
    pad_ratio = 0.06 if query.roi_mode == "manual" else 0.08
    crop_rgb = crop_rgb_with_padding(query.image_rgb, query.bbox, pad_ratio=pad_ratio)
    return extract_embedding(crop_rgb, model_name=model_name)


def compute_global_similarity(
    query_embedding: np.ndarray,
    gallery_rgb: np.ndarray,
    model_name: str = "dinov2_small",
    homography_valid: bool = False,
    localized_bbox: tuple[int, int, int, int] | None = None,
) -> float:
    """Вычисляет оценку S_glob ∈ [0.0, 1.0] с локализацией области при валидной гомографии и фоллбэком."""
    emb_full = extract_embedding(gallery_rgb, model_name=model_name)
    cos_full = float(np.dot(query_embedding, emb_full))

    if homography_valid and localized_bbox is not None:
        loc_crop = crop_rgb_with_padding(gallery_rgb, localized_bbox, pad_ratio=0.08)
        emb_loc = extract_embedding(loc_crop, model_name=model_name)
        cos_loc = float(np.dot(query_embedding, emb_loc))
        cos_sim = max(cos_loc, cos_full)
    else:
        cos_sim = cos_full

    return float(np.clip(cos_sim, 0.0, 1.0))
