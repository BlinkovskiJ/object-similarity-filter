"""Единый фасад вычислительного ядра анализа визуального сходства (SimilarityPipeline)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.core.fusion import compute_integral_score
from src.core.global_branch import compute_global_similarity, extract_query_embedding
from src.core.local_branch import (
    extract_query_local_features,
    match_local_features,
    normalize_descriptor_name,
)
from src.core.preprocessing import QueryPrepared, load_image_rgb, prepare_query as _prepare_query_impl
from src.core.thresholding import ThresholdResult, compute_threshold

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
)


@dataclass
class PipelineConfig:
    """Конфигурация запуска гибридного пайплайна оценки сходства и пороговой фильтрации."""

    descriptor: str = "SIFT"
    criterion_mode: str = "hybrid"
    alpha: float = 0.5
    threshold_method: str = "gmm"
    manual_threshold: float = 0.5
    check_bimodality: bool = True
    onnx_model_name: str = "dinov2_small"
    random_state: int = 42


@dataclass
class FrameResult:
    """Результат анализа одного кадра галереи относительно эталона."""

    image_path: Path
    filename: str
    score: float
    s_loc: float
    s_glob: float
    num_inliers: int
    num_good_matches: int
    homography_valid: bool
    homography_matrix: np.ndarray | None
    projected_corners: np.ndarray | None
    localized_bbox: tuple[int, int, int, int] | None
    elapsed_ms: float
    is_relevant: bool


@dataclass
class GalleryAnalysisResult:
    """Сводный результат анализа всей галереи изображений."""

    query: QueryPrepared
    config: PipelineConfig
    items: list[FrameResult]
    threshold_result: ThresholdResult
    total_elapsed_sec: float
    mean_frame_ms: float


def list_gallery_images(gallery_dir: Path | str) -> list[Path]:
    """Возвращает отсортированный список поддерживаемых файлов изображений в директории галереи."""
    g_dir = Path(gallery_dir)
    if not g_dir.exists():
        raise FileNotFoundError(f"Директория галереи не найдена: {g_dir}")
    if not g_dir.is_dir():
        raise NotADirectoryError(f"Указанный путь не является директорией: {g_dir}")

    images: list[Path] = []
    for entry in g_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                if entry.stat().st_size > 0:
                    images.append(entry)
            except OSError:
                continue

    images.sort(key=lambda p: (p.name.lower(), p.name))
    return images


def _load_ui_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Загружает системный шрифт с поддержкой кириллицы для подписи визуализаций."""
    candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "DejaVuSans.ttf",
    ]
    for font_path in candidates:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_badge_pil(
    image_rgb: np.ndarray,
    text: str,
    pos: tuple[int, int] = (12, 12),
    bg_color: tuple[int, int, int] = (24, 32, 44),
    accent_color: tuple[int, int, int] = (0, 220, 140),
) -> np.ndarray:
    """Рисует аккуратную плашку с кириллическим текстом поверх RGB-изображения."""
    pil_img = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_img, "RGBA")
    font_size = max(13, min(20, int(round(image_rgb.shape[0] / 28.0))))
    font = _load_ui_font(size=font_size)

    x, y = pos
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
    except AttributeError:
        tw, th = len(text) * (font_size // 2 + 2), font_size + 4

    pad_x, pad_y = 10, 6
    rect = (x, y, x + tw + pad_x * 2 + 6, y + th + pad_y * 2)
    draw.rectangle(rect, fill=(bg_color[0], bg_color[1], bg_color[2], 215))
    draw.rectangle((x, y, x + 5, y + th + pad_y * 2), fill=(accent_color[0], accent_color[1], accent_color[2], 255))
    draw.text((x + pad_x + 5, y + pad_y - 1), text, fill=(245, 248, 252, 255), font=font)
    return np.asarray(pil_img, dtype=np.uint8)


def _resize_to_height(image_rgb: np.ndarray, target_h: int) -> tuple[np.ndarray, float]:
    """Масштабирует RGB-изображение до заданной высоты с сохранением пропорций."""
    h, w = image_rgb.shape[:2]
    if h == target_h:
        return image_rgb.copy(), 1.0
    scale = float(target_h) / float(max(h, 1))
    nw = max(16, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image_rgb, (nw, target_h), interpolation=interp), scale


def _resize_max_side(image_rgb: np.ndarray, max_side: int = 960) -> tuple[np.ndarray, float]:
    """Ограничивает максимальную сторону изображения для быстрой и чёткой отрисовки."""
    h, w = image_rgb.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return image_rgb.copy(), 1.0
    scale = float(max_side) / float(m)
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    return cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_AREA), scale


def _draw_projected_quad(
    canvas_rgb: np.ndarray,
    corners: np.ndarray,
    scale: float = 1.0,
    localized_bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Отрисовывает полупрозрачный полигон гомографии и локализованную рамку."""
    out = canvas_rgb.copy()
    pts = np.round(corners * scale).astype(np.int32).reshape((-1, 1, 2))

    overlay = out.copy()
    cv2.fillPoly(overlay, [pts], (0, 215, 135))
    out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0.0)

    if localized_bbox is not None:
        lx, ly, lw, lh = localized_bbox
        x0 = int(round(lx * scale))
        y0 = int(round(ly * scale))
        x1 = int(round((lx + lw) * scale))
        y1 = int(round((ly + lh) * scale))
        cv2.rectangle(out, (x0, y0), (x1, y1), (70, 195, 255), thickness=1, lineType=cv2.LINE_AA)

    thickness = max(2, int(round(max(out.shape[:2]) / 260.0)))
    cv2.polylines(out, [pts], isClosed=True, color=(0, 235, 145), thickness=thickness, lineType=cv2.LINE_AA)
    for pt in pts.reshape(-1, 2):
        cv2.circle(out, (int(pt[0]), int(pt[1])), radius=thickness + 2, color=(255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(out, (int(pt[0]), int(pt[1])), radius=thickness, color=(0, 190, 115), thickness=-1, lineType=cv2.LINE_AA)
    return out


class SimilarityPipeline:
    """Высокоуровневый пайплайн подготовки эталона, анализа галереи, пересчёта порога и визуализации."""

    def prepare_query(
        self,
        image_path: Path | str,
        roi: tuple[int, int, int, int] | None = None,
    ) -> QueryPrepared:
        """Выполняет загрузку эталона и автоматическое/ручное выделение целевого объекта."""
        return _prepare_query_impl(image_path=image_path, roi=roi)

    def analyze_gallery(
        self,
        query: QueryPrepared | Path | str,
        gallery_dir_or_paths: Path | str | Sequence[Path | str],
        config: PipelineConfig | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> GalleryAnalysisResult:
        """Запускает полный двухветвевой анализ галереи и адаптивную пороговую фильтрацию."""
        cfg = replace(config) if config is not None else PipelineConfig()
        t_start = time.perf_counter()

        if isinstance(query, QueryPrepared):
            prepared_query = query
        else:
            prepared_query = self.prepare_query(query, roi=None)

        if isinstance(gallery_dir_or_paths, (str, Path)):
            image_paths = list_gallery_images(gallery_dir_or_paths)
        else:
            image_paths = [Path(p) for p in gallery_dir_or_paths]

        total = len(image_paths)
        if total == 0:
            empty_thr = compute_threshold(
                [],
                method=cfg.threshold_method,
                manual_threshold=cfg.manual_threshold,
                check_bimodality=cfg.check_bimodality,
                random_state=cfg.random_state,
            )
            return GalleryAnalysisResult(
                query=prepared_query,
                config=cfg,
                items=[],
                threshold_result=empty_thr,
                total_elapsed_sec=time.perf_counter() - t_start,
                mean_frame_ms=0.0,
            )

        # Кешируем признаки эталона один раз на весь прогон галереи
        desc_name = normalize_descriptor_name(cfg.descriptor)
        query_local = extract_query_local_features(prepared_query, descriptor=desc_name)
        query_emb = extract_query_embedding(prepared_query, model_name=cfg.onnx_model_name)

        raw_items: list[FrameResult] = []
        cancelled = False

        for idx, img_path in enumerate(image_paths, start=1):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            f_t0 = time.perf_counter()
            gal_rgb = load_image_rgb(img_path)

            loc_out = match_local_features(
                query_features=query_local,
                gallery_rgb=gal_rgb,
                ratio_thresh=0.75,
                random_state=cfg.random_state,
                keep_inlier_points=False,
            )
            s_glob = compute_global_similarity(
                query_embedding=query_emb,
                gallery_rgb=gal_rgb,
                model_name=cfg.onnx_model_name,
                homography_valid=loc_out.homography_valid,
                localized_bbox=loc_out.localized_bbox,
            )
            score = compute_integral_score(
                s_loc=loc_out.s_loc,
                s_glob=s_glob,
                criterion_mode=cfg.criterion_mode,
                alpha=cfg.alpha,
                homography_valid=loc_out.homography_valid,
            )
            f_elapsed_ms = (time.perf_counter() - f_t0) * 1000.0

            raw_items.append(
                FrameResult(
                    image_path=img_path,
                    filename=img_path.name,
                    score=score,
                    s_loc=loc_out.s_loc,
                    s_glob=s_glob,
                    num_inliers=loc_out.num_inliers,
                    num_good_matches=loc_out.num_good_matches,
                    homography_valid=loc_out.homography_valid,
                    homography_matrix=loc_out.homography_matrix,
                    projected_corners=loc_out.projected_corners,
                    localized_bbox=loc_out.localized_bbox,
                    elapsed_ms=f_elapsed_ms,
                    is_relevant=False,
                )
            )

            if progress_callback is not None:
                progress_callback(idx, total, img_path.name)

        scores = [item.score for item in raw_items]
        thr_res = compute_threshold(
            scores=scores,
            method=cfg.threshold_method,
            manual_threshold=cfg.manual_threshold,
            check_bimodality=cfg.check_bimodality,
            random_state=cfg.random_state,
        )
        if cancelled:
            thr_res.details["cancelled"] = True

        allow_relevant = (not cfg.check_bimodality) or thr_res.is_bimodal
        for item in raw_items:
            item.is_relevant = bool(allow_relevant and (item.score >= thr_res.threshold))

        raw_items.sort(key=lambda it: (-it.score, it.filename.lower()))
        total_elapsed_sec = time.perf_counter() - t_start
        mean_frame_ms = (
            float(np.mean([it.elapsed_ms for it in raw_items])) if raw_items else 0.0
        )

        return GalleryAnalysisResult(
            query=prepared_query,
            config=cfg,
            items=raw_items,
            threshold_result=thr_res,
            total_elapsed_sec=total_elapsed_sec,
            mean_frame_ms=mean_frame_ms,
        )

    def recompute_scores_and_threshold(
        self,
        analysis: GalleryAnalysisResult,
        config: PipelineConfig,
    ) -> GalleryAnalysisResult:
        """Мгновенно пересчитывает интегральные оценки S, порог T и флаги is_relevant без SIFT/ONNX."""
        cfg = replace(config)
        updated_items: list[FrameResult] = []
        for item in analysis.items:
            new_score = compute_integral_score(
                s_loc=item.s_loc,
                s_glob=item.s_glob,
                criterion_mode=cfg.criterion_mode,
                alpha=cfg.alpha,
                homography_valid=item.homography_valid,
            )
            updated_items.append(replace(item, score=new_score, is_relevant=False))

        scores = [it.score for it in updated_items]
        thr_res = compute_threshold(
            scores=scores,
            method=cfg.threshold_method,
            manual_threshold=cfg.manual_threshold,
            check_bimodality=cfg.check_bimodality,
            random_state=cfg.random_state,
        )

        allow_relevant = (not cfg.check_bimodality) or thr_res.is_bimodal
        for item in updated_items:
            item.is_relevant = bool(allow_relevant and (item.score >= thr_res.threshold))

        updated_items.sort(key=lambda it: (-it.score, it.filename.lower()))
        return GalleryAnalysisResult(
            query=analysis.query,
            config=cfg,
            items=updated_items,
            threshold_result=thr_res,
            total_elapsed_sec=analysis.total_elapsed_sec,
            mean_frame_ms=analysis.mean_frame_ms,
        )

    def render_match_visualization(
        self,
        query: QueryPrepared,
        frame_result: FrameResult,
        mode: str = "projection",
        descriptor: str = "SIFT",
    ) -> np.ndarray:
        """Рендерит RGB uint8 визуализацию для детального инспектора GUI:
        'projection' | 'inliers' | 'pair'."""
        vis_mode = mode.strip().lower()
        if vis_mode not in ("projection", "inliers", "pair"):
            raise ValueError(
                f"Неизвестный режим визуализации '{mode}'. Допустимые: ('projection', 'inliers', 'pair')"
            )

        gal_rgb = load_image_rgb(frame_result.image_path)

        if vis_mode == "projection":
            canvas, scale = _resize_max_side(gal_rgb, max_side=900)
            if frame_result.homography_valid and frame_result.projected_corners is not None:
                canvas = _draw_projected_quad(
                    canvas,
                    corners=frame_result.projected_corners,
                    scale=scale,
                    localized_bbox=frame_result.localized_bbox,
                )
                label = (
                    f"Гомография: {frame_result.num_inliers} инл. | "
                    f"S = {frame_result.score * 100.0:.1f}%"
                )
                canvas = _draw_badge_pil(canvas, label, accent_color=(0, 225, 140))
            else:
                h, w = canvas.shape[:2]
                cv2.rectangle(canvas, (2, 2), (w - 3, h - 3), (235, 165, 45), thickness=3)
                label = (
                    f"Фоллбэк: полный кадр (инл.: {frame_result.num_inliers}) | "
                    f"S = {frame_result.score * 100.0:.1f}%"
                )
                canvas = _draw_badge_pil(canvas, label, accent_color=(235, 165, 45))
            return canvas

        target_h = 460
        gap = 14
        q_base = query.image_rgb.copy()
        bx, by, bw, bh = query.bbox
        q_thick = max(2, int(round(max(q_base.shape[:2]) / 240.0)))
        cv2.rectangle(
            q_base,
            (bx, by),
            (bx + bw, by + bh),
            (0, 225, 155),
            thickness=q_thick,
            lineType=cv2.LINE_AA,
        )

        q_vis, q_scale = _resize_to_height(q_base, target_h)
        g_vis, g_scale = _resize_to_height(gal_rgb, target_h)

        if vis_mode == "pair":
            if frame_result.homography_valid and frame_result.projected_corners is not None:
                g_vis = _draw_projected_quad(
                    g_vis,
                    corners=frame_result.projected_corners,
                    scale=g_scale,
                    localized_bbox=frame_result.localized_bbox,
                )

            qw = q_vis.shape[1]
            gw = g_vis.shape[1]
            combined = np.full((target_h, qw + gap + gw, 3), 30, dtype=np.uint8)
            combined[:, :qw] = q_vis
            combined[:, qw + gap :] = g_vis

            combined = _draw_badge_pil(
                combined,
                "Эталон (Query)",
                pos=(10, 10),
                accent_color=(70, 185, 255),
            )
            status_txt = "Релевантно" if frame_result.is_relevant else "Шум"
            accent = (0, 225, 140) if frame_result.is_relevant else (230, 105, 95)
            combined = _draw_badge_pil(
                combined,
                f"{frame_result.filename} · {status_txt} ({frame_result.score * 100.0:.1f}%)",
                pos=(qw + gap + 10, 10),
                accent_color=accent,
            )
            return combined

        # vis_mode == "inliers"
        # Затемняем фоновые изображения (~42% тёмный слой), чтобы инлайеры и линии чётко выделялись
        dim_factor = 0.58
        q_vis = np.clip(np.round(q_vis.astype(np.float32) * dim_factor), 0, 255).astype(np.uint8)
        g_vis = np.clip(np.round(g_vis.astype(np.float32) * dim_factor), 0, 255).astype(np.uint8)

        desc_name = normalize_descriptor_name(descriptor)
        qlf = extract_query_local_features(query, descriptor=desc_name)
        loc = match_local_features(
            query_features=qlf,
            gallery_rgb=gal_rgb,
            ratio_thresh=0.75,
            random_state=42,
            keep_inlier_points=True,
        )

        if loc.homography_valid and loc.projected_corners is not None:
            g_vis = _draw_projected_quad(
                g_vis,
                corners=loc.projected_corners,
                scale=g_scale,
                localized_bbox=loc.localized_bbox,
            )

        qw = q_vis.shape[1]
        gw = g_vis.shape[1]
        combined = np.full((target_h, qw + gap + gw, 3), 28, dtype=np.uint8)
        combined[:, :qw] = q_vis
        combined[:, qw + gap :] = g_vis

        if (
            loc.inlier_query_pts is not None
            and loc.inlier_gallery_pts is not None
            and len(loc.inlier_query_pts) > 0
        ):
            n_pts = len(loc.inlier_query_pts)
            max_lines = 85
            if n_pts > max_lines:
                indices = np.linspace(0, n_pts - 1, max_lines, dtype=int)
            else:
                indices = np.arange(n_pts)

            x_offset = qw + gap
            color = (0, 255, 165) if loc.homography_valid else (255, 215, 0)
            outline_color = (15, 23, 42)
            for idx in indices:
                qx, qy = loc.inlier_query_pts[idx]
                gx, gy = loc.inlier_gallery_pts[idx]
                p1 = (int(round(qx * q_scale)), int(round(qy * q_scale)))
                p2 = (int(round(gx * g_scale)) + x_offset, int(round(gy * g_scale)))
                # Тёмная подложка + яркая линия делают соответствия хорошо заметными на любом фоне
                cv2.line(combined, p1, p2, outline_color, thickness=4, lineType=cv2.LINE_AA)
                cv2.line(combined, p1, p2, color, thickness=2, lineType=cv2.LINE_AA)
                cv2.circle(combined, p1, radius=6, color=outline_color, thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(combined, p1, radius=4, color=(255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(combined, p2, radius=6, color=outline_color, thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(combined, p2, radius=4, color=color, thickness=-1, lineType=cv2.LINE_AA)

            badge_text = (
                f"{desc_name}: инлайеров {loc.num_inliers} из {loc.num_good_matches} "
                f"({'Гомография' if loc.homography_valid else 'Без валидной проекции'})"
            )
            accent = (0, 225, 140) if loc.homography_valid else (235, 165, 45)
        else:
            badge_text = (
                f"{desc_name}: геометрические инлайеры отсутствуют "
                f"(сопоставлений Лоу: {loc.num_good_matches})"
            )
            accent = (230, 105, 95)

        combined = _draw_badge_pil(combined, badge_text, pos=(10, 10), accent_color=accent)
        return combined


_DEFAULT_PIPELINE = SimilarityPipeline()


def prepare_query(
    image_path: Path | str,
    roi: tuple[int, int, int, int] | None = None,
) -> QueryPrepared:
    """Модульная функция-обёртка подготовки эталона."""
    return _DEFAULT_PIPELINE.prepare_query(image_path=image_path, roi=roi)


def recompute_scores_and_threshold(
    analysis: GalleryAnalysisResult,
    config: PipelineConfig,
) -> GalleryAnalysisResult:
    """Модульная функция-обёртка пересчёта интегрального критерия и порога."""
    return _DEFAULT_PIPELINE.recompute_scores_and_threshold(analysis=analysis, config=config)


def render_match_visualization(
    query: QueryPrepared,
    frame_result: FrameResult,
    mode: str = "projection",
    descriptor: str = "SIFT",
) -> np.ndarray:
    """Модульная функция-обёртка отрисовки визуализации сопоставления."""
    return _DEFAULT_PIPELINE.render_match_visualization(
        query=query,
        frame_result=frame_result,
        mode=mode,
        descriptor=descriptor,
    )
