"""Предобработка изображений: кириллическая загрузка, выделение объекта эталона и CLAHE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass
class QueryPrepared:
    """Результат подготовки эталонного изображения (Query)."""

    image_path: Path
    image_rgb: np.ndarray
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    roi_mode: str
    masked_preview_rgb: np.ndarray


def load_image_bgr(image_path: Path | str) -> np.ndarray:
    """Загружает изображение в формате BGR uint8 с поддержкой кириллических путей."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл изображения не найден: {path}")

    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    if raw_bytes.size == 0:
        raise ValueError(f"Файл изображения пуст: {path}")

    bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if bgr is not None and bgr.size > 0:
        return bgr

    # Резервный путь через Pillow (например, для отдельных вариантов TIFF/WebP)
    try:
        with Image.open(path) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise ValueError(f"Не удалось декодировать изображение: {path}") from exc


def load_image_rgb(image_path: Path | str) -> np.ndarray:
    """Загружает изображение в формате RGB uint8 с поддержкой кириллических путей."""
    bgr = load_image_bgr(image_path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    color_space: str = "RGB",
) -> np.ndarray:
    """Нормализует освещение через CLAHE в канале яркости L пространства LAB (или для 2D gray)."""
    if image.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(image)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Ожидалось изображение (H, W) или (H, W, 3), получено {image.shape}")

    cs = color_space.upper()
    if cs == "RGB":
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    elif cs == "BGR":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    else:
        raise ValueError(f"Неподдерживаемое цветовое пространство: {color_space}")

    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_chan)
    lab_eq = cv2.merge((l_eq, a_chan, b_chan))

    if cs == "RGB":
        return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def _fill_and_clean_mask(mask_u8: np.ndarray, min_component_ratio: float = 0.005) -> np.ndarray:
    """Морфологическая очистка бинарной маски (0/255), заполнение дыр и удаление мелкого шума."""
    h, w = mask_u8.shape[:2]
    k_size = max(3, int(round(min(h, w) * 0.015)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

    # Заполнение внутренних полостей через внешние контуры
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask_u8)

    min_area = min_component_ratio * float(h * w)
    kept = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not kept:
        kept = [max(contours, key=cv2.contourArea)]

    filled = np.zeros_like(mask_u8)
    cv2.drawContours(filled, kept, -1, 255, thickness=cv2.FILLED)
    return filled


def _build_masked_preview(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Формирует превью: фон затемнён до ~25% яркости + чёткий контур выделенного объекта."""
    h, w = image_rgb.shape[:2]
    preview = (image_rgb.astype(np.float32) * 0.25).astype(np.uint8)
    fg = mask > 0
    preview[fg] = image_rgb[fg]

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        thickness = max(2, int(round(max(h, w) / 240.0)))
        cv2.drawContours(preview, contours, -1, (0, 230, 160), thickness=thickness, lineType=cv2.LINE_AA)
    return preview


def _segment_manual_roi(
    image_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    seed: int = 42,
) -> np.ndarray:
    """Сегментация объекта по заданному пользователем прямоугольнику ROI с фоллбэком."""
    h, w = image_bgr.shape[:2]
    rx, ry, rw, rh = (int(round(v)) for v in roi)

    x0 = max(0, min(rx, w - 1))
    y0 = max(0, min(ry, h - 1))
    x1 = max(x0 + 1, min(rx + max(1, rw), w))
    y1 = max(y0 + 1, min(ry + max(1, rh), h))
    cw, ch = x1 - x0, y1 - y0

    rect_mask = np.zeros((h, w), dtype=np.uint8)
    rect_mask[y0:y1, x0:x1] = 255

    roi_area = float(cw * ch)
    img_area = float(h * w)

    # Если ROI слишком мал или покрывает почти весь кадр, GrabCut не имеет фона для обучения GMM
    if cw < 12 or ch < 12 or roi_area >= 0.90 * img_area:
        return rect_mask

    max_side = 420
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        work_bgr = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        sx0 = max(1, min(int(round(x0 * scale)), sw - 3))
        sy0 = max(1, min(int(round(y0 * scale)), sh - 3))
        sx1 = max(sx0 + 2, min(int(round(x1 * scale)), sw - 1))
        sy1 = max(sy0 + 2, min(int(round(y1 * scale)), sh - 1))
    else:
        sw, sh = w, h
        work_bgr = image_bgr
        sx0 = max(1, min(x0, w - 3))
        sy0 = max(1, min(y0, h - 3))
        sx1 = max(sx0 + 2, min(x1, w - 1))
        sy1 = max(sy0 + 2, min(y1, h - 1))

    scw, sch = sx1 - sx0, sy1 - sy0
    if scw < 6 or sch < 6 or float(scw * sch) >= 0.94 * float(sw * sh):
        return rect_mask

    gc_mask = np.zeros((sh, sw), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    try:
        cv2.setRNGSeed(seed)
        cv2.grabCut(
            work_bgr,
            gc_mask,
            (sx0, sy0, scw, sch),
            bgd_model,
            fgd_model,
            4,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error:
        return rect_mask

    fg_small = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)
    fg_small = _fill_and_clean_mask(fg_small, min_component_ratio=0.002)

    if scale < 1.0:
        fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        fg_full = fg_small

    fg_full = cv2.bitwise_and(fg_full, rect_mask)

    # Фоллбэк на прямоугольную маску, если GrabCut выродился
    if float(np.count_nonzero(fg_full)) < 0.15 * roi_area:
        return rect_mask

    return fg_full


def _compute_saliency_map(work_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Строит комбинированную карту значимости объекта [0..1] по цветовому контрасту с фоном,
    локальной градиентной энергии и мягкому центральному приору."""
    sh, sw = work_bgr.shape[:2]
    lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    pad = max(2, int(round(0.05 * min(sh, sw))))
    top = lab[:pad, :, :].reshape(-1, 3)
    left = lab[:, :pad, :].reshape(-1, 3)
    right = lab[:, sw - pad :, :].reshape(-1, 3)
    # Исключаем центральную нижнюю часть границы (часто занята торсом/основанием объекта)
    bot_left = lab[sh - pad :, : max(1, sw // 4), :].reshape(-1, 3)
    bot_right = lab[sh - pad :, min(sw - 1, (3 * sw) // 4) :, :].reshape(-1, 3)
    border_pixels = np.concatenate([top, left, right, bot_left, bot_right], axis=0)

    med_border = np.median(border_pixels, axis=0)
    border_dists = np.linalg.norm(border_pixels - med_border, axis=1)
    mad_border = float(np.median(border_dists))

    # Разбиваем периметр на локальные сегменты (14–16 патчей), чтобы неоднородный фон
    # (например, тень в углу + скатерть снизу + стена сверху) подавлялся по ближайшему сегменту рамки
    proto_list: list[np.ndarray] = [med_border]
    n_seg = 6
    for idx in range(n_seg):
        c0 = (idx * sw) // n_seg
        c1 = max(c0 + 1, ((idx + 1) * sw) // n_seg)
        proto_list.append(np.median(lab[:pad, c0:c1, :].reshape(-1, 3), axis=0))
    for idx in range(4):
        r0 = (idx * sh) // 4
        r1 = max(r0 + 1, ((idx + 1) * sh) // 4)
        proto_list.append(np.median(lab[r0:r1, :pad, :].reshape(-1, 3), axis=0))
        proto_list.append(np.median(lab[r0:r1, sw - pad :, :].reshape(-1, 3), axis=0))
    proto_list.append(np.median(bot_left, axis=0))
    proto_list.append(np.median(bot_right, axis=0))

    protos = np.stack(proto_list, axis=0)
    diff = lab[:, :, None, :] - protos[None, None, :, :]
    min_proto_dist = np.min(np.linalg.norm(diff, axis=-1), axis=-1)

    p95 = float(np.percentile(min_proto_dist, 95))
    bg_contrast = np.clip(min_proto_dist / max(p95, 1e-5), 0.0, 1.0)

    # Локальная градиентная энергия (края и текстура объекта)
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    sigma = max(3.0, 0.03 * min(sh, sw))
    grad_smooth = cv2.GaussianBlur(grad, (0, 0), sigmaX=sigma, sigmaY=sigma)
    gp95 = float(np.percentile(grad_smooth, 95))
    grad_sal = np.clip(grad_smooth / max(gp95, 1e-5), 0.0, 1.0)

    # Мягкий центральный приор
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    nx = (xx - 0.5 * sw) / (0.5 * sw)
    ny = (yy - 0.52 * sh) / (0.52 * sh)
    center_prior = np.exp(-0.55 * (nx * nx + ny * ny))
    center_prior = 0.35 + 0.65 * center_prior

    saliency = 0.52 * bg_contrast + 0.23 * grad_sal + 0.25 * center_prior
    saliency = cv2.GaussianBlur(saliency.astype(np.float32), (0, 0), sigmaX=2.0)
    s_min, s_max = float(saliency.min()), float(saliency.max())
    if s_max - s_min > 1e-6:
        saliency = (saliency - s_min) / (s_max - s_min)

    dist_from_med = np.linalg.norm(lab - med_border[None, None, :], axis=-1)
    return saliency, dist_from_med, mad_border


def _central_fallback_mask(h: int, w: int) -> np.ndarray:
    """Безопасный фоллбэк: центральная прямоугольная маска (84% ширины и высоты)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    x0 = int(round(0.08 * w))
    y0 = int(round(0.08 * h))
    x1 = max(x0 + 1, int(round(0.92 * w)))
    y1 = max(y0 + 1, int(round(0.92 * h)))
    mask[y0:y1, x0:x1] = 255
    return mask


def _segment_auto_foreground(image_bgr: np.ndarray, seed: int = 42) -> np.ndarray:
    """Автоматическая сегментация переднего плана (карта значимости + GrabCut + фоллбэк)."""
    h, w = image_bgr.shape[:2]
    if h < 16 or w < 16:
        return np.full((h, w), 255, dtype=np.uint8)

    max_side = 360
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        sw = max(24, int(round(w * scale)))
        sh = max(24, int(round(h * scale)))
        work_bgr = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = w, h
        work_bgr = image_bgr

    saliency, dist_from_med, mad_border = _compute_saliency_map(work_bgr)
    work_area = float(sh * sw)

    # Быстрый и точный путь для однородного студийного фона (COIL-100, студийные кадры SOP)
    if mad_border < 6.5:
        thr = max(14.0, 3.8 * mad_border)
        studio_fg = np.where(dist_from_med > thr, 255, 0).astype(np.uint8)
        studio_fg = _fill_and_clean_mask(studio_fg, min_component_ratio=0.004)
        ratio = float(np.count_nonzero(studio_fg)) / work_area
        if 0.03 <= ratio <= 0.94:
            if scale < 1.0:
                return cv2.resize(studio_fg, (w, h), interpolation=cv2.INTER_NEAREST)
            return studio_fg

    # Инициализация 4-уровневой маски для GrabCut
    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    p30 = float(np.percentile(saliency, 30))
    p42 = float(np.percentile(saliency, 42))
    p80 = float(np.percentile(saliency, 80))

    gc_mask[saliency >= p42] = cv2.GC_PR_FGD

    # Ядро высокой уверенности внутри центральной области
    ix0, iy0 = int(round(0.10 * sw)), int(round(0.10 * sh))
    ix1, iy1 = max(ix0 + 1, int(round(0.90 * sw))), max(iy0 + 1, int(round(0.92 * sh)))
    core_zone = np.zeros((sh, sw), dtype=bool)
    core_zone[iy0:iy1, ix0:ix1] = True
    gc_mask[core_zone & (saliency >= p80)] = cv2.GC_FGD

    # Внешняя рамка с низкой значимостью фиксируется как фон
    b_pad = max(2, int(round(0.03 * min(sh, sw))))
    border_zone = np.zeros((sh, sw), dtype=bool)
    border_zone[:b_pad, :] = True
    border_zone[:, :b_pad] = True
    border_zone[:, sw - b_pad :] = True
    border_zone[sh - b_pad :, : sw // 4] = True
    border_zone[sh - b_pad :, (3 * sw) // 4 :] = True
    gc_mask[border_zone & (saliency <= max(p30, 0.25))] = cv2.GC_BGD

    # Проверяем, чтобы у GrabCut были и фоновые, и объектные пиксели
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    if not (has_bg and has_fg):
        return _central_fallback_mask(h, w)

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.setRNGSeed(seed)
        cv2.grabCut(work_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        fg_small = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
            255,
            0,
        ).astype(np.uint8)
        fg_small = _fill_and_clean_mask(fg_small, min_component_ratio=0.008)
    except cv2.error:
        fg_small = np.zeros((sh, sw), dtype=np.uint8)

    fg_ratio = float(np.count_nonzero(fg_small)) / work_area
    if fg_ratio < 0.03 or fg_ratio > 0.98:
        # Попытка порога по значимости перед финальным центральным фоллбэком
        sal_u8 = np.clip(saliency * 255.0, 0, 255).astype(np.uint8)
        _, otsu_fg = cv2.threshold(sal_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_fg = _fill_and_clean_mask(otsu_fg, min_component_ratio=0.01)
        otsu_ratio = float(np.count_nonzero(otsu_fg)) / work_area
        if 0.05 <= otsu_ratio <= 0.92:
            fg_small = otsu_fg
        else:
            return _central_fallback_mask(h, w)

    if scale < 1.0:
        fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        fg_full = fg_small

    if float(np.count_nonzero(fg_full)) / float(h * w) < 0.03:
        return _central_fallback_mask(h, w)

    return fg_full


def prepare_query(
    image_path: Path | str,
    roi: tuple[int, int, int, int] | None = None,
) -> QueryPrepared:
    """Подготавливает эталонное изображение: загружает RGB, строит маску объекта, bbox и превью."""
    path = Path(image_path)
    image_bgr = load_image_bgr(path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]

    if roi is not None:
        roi_mode = "manual"
        mask = _segment_manual_roi(image_bgr, roi=roi, seed=42)
    else:
        roi_mode = "auto"
        mask = _segment_auto_foreground(image_bgr, seed=42)

    mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    if not np.any(mask):
        mask = _central_fallback_mask(h, w)

    bx, by, bw, bh = cv2.boundingRect(mask)
    if bw <= 0 or bh <= 0:
        bx, by, bw, bh = 0, 0, w, h
        mask[:] = 255

    bbox = (int(bx), int(by), int(bw), int(bh))
    masked_preview_rgb = _build_masked_preview(image_rgb, mask)

    return QueryPrepared(
        image_path=path,
        image_rgb=image_rgb,
        mask=mask,
        bbox=bbox,
        roi_mode=roi_mode,
        masked_preview_rgb=masked_preview_rgb,
    )
