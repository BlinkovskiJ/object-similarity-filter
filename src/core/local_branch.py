"""Локальная ветвь: CLAHE, SIFT/AKAZE, тест отношения Лоу, верификация гомографии (MAGSAC/RANSAC) и S_loc."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.core.preprocessing import QueryPrepared, apply_clahe

VALID_DESCRIPTORS: tuple[str, ...] = ("SIFT", "AKAZE")


@dataclass
class QueryLocalFeatures:
    """Кешированные локальные ключевые точки и дескрипторы эталонного изображения."""

    descriptor_name: str
    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray | None
    bbox_corners: np.ndarray
    image_shape: tuple[int, int]


@dataclass
class LocalBranchOutput:
    """Результат сопоставления локальных признаков эталона с одним кадром галереи."""

    s_loc: float
    num_inliers: int
    num_good_matches: int
    homography_valid: bool
    homography_matrix: np.ndarray | None
    projected_corners: np.ndarray | None
    localized_bbox: tuple[int, int, int, int] | None
    inlier_query_pts: np.ndarray | None = None
    inlier_gallery_pts: np.ndarray | None = None


def normalize_descriptor_name(descriptor: str) -> str:
    """Нормализует название дескриптора ('SIFT' или 'AKAZE')."""
    token = descriptor.strip().upper().split()[0].split("+")[0].strip()
    if token not in VALID_DESCRIPTORS:
        raise ValueError(
            f"Неподдерживаемый локальный дескриптор '{descriptor}'. Допустимые: {VALID_DESCRIPTORS}"
        )
    return token


def _create_detector_and_norm(descriptor_name: str) -> tuple[cv2.Feature2D, int]:
    """Создаёт экземпляр детектора/дескриптора OpenCV и возвращает соответствующую норму BFMatcher."""
    name = normalize_descriptor_name(descriptor_name)
    if name == "SIFT":
        return cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.025), cv2.NORM_L2
    akaze_create = getattr(cv2, "AKAZE_create", None)
    if akaze_create is not None:
        return akaze_create(threshold=0.0007), cv2.NORM_HAMMING
    # В OpenCV 5.0-dev модуль features2d может собираться без AKAZE — безопасный бинарный фоллбэк на ORB
    return cv2.ORB_create(nfeatures=2500, scaleFactor=1.2, nlevels=8), cv2.NORM_HAMMING


def _prepare_clahe_gray_scaled(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    min_side_target: int = 256,
    max_side_limit: int = 1000,
) -> tuple[np.ndarray, np.ndarray | None, float, float]:
    """Применяет CLAHE, переводит в оттенки серого и масштабирует изображение в рабочий диапазон."""
    clahe_rgb = apply_clahe(image_rgb, clip_limit=2.0, tile_grid_size=(8, 8), color_space="RGB")
    gray = cv2.cvtColor(clahe_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    max_side = max(h, w)

    if max_side > max_side_limit:
        scale = float(max_side_limit) / float(max_side)
        nw = max(16, int(round(w * scale)))
        nh = max(16, int(round(h * scale)))
        work_gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    elif max_side < 220:
        scale = float(min_side_target) / float(max(max_side, 1))
        nw = max(16, int(round(w * scale)))
        nh = max(16, int(round(h * scale)))
        work_gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_CUBIC)
    else:
        nw, nh = w, h
        work_gray = gray

    work_mask: np.ndarray | None = None
    if mask is not None:
        if (nw, nh) != (w, h):
            work_mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        else:
            work_mask = mask.copy()

    sx = float(w) / float(nw)
    sy = float(h) / float(nh)
    return work_gray, work_mask, sx, sy


def _rescale_keypoints(
    keypoints: tuple[cv2.KeyPoint, ...] | list[cv2.KeyPoint],
    sx: float,
    sy: float,
) -> tuple[cv2.KeyPoint, ...]:
    """Пересчитывает координаты ключевых точек обратно в пиксели исходного изображения."""
    if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6:
        return tuple(keypoints)

    s_mean = 0.5 * (sx + sy)
    scaled: list[cv2.KeyPoint] = []
    for kp in keypoints:
        scaled.append(
            cv2.KeyPoint(
                x=float(kp.pt[0]) * sx,
                y=float(kp.pt[1]) * sy,
                size=float(kp.size) * s_mean,
                angle=float(kp.angle),
                response=float(kp.response),
                octave=int(kp.octave),
                class_id=int(kp.class_id),
            )
        )
    return tuple(scaled)


def extract_query_local_features(
    query: QueryPrepared,
    descriptor: str = "SIFT",
) -> QueryLocalFeatures:
    """Извлекает ключевые точки и дескрипторы эталона внутри расширенной маски объекта."""
    desc_name = normalize_descriptor_name(descriptor)
    detector, _ = _create_detector_and_norm(desc_name)

    h, w = query.image_rgb.shape[:2]
    work_gray, work_mask, sx, sy = _prepare_clahe_gray_scaled(query.image_rgb, mask=query.mask)
    wh, ww = work_gray.shape[:2]

    # Слегка расширяем маску объекта, чтобы включить информативные граничные градиенты
    dilated_mask: np.ndarray | None = None
    if work_mask is not None and np.any(work_mask):
        rad = max(5, int(round(0.025 * max(wh, ww))) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad, rad))
        dilated_mask = cv2.dilate(work_mask, kernel, iterations=1)

    kps, descs = detector.detectAndCompute(work_gray, dilated_mask)

    # Фоллбэк на прямоугольник bbox или весь кадр, если маска гладкая и дала слишком мало точек
    if descs is None or len(kps) < 8:
        bx, by, bw, bh = query.bbox
        rect_mask = np.zeros((wh, ww), dtype=np.uint8)
        rx0 = max(0, int(round(bx / sx)))
        ry0 = max(0, int(round(by / sy)))
        rx1 = min(ww, max(rx0 + 1, int(round((bx + bw) / sx))))
        ry1 = min(wh, max(ry0 + 1, int(round((by + bh) / sy))))
        rect_mask[ry0:ry1, rx0:rx1] = 255
        kps, descs = detector.detectAndCompute(work_gray, rect_mask)

    if descs is None or len(kps) < 4:
        kps, descs = detector.detectAndCompute(work_gray, None)

    scaled_kps = _rescale_keypoints(kps, sx, sy) if kps else ()

    bx, by, bw, bh = query.bbox
    bbox_corners = np.array(
        [
            [bx, by],
            [bx + bw, by],
            [bx + bw, by + bh],
            [bx, by + bh],
        ],
        dtype=np.float32,
    )

    return QueryLocalFeatures(
        descriptor_name=desc_name,
        keypoints=scaled_kps,
        descriptors=descs,
        bbox_corners=bbox_corners,
        image_shape=(h, w),
    )


def _has_2d_spatial_spread(pts: np.ndarray, min_minor_std: float) -> bool:
    """Проверяет, что точки инлайеров образуют двумерное облако, а не вырождены в линию/точку."""
    if len(pts) < 6:
        return False
    centered = pts.astype(np.float64) - np.mean(pts, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(len(pts))
    eigvals = np.linalg.eigvalsh(cov)
    minor_std = float(np.sqrt(max(float(eigvals[0]), 0.0)))
    major_std = float(np.sqrt(max(float(eigvals[1]), 0.0)))
    if minor_std < min_minor_std:
        return False
    if major_std / max(minor_std, 1e-6) > 22.0:
        return False
    return True


def _check_quad_projection(
    quad_corners: np.ndarray,
    h_mat: np.ndarray,
    gallery_shape: tuple[int, int],
) -> tuple[bool, np.ndarray | None, tuple[int, int, int, int] | None]:
    """Проверяет выпуклость, положительную ориентацию и масштаб проекции четырёхугольника."""
    proj = cv2.perspectiveTransform(quad_corners.reshape(4, 1, 2), h_mat).reshape(4, 2)
    if not np.all(np.isfinite(proj)):
        return False, None, None

    edge_lengths: list[float] = []
    for i in range(4):
        p0 = proj[i]
        p1 = proj[(i + 1) % 4]
        p2 = proj[(i + 2) % 4]
        e1 = p1 - p0
        e2 = p2 - p1
        cross = float(e1[0] * e2[1] - e1[1] * e2[0])
        if cross <= 1.0:
            return False, None, None
        edge_lengths.append(float(np.hypot(e1[0], e1[1])))

    min_edge = min(edge_lengths)
    max_edge = max(edge_lengths)
    if min_edge < 8.0 or (max_edge / max(min_edge, 1e-6)) > 11.0:
        return False, None, None

    x_coords = proj[:, 0]
    y_coords = proj[:, 1]
    poly_area = 0.5 * abs(
        float(np.dot(x_coords, np.roll(y_coords, -1)) - np.dot(y_coords, np.roll(x_coords, -1)))
    )

    gh, gw = gallery_shape
    gallery_area = float(gh * gw)
    if poly_area < 0.002 * gallery_area or poly_area > 4.5 * gallery_area:
        return False, None, None

    lx0 = max(0, int(np.floor(float(x_coords.min()))))
    ly0 = max(0, int(np.floor(float(y_coords.min()))))
    lx1 = min(gw, int(np.ceil(float(x_coords.max()))))
    ly1 = min(gh, int(np.ceil(float(y_coords.max()))))
    lw = lx1 - lx0
    lh = ly1 - ly0

    if lw < 14 or lh < 14:
        return False, None, None

    clipped_area = float(lw * lh)
    if clipped_area < 0.20 * min(poly_area, gallery_area):
        return False, None, None

    return True, proj.astype(np.float32), (int(lx0), int(ly0), int(lw), int(lh))


def _validate_homography_projection(
    homography: np.ndarray | None,
    num_inliers: int,
    bbox_corners: np.ndarray,
    query_shape: tuple[int, int],
    gallery_shape: tuple[int, int],
    inlier_src_pts: np.ndarray | None = None,
    inlier_dst_pts: np.ndarray | None = None,
) -> tuple[bool, np.ndarray | None, np.ndarray | None, tuple[int, int, int, int] | None]:
    """Проверяет геометрическую адекватность гомографии, 2D-разброс инлайеров и проекцию рамки."""
    if homography is None or homography.shape != (3, 3) or num_inliers < 7:
        return False, None, None, None

    if not np.all(np.isfinite(homography)) or abs(float(homography[2, 2])) < 1e-9:
        return False, None, None, None

    qh, qw = query_shape
    gh, gw = gallery_shape

    if inlier_src_pts is not None and inlier_dst_pts is not None:
        min_q_std = max(3.0, 0.006 * float(min(qh, qw)))
        min_g_std = max(3.0, 0.006 * float(min(gh, gw)))
        if not _has_2d_spatial_spread(inlier_src_pts, min_q_std):
            return False, None, None, None
        if not _has_2d_spatial_spread(inlier_dst_pts, min_g_std):
            return False, None, None, None

    h_mat = (homography / float(homography[2, 2])).astype(np.float64)

    det_linear = float(h_mat[0, 0] * h_mat[1, 1] - h_mat[0, 1] * h_mat[1, 0])
    if det_linear <= 1e-5:
        return False, None, None, None

    ok, proj, loc_bbox = _check_quad_projection(bbox_corners, h_mat, gallery_shape)
    if ok:
        return True, h_mat, proj, loc_bbox

    # Если широкий bbox эталона (небо/земля в архитектурных сценах) вышел за линию горизонта H,
    # проверяем проекцию локальной области инлайеров с отступом внутри bbox эталона
    if inlier_src_pts is not None and len(inlier_src_pts) >= 7:
        bx0, by0 = float(bbox_corners[0, 0]), float(bbox_corners[0, 1])
        bx1, by1 = float(bbox_corners[2, 0]), float(bbox_corners[2, 1])
        ix0, iy0 = float(inlier_src_pts[:, 0].min()), float(inlier_src_pts[:, 1].min())
        ix1, iy1 = float(inlier_src_pts[:, 0].max()), float(inlier_src_pts[:, 1].max())
        pad_x = max(12.0, 0.22 * (ix1 - ix0))
        pad_y = max(12.0, 0.22 * (iy1 - iy0))
        qx0 = max(bx0, ix0 - pad_x)
        qy0 = max(by0, iy0 - pad_y)
        qx1 = min(bx1, ix1 + pad_x)
        qy1 = min(by1, iy1 + pad_y)
        if (qx1 - qx0) >= 16.0 and (qy1 - qy0) >= 16.0:
            sub_quad = np.array(
                [[qx0, qy0], [qx1, qy0], [qx1, qy1], [qx0, qy1]],
                dtype=np.float32,
            )
            ok_sub, proj_sub, loc_sub = _check_quad_projection(sub_quad, h_mat, gallery_shape)
            if ok_sub:
                return True, h_mat, proj_sub, loc_sub

    return False, None, None, None


def _compute_local_score(
    num_inliers: int,
    num_good_matches: int,
    homography_valid: bool,
) -> float:
    """Вычисляет нормированную оценку S_loc ∈ [0.0, 1.0]."""
    if not homography_valid or num_good_matches <= 0 or num_inliers < 7:
        return 0.0

    inlier_ratio = float(num_inliers) / float(max(num_good_matches, 1))
    inlier_conf = 1.0 - float(np.exp(-max(0.0, float(num_inliers) - 3.0) / 14.0))
    ratio_conf = float(np.clip(inlier_ratio / 0.55, 0.0, 1.0))
    score = 0.75 * inlier_conf + 0.25 * ratio_conf
    return float(np.clip(score, 0.0, 1.0))


def match_local_features(
    query_features: QueryLocalFeatures,
    gallery_rgb: np.ndarray,
    ratio_thresh: float = 0.75,
    random_state: int = 42,
    keep_inlier_points: bool = False,
) -> LocalBranchOutput:
    """Сопоставляет эталон с кадром галереи по локальным дескрипторам и проверяет гомографию."""
    desc_q = query_features.descriptors
    if desc_q is None or len(query_features.keypoints) < 4 or len(desc_q) < 4:
        return LocalBranchOutput(
            s_loc=0.0,
            num_inliers=0,
            num_good_matches=0,
            homography_valid=False,
            homography_matrix=None,
            projected_corners=None,
            localized_bbox=None,
        )

    detector, norm_type = _create_detector_and_norm(query_features.descriptor_name)
    gh, gw = gallery_rgb.shape[:2]
    work_gray, _, sx, sy = _prepare_clahe_gray_scaled(gallery_rgb, mask=None)
    kps_g_raw, desc_g = detector.detectAndCompute(work_gray, None)

    if desc_g is None or not kps_g_raw or len(desc_g) < 2:
        return LocalBranchOutput(
            s_loc=0.0,
            num_inliers=0,
            num_good_matches=0,
            homography_valid=False,
            homography_matrix=None,
            projected_corners=None,
            localized_bbox=None,
        )

    kps_g = _rescale_keypoints(kps_g_raw, sx, sy)
    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    knn_matches = matcher.knnMatch(desc_q, desc_g, k=2)

    good_matches: list[cv2.DMatch] = []
    for pair in knn_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

    num_good = len(good_matches)
    if num_good < 4:
        return LocalBranchOutput(
            s_loc=0.0,
            num_inliers=0,
            num_good_matches=num_good,
            homography_valid=False,
            homography_matrix=None,
            projected_corners=None,
            localized_bbox=None,
        )

    src_pts = np.float32([query_features.keypoints[m.queryIdx].pt for m in good_matches])
    dst_pts = np.float32([kps_g[m.trainIdx].pt for m in good_matches])

    # Требуем минимум 4 геометрически различных точки в каждом кадре
    uniq_src = np.unique(np.round(src_pts, 1), axis=0)
    uniq_dst = np.unique(np.round(dst_pts, 1), axis=0)
    if len(uniq_src) < 4 or len(uniq_dst) < 4:
        return LocalBranchOutput(
            s_loc=0.0,
            num_inliers=0,
            num_good_matches=num_good,
            homography_valid=False,
            homography_matrix=None,
            projected_corners=None,
            localized_bbox=None,
        )

    reproj_thresh = float(np.clip(0.008 * float(max(gh, gw)), 3.5, 8.0))
    h_mat: np.ndarray | None = None
    inlier_mask: np.ndarray | None = None

    usac_method = getattr(cv2, "USAC_MAGSAC", None)
    if usac_method is not None:
        try:
            cv2.setRNGSeed(int(random_state))
            h_mat, inlier_mask = cv2.findHomography(
                src_pts.reshape(-1, 1, 2),
                dst_pts.reshape(-1, 1, 2),
                method=usac_method,
                ransacReprojThreshold=reproj_thresh,
                maxIters=2000,
                confidence=0.995,
            )
        except cv2.error:
            h_mat, inlier_mask = None, None

    if h_mat is None or inlier_mask is None:
        try:
            cv2.setRNGSeed(int(random_state))
            h_mat, inlier_mask = cv2.findHomography(
                src_pts.reshape(-1, 1, 2),
                dst_pts.reshape(-1, 1, 2),
                method=cv2.RANSAC,
                ransacReprojThreshold=reproj_thresh,
                maxIters=2000,
                confidence=0.995,
            )
        except cv2.error:
            h_mat, inlier_mask = None, None

    if inlier_mask is not None:
        mask_bool = inlier_mask.ravel().astype(bool)
        num_inliers = int(np.count_nonzero(mask_bool))
    else:
        mask_bool = np.zeros(num_good, dtype=bool)
        num_inliers = 0

    inlier_src = src_pts[mask_bool] if num_inliers > 0 else None
    inlier_dst = dst_pts[mask_bool] if num_inliers > 0 else None

    is_valid, valid_h, proj_corners, loc_bbox = _validate_homography_projection(
        homography=h_mat,
        num_inliers=num_inliers,
        bbox_corners=query_features.bbox_corners,
        query_shape=query_features.image_shape,
        gallery_shape=(gh, gw),
        inlier_src_pts=inlier_src,
        inlier_dst_pts=inlier_dst,
    )

    s_loc = _compute_local_score(
        num_inliers=num_inliers,
        num_good_matches=num_good,
        homography_valid=is_valid,
    )

    inl_q: np.ndarray | None = inlier_src if keep_inlier_points else None
    inl_g: np.ndarray | None = inlier_dst if keep_inlier_points else None

    return LocalBranchOutput(
        s_loc=s_loc,
        num_inliers=num_inliers,
        num_good_matches=num_good,
        homography_valid=is_valid,
        homography_matrix=valid_h,
        projected_corners=proj_corners,
        localized_bbox=loc_bbox,
        inlier_query_pts=inl_q,
        inlier_gallery_pts=inl_g,
    )
