"""Адаптивная пороговая фильтрация оценок сходства (GMM, Оцу, Max-Gap, ручной порог)
с проверкой бимодальности/разделимости для защиты от ложных срабатываний на пустой галерее."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.mixture import GaussianMixture

VALID_THRESHOLD_METHODS: tuple[str, ...] = ("gmm", "otsu", "max_gap", "manual", "fixed")


@dataclass
class ThresholdResult:
    """Результат вычисления порога отсечения и проверки бимодальности распределения."""

    threshold: float
    method: str
    is_bimodal: bool
    separability_metric: float
    details: dict[str, Any]


def _exact_1d_otsu(scores: np.ndarray) -> dict[str, float]:
    """Точный одномерный метод Оцу по всем серединам соседних уникальных значений."""
    s_sorted = np.sort(scores)
    n = len(s_sorted)
    total_var = float(np.var(s_sorted))
    if n < 2 or total_var <= 1e-12:
        val = float(s_sorted[0]) if n == 1 else 0.5
        return {
            "threshold": float(np.clip(val, 0.0, 1.0)),
            "eta": 0.0,
            "delta_mu": 0.0,
            "mu_0": val,
            "mu_1": val,
            "w_0": 1.0,
            "w_1": 0.0,
            "ashman_d": 0.0,
        }

    diffs = np.diff(s_sorted)
    split_indices = np.flatnonzero(diffs > 1e-9)
    if len(split_indices) == 0:
        val = float(s_sorted[0])
        return {
            "threshold": float(np.clip(val, 0.0, 1.0)),
            "eta": 0.0,
            "delta_mu": 0.0,
            "mu_0": val,
            "mu_1": val,
            "w_0": 1.0,
            "w_1": 0.0,
            "ashman_d": 0.0,
        }

    cumsum = np.cumsum(s_sorted)
    total_sum = float(cumsum[-1])

    best_sigma_b2 = -1.0
    best_idx = int(split_indices[0])

    for idx in split_indices:
        c0 = idx + 1
        c1 = n - c0
        w0 = float(c0) / float(n)
        w1 = float(c1) / float(n)
        mu0 = float(cumsum[idx]) / float(c0)
        mu1 = (total_sum - float(cumsum[idx])) / float(c1)
        sigma_b2 = w0 * w1 * (mu1 - mu0) ** 2
        if sigma_b2 > best_sigma_b2:
            best_sigma_b2 = sigma_b2
            best_idx = int(idx)

    thr = 0.5 * float(s_sorted[best_idx] + s_sorted[best_idx + 1])
    lower = s_sorted[: best_idx + 1]
    upper = s_sorted[best_idx + 1 :]

    w0 = float(len(lower)) / float(n)
    w1 = float(len(upper)) / float(n)
    mu0 = float(np.mean(lower))
    mu1 = float(np.mean(upper))
    var0 = float(np.var(lower)) + 1e-6
    var1 = float(np.var(upper)) + 1e-6
    delta_mu = mu1 - mu0
    eta = float(np.clip(best_sigma_b2 / max(total_var, 1e-12), 0.0, 1.0))
    ashman_d = float(np.sqrt(2.0) * abs(delta_mu) / np.sqrt(var0 + var1))

    return {
        "threshold": float(np.clip(thr, 0.0, 1.0)),
        "eta": eta,
        "delta_mu": delta_mu,
        "mu_0": mu0,
        "mu_1": mu1,
        "w_0": w0,
        "w_1": w1,
        "ashman_d": ashman_d,
        "upper_count": float(len(upper)),
    }


def _evaluate_bimodality(
    scores: np.ndarray,
    threshold: float,
    mu_0: float,
    mu_1: float,
    w_1: float,
    ashman_d: float,
    eta: float,
    delta_bic: float | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Комплексная проверка бимодальности и разделимости кластера релевантных объектов от шума."""
    n = len(scores)
    s_sorted = np.sort(scores)
    s_max = float(s_sorted[-1])
    s_med = float(np.median(s_sorted))
    p90 = float(np.percentile(s_sorted, 90))
    delta_mu = float(mu_1 - mu_0)

    upper = scores[scores >= threshold]
    lower = scores[scores < threshold]
    upper_count = int(len(upper))
    lower_count = int(len(lower))

    # Разрыв в районе порога относительно плотного шумового ядра
    boundary_gap = (
        float(np.min(upper) - np.max(lower))
        if (upper_count > 0 and lower_count > 0)
        else 0.0
    )

    # 1. Должны существовать оба кластера и верхний кластер не может занимать почти всю галерею шума
    has_both_clusters = (upper_count >= 1) and (lower_count >= 1) and (w_1 <= 0.72)

    # 2. Минимальный верхний уровень оценок (защита от внутрикатегорийного и междоменного шума
    # пустой галереи, где при отсутствии локальной верификации S_loc=0 оценки дистракторов ≤ 0.44)
    if upper_count == 1 and n >= 15:
        sufficient_upper_level = (s_max >= 0.50) and ((s_max - p90) >= 0.20)
    else:
        sufficient_upper_level = (s_max >= 0.455) and (mu_1 >= 0.20)

    # 3. Межкластерная разделимость (расстояние Эшмана D, разность средних Δμ, критерий Оцу η, ΔBIC)
    strong_separation = (
        (delta_mu >= 0.14)
        and (ashman_d >= 2.0)
        and (eta >= 0.48)
    )

    if delta_bic is not None:
        # Для GMM дополнительно проверяем информационный критерий Шварца (BIC_1 - BIC_2)
        bic_ok = (delta_bic > 2.0) or (ashman_d >= 3.0 and delta_mu >= 0.18 and boundary_gap >= 0.04)
    else:
        bic_ok = True

    # 4. Защита от плавного одномодального хвоста без выраженного отрыва верхнего кластера от медианы
    tail_elevation = mu_1 - s_med
    not_gradual_noise_tail = (tail_elevation >= 0.14) and (
        boundary_gap >= 0.015 or delta_mu >= 0.18 or ashman_d >= 2.8
    )

    is_bimodal = bool(
        has_both_clusters
        and sufficient_upper_level
        and strong_separation
        and bic_ok
        and not_gradual_noise_tail
    )

    diag = {
        "n_samples": n,
        "mu_0": round(float(mu_0), 4),
        "mu_1": round(float(mu_1), 4),
        "delta_mu": round(delta_mu, 4),
        "w_1": round(float(w_1), 4),
        "ashman_d": round(float(ashman_d), 4),
        "otsu_eta": round(float(eta), 4),
        "s_max": round(s_max, 4),
        "s_median": round(s_med, 4),
        "boundary_gap": round(boundary_gap, 4),
        "upper_count": upper_count,
        "has_both_clusters": has_both_clusters,
        "sufficient_upper_level": sufficient_upper_level,
        "strong_separation": strong_separation,
        "bic_ok": bic_ok,
        "not_gradual_noise_tail": not_gradual_noise_tail,
    }
    if delta_bic is not None:
        diag["delta_bic"] = round(float(delta_bic), 4)

    return is_bimodal, diag


def _threshold_gmm(
    scores: np.ndarray,
    check_bimodality: bool,
    random_state: int,
) -> ThresholdResult:
    """Адаптивный порог на основе 2-компонентной гауссовой смеси (GMM) с проверкой бимодальности."""
    n = len(scores)
    otsu_stats = _exact_1d_otsu(scores)

    if n < 4 or float(np.std(scores)) <= 1e-6:
        is_bim = False if check_bimodality else (n >= 2 and float(np.std(scores)) > 1e-6)
        return ThresholdResult(
            threshold=otsu_stats["threshold"],
            method="gmm",
            is_bimodal=is_bim,
            separability_metric=0.0,
            details={"reason": "insufficient_samples_or_zero_variance", "n_samples": n},
        )

    x = scores.reshape(-1, 1).astype(np.float64)
    gmm1 = GaussianMixture(
        n_components=1,
        covariance_type="full",
        reg_covar=1e-5,
        random_state=random_state,
    )
    gmm2 = GaussianMixture(
        n_components=2,
        covariance_type="full",
        reg_covar=1e-5,
        n_init=3,
        random_state=random_state,
    )
    gmm1.fit(x)
    gmm2.fit(x)

    bic_1 = float(gmm1.bic(x))
    bic_2 = float(gmm2.bic(x))
    delta_bic = bic_1 - bic_2

    means = gmm2.means_.ravel()
    variances = gmm2.covariances_.ravel()
    weights = gmm2.weights_.ravel()

    low_idx = int(np.argmin(means))
    high_idx = 1 - low_idx

    mu_0 = float(means[low_idx])
    mu_1 = float(means[high_idx])
    var_0 = max(float(variances[low_idx]), 1e-6)
    var_1 = max(float(variances[high_idx]), 1e-6)
    w_0 = float(weights[low_idx])
    w_1 = float(weights[high_idx])

    delta_mu = mu_1 - mu_0
    ashman_d = float(np.sqrt(2.0) * abs(delta_mu) / np.sqrt(var_0 + var_1))

    # Находим точку пересечения апостериорных вероятностей P(z=high | s) = 0.5 на отрезке [mu_0, mu_1]
    if delta_mu <= 1e-5:
        thr = float(np.clip(mu_1, 0.0, 1.0))
    else:
        grid = np.linspace(mu_0, mu_1, 1000, dtype=np.float64)
        post_high = gmm2.predict_proba(grid.reshape(-1, 1))[:, high_idx]
        crossings = np.flatnonzero(post_high >= 0.5)
        if len(crossings) > 0 and crossings[0] > 0:
            c_idx = int(crossings[0])
            p_prev = float(post_high[c_idx - 1])
            p_curr = float(post_high[c_idx])
            frac = (0.5 - p_prev) / max(p_curr - p_prev, 1e-9)
            thr = float(grid[c_idx - 1] + frac * (grid[c_idx] - grid[c_idx - 1]))
        elif len(crossings) > 0 and crossings[0] == 0:
            # Верхняя компонента слишком широкая и накрывает нижнюю -> используем порог Оцу внутри [mu_0, mu_1]
            thr = float(np.clip(otsu_stats["threshold"], mu_0, mu_1))
        else:
            thr = float(np.clip(otsu_stats["threshold"], mu_0, mu_1))

        # Сдвигаем порог в середину фактического зазора между ближайшими точками вокруг thr
        below = scores[scores < thr]
        above = scores[scores >= thr]
        if len(below) > 0 and len(above) > 0:
            thr = 0.5 * float(np.max(below) + np.min(above))

    thr = float(np.clip(thr, 0.0, 1.0))

    if check_bimodality:
        is_bimodal, diag = _evaluate_bimodality(
            scores=scores,
            threshold=thr,
            mu_0=mu_0,
            mu_1=mu_1,
            w_1=w_1,
            ashman_d=ashman_d,
            eta=otsu_stats["eta"],
            delta_bic=delta_bic,
        )
    else:
        is_bimodal = True
        diag = {
            "n_samples": n,
            "mu_0": round(mu_0, 4),
            "mu_1": round(mu_1, 4),
            "delta_mu": round(delta_mu, 4),
            "w_0": round(w_0, 4),
            "w_1": round(w_1, 4),
            "ashman_d": round(ashman_d, 4),
            "delta_bic": round(delta_bic, 4),
            "otsu_eta": round(otsu_stats["eta"], 4),
            "check_bimodality": False,
        }

    diag["bic_1"] = round(bic_1, 4)
    diag["bic_2"] = round(bic_2, 4)

    return ThresholdResult(
        threshold=thr,
        method="gmm",
        is_bimodal=is_bimodal,
        separability_metric=round(ashman_d, 4),
        details=diag,
    )


def _threshold_otsu(scores: np.ndarray, check_bimodality: bool) -> ThresholdResult:
    """Одномерный метод Оцу с опциональной проверкой разделимости и бимодальности."""
    n = len(scores)
    stats = _exact_1d_otsu(scores)
    thr = stats["threshold"]
    eta = stats["eta"]

    if n < 2 or float(np.std(scores)) <= 1e-6:
        return ThresholdResult(
            threshold=thr,
            method="otsu",
            is_bimodal=False if check_bimodality else False,
            separability_metric=0.0,
            details={"reason": "insufficient_samples_or_zero_variance", "n_samples": n},
        )

    if check_bimodality:
        is_bimodal, diag = _evaluate_bimodality(
            scores=scores,
            threshold=thr,
            mu_0=stats["mu_0"],
            mu_1=stats["mu_1"],
            w_1=stats["w_1"],
            ashman_d=stats["ashman_d"],
            eta=eta,
            delta_bic=None,
        )
    else:
        is_bimodal = True
        diag = {
            "n_samples": n,
            "mu_0": round(stats["mu_0"], 4),
            "mu_1": round(stats["mu_1"], 4),
            "delta_mu": round(stats["delta_mu"], 4),
            "w_1": round(stats["w_1"], 4),
            "otsu_eta": round(eta, 4),
            "ashman_d": round(stats["ashman_d"], 4),
            "check_bimodality": False,
        }

    return ThresholdResult(
        threshold=thr,
        method="otsu",
        is_bimodal=is_bimodal,
        separability_metric=round(eta, 4),
        details=diag,
    )


def _threshold_max_gap(scores: np.ndarray, check_bimodality: bool) -> ThresholdResult:
    """Метод максимального разрыва (Max-Gap) в ранжированном ряду оценок."""
    n = len(scores)
    if n == 0:
        return ThresholdResult(
            threshold=0.5,
            method="max_gap",
            is_bimodal=False,
            separability_metric=0.0,
            details={"n_samples": 0, "max_gap": 0.0},
        )
    if n == 1:
        val = float(np.clip(scores[0], 0.0, 1.0))
        return ThresholdResult(
            threshold=val,
            method="max_gap",
            is_bimodal=not check_bimodality,
            separability_metric=0.0,
            details={"n_samples": 1, "max_gap": 0.0},
        )

    s_sorted = np.sort(scores)
    diffs = np.diff(s_sorted)
    best_idx = int(np.argmax(diffs))
    max_gap = float(diffs[best_idx])
    thr = float(np.clip(0.5 * (s_sorted[best_idx] + s_sorted[best_idx + 1]), 0.0, 1.0))

    if check_bimodality:
        otsu_stats = _exact_1d_otsu(scores)
        lower = s_sorted[: best_idx + 1]
        upper = s_sorted[best_idx + 1 :]
        mu_0 = float(np.mean(lower))
        mu_1 = float(np.mean(upper))
        var_0 = float(np.var(lower)) + 1e-6
        var_1 = float(np.var(upper)) + 1e-6
        ashman_d = float(np.sqrt(2.0) * abs(mu_1 - mu_0) / np.sqrt(var_0 + var_1))
        w_1 = float(len(upper)) / float(n)
        is_bimodal, diag = _evaluate_bimodality(
            scores=scores,
            threshold=thr,
            mu_0=mu_0,
            mu_1=mu_1,
            w_1=w_1,
            ashman_d=ashman_d,
            eta=otsu_stats["eta"],
            delta_bic=None,
        )
        diag["max_gap"] = round(max_gap, 4)
    else:
        is_bimodal = max_gap > 1e-7
        diag = {
            "n_samples": n,
            "max_gap": round(max_gap, 4),
            "upper_count": int(n - (best_idx + 1)),
            "check_bimodality": False,
        }

    return ThresholdResult(
        threshold=thr,
        method="max_gap",
        is_bimodal=is_bimodal,
        separability_metric=round(max_gap, 4),
        details=diag,
    )


def compute_threshold(
    scores: Sequence[float] | np.ndarray,
    method: str = "gmm",
    manual_threshold: float = 0.5,
    check_bimodality: bool = True,
    random_state: int = 42,
) -> ThresholdResult:
    """Вычисляет порог фильтрации галереи по массиву интегральных оценок S ∈ [0; 1]."""
    m = method.strip().lower()
    if m not in VALID_THRESHOLD_METHODS:
        raise ValueError(
            f"Неизвестный метод порога '{method}'. Допустимые: {VALID_THRESHOLD_METHODS}"
        )

    arr = np.asarray(scores, dtype=np.float64).ravel()
    arr = np.clip(arr, 0.0, 1.0)

    if m in ("manual", "fixed"):
        thr = float(np.clip(manual_threshold, 0.0, 1.0))
        return ThresholdResult(
            threshold=thr,
            method=m,
            is_bimodal=True,
            separability_metric=1.0,
            details={
                "n_samples": int(len(arr)),
                "manual_threshold": round(thr, 4),
            },
        )

    if len(arr) == 0:
        return ThresholdResult(
            threshold=float(np.clip(manual_threshold, 0.0, 1.0)),
            method=m,
            is_bimodal=False,
            separability_metric=0.0,
            details={"n_samples": 0, "reason": "empty_scores"},
        )

    if m == "gmm":
        return _threshold_gmm(arr, check_bimodality=check_bimodality, random_state=random_state)
    if m == "otsu":
        return _threshold_otsu(arr, check_bimodality=check_bimodality)
    return _threshold_max_gap(arr, check_bimodality=check_bimodality)
