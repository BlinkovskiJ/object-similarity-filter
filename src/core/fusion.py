"""Объединение оценок локальной и глобальной ветвей в интегральный критерий сходства S ∈ [0; 1]."""

from __future__ import annotations

import numpy as np

VALID_CRITERION_MODES: tuple[str, ...] = ("hybrid", "local", "global")


def compute_integral_score(
    s_loc: float,
    s_glob: float,
    criterion_mode: str = "hybrid",
    alpha: float = 0.5,
    homography_valid: bool = False,
) -> float:
    """Вычисляет интегральную оценку визуального сходства S ∈ [0.0, 1.0].

    Параметры:
        s_loc: нормированная оценка локальной ветви [0.0, 1.0].
        s_glob: нормированная оценка глобальной нейросетевой ветви [0.0, 1.0].
        criterion_mode: режим критерия ("hybrid", "local", "global").
        alpha: вес локальной ветви α ∈ [0.0, 1.0] в гибридном режиме.
        homography_valid: флаг геометрической валидности проекции гомографии.
    """
    loc = float(np.clip(s_loc, 0.0, 1.0))
    glob = float(np.clip(s_glob, 0.0, 1.0))
    mode = criterion_mode.strip().lower()

    if mode == "local":
        return loc
    if mode == "global":
        return glob
    if mode == "hybrid":
        w = float(np.clip(alpha, 0.0, 1.0))
        score = w * loc + (1.0 - w) * glob
        return float(np.clip(score, 0.0, 1.0))

    raise ValueError(
        f"Неизвестный режим критерия '{criterion_mode}'. Допустимые: {VALID_CRITERION_MODES}"
    )
