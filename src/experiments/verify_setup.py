"""Проверка целостности ONNX-моделей и подготовленных тестовых датасетов.

Использование:
    ..\\..\\venv\\Scripts\\python.exe -m src.experiments.verify_setup
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.experiments.setup_models import MODELS_DIR, load_models_config, verify_model_cpu

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def read_image_cyrillic_safe(path: Path) -> np.ndarray:
    """Читает изображение через np.fromfile + cv2.imdecode (поддержка кириллицы в Windows)."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError(f"Не удалось декодировать изображение: {path}")
    return img


def verify_models() -> None:
    cfg = load_models_config()
    for key, m_cfg in cfg["models"].items():
        path = MODELS_DIR / m_cfg["local_filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Отсутствует файл ONNX-модели: {path}")
        verify_model_cpu(key, m_cfg, path, n_runs=5)


def verify_dataset(dataset_dir: Path, expect_empty: bool = False, allow_zero_tasks: bool = False) -> None:
    gt_path = dataset_dir / "ground_truth.json"
    if not gt_path.is_file():
        raise FileNotFoundError(f"Отсутствует манифест разметки: {gt_path}")

    manifest = json.loads(gt_path.read_text(encoding="utf-8"))
    tasks = manifest.get("tasks", [])
    if not allow_zero_tasks and not tasks:
        raise ValueError(f"В манифесте {gt_path} нет ни одной задачи.")

    checked_images: set[Path] = set()
    for task in tasks:
        q_path = dataset_dir / task["query"]
        if not q_path.is_file():
            raise FileNotFoundError(f"Отсутствует эталон: {q_path}")
        if q_path not in checked_images:
            read_image_cyrillic_safe(q_path)
            checked_images.add(q_path)

        g_dir = dataset_dir / task["gallery_dir"]
        if not g_dir.is_dir():
            raise FileNotFoundError(f"Отсутствует папка галереи: {g_dir}")

        rel_list = task.get("relevant", [])
        if expect_empty and len(rel_list) != 0:
            raise ValueError(f"Для empty_gallery ожидалось 0 релевантных, получено {len(rel_list)}")
        if not expect_empty and len(rel_list) == 0:
            raise ValueError(f"Задача {task['task_id']} не имеет релевантных изображений.")

        for rel in rel_list:
            r_path = dataset_dir / rel
            if not r_path.is_file():
                raise FileNotFoundError(f"Отсутствует релевантный файл: {r_path}")
            if r_path not in checked_images:
                read_image_cyrillic_safe(r_path)
                checked_images.add(r_path)

    # Проверяем также все файлы в gallery/ на корректность декодирования
    gallery_dir = dataset_dir / "gallery"
    gallery_count = 0
    if gallery_dir.is_dir():
        for img_path in sorted(gallery_dir.iterdir()):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
                gallery_count += 1
                if img_path not in checked_images:
                    read_image_cyrillic_safe(img_path)
                    checked_images.add(img_path)

    print(
        f"[OK] {dataset_dir.relative_to(PROJECT_ROOT)}: "
        f"tasks={len(tasks)}, gallery={gallery_count}, verified_images={len(checked_images)}"
    )


def main() -> None:
    print("=== 1. Проверка ONNX-моделей ===")
    verify_models()

    print("\n=== 2. Проверка тестовых датасетов ===")
    verify_dataset(DATA_DIR / "benchmark" / "sop", expect_empty=False)
    verify_dataset(DATA_DIR / "benchmark" / "coil100", expect_empty=False)
    verify_dataset(DATA_DIR / "empty_gallery", expect_empty=True)
    verify_dataset(DATA_DIR / "custom", expect_empty=False, allow_zero_tasks=True)

    print("\nВсе проверки моделей и датасетов успешно пройдены!")


if __name__ == "__main__":
    main()
