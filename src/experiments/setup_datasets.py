"""Подготовка компактных воспроизводимых тестовых наборов данных.

Создаёт:
1. data/benchmark/sop/     — подвыборка Stanford Online Products (10 категорий, 20 задач).
2. data/benchmark/coil100/ — подвыборка COIL-100 (15 3D-объектов, 10 ракурсов на объект).
3. data/empty_gallery/     — стресс-тест «пустой» галереи (10 запросов, 0 релевантных).

Использование:
    ..\\..\\venv\\Scripts\\python.exe -m src.experiments.setup_datasets
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import shutil
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
BENCHMARK_DIR = DATA_DIR / "benchmark"
SOP_DIR = BENCHMARK_DIR / "sop"
COIL_DIR = BENCHMARK_DIR / "coil100"
EMPTY_DIR = DATA_DIR / "empty_gallery"

SOP_CATEGORY_OFFSETS = [0, 5000, 15000, 20000, 25000, 30000, 40000, 45000, 50000, 55000]
COIL_ANGLES_QUERY = 0
COIL_ANGLES_GALLERY = [15, 30, 45, 60, 90, 180, 270, 315, 345]


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text.strip().lower()).strip("_")


def _download_file(url: str, dst: Path, timeout: int = 30) -> Path:
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    tmp.write_bytes(resp.content)
    tmp.replace(dst)
    return dst


def _download_batch(tasks: list[tuple[str, Path]], max_workers: int = 8) -> None:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_file, url, dst) for url, dst in tasks]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()


def build_sop_benchmark(force: bool = False) -> dict[str, Any]:
    """Скачивает компактную подвыборку Stanford Online Products (10 категорий, 20 задач)."""
    gt_path = SOP_DIR / "ground_truth.json"
    if gt_path.is_file() and not force:
        print(f"[OK] Бенчмарк SOP уже подготовлен: {gt_path}")
        return json.loads(gt_path.read_text(encoding="utf-8"))

    if force and SOP_DIR.exists():
        shutil.rmtree(SOP_DIR)

    queries_dir = SOP_DIR / "queries"
    gallery_dir = SOP_DIR / "gallery"
    queries_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir.mkdir(parents=True, exist_ok=True)

    print("[DL] Запрос метаданных Stanford Online Products (10 категорий)...")
    download_jobs: list[tuple[str, Path]] = []
    manifest_tasks: list[dict[str, Any]] = []
    extra_distractors: list[str] = []

    for offset in SOP_CATEGORY_OFFSETS:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=nyris/stanford-online-products-v1&config=default&split=test&offset={offset}&length=100"
        )
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        rows = [entry["row"] for entry in resp.json()["rows"]]

        by_item: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
        for row in rows:
            img_url = row["image"]["src"]
            by_item[(row["category"], str(row["item_id"]))].append(img_url)

        # Берём самую частую категорию в окне
        cat_counts = collections.Counter(cat for cat, _ in by_item.keys())
        main_cat = cat_counts.most_common(1)[0][0]
        cat_slug = _slug(main_cat)

        eligible = sorted(
            [(item_id, urls) for (cat, item_id), urls in by_item.items() if cat == main_cat and len(urls) >= 5],
            key=lambda x: x[0],
        )
        distractor_candidates = sorted(
            [(item_id, urls) for (cat, item_id), urls in by_item.items() if cat == main_cat and len(urls) >= 2],
            key=lambda x: x[0],
        )

        # 2 целевых объекта на категорию (1 query + до 5 релевантных в gallery)
        selected_ids = set()
        for item_id, urls in eligible[:2]:
            selected_ids.add(item_id)
            q_rel = f"queries/{cat_slug}_{item_id}_q.jpg"
            download_jobs.append((urls[0], SOP_DIR / q_rel))

            rel_paths: list[str] = []
            for idx, img_url in enumerate(urls[1:6], start=1):
                g_rel = f"gallery/{cat_slug}_{item_id}_{idx:02d}.jpg"
                download_jobs.append((img_url, SOP_DIR / g_rel))
                rel_paths.append(g_rel)

            manifest_tasks.append(
                {
                    "task_id": f"sop_{cat_slug}_{item_id}",
                    "category": main_cat,
                    "item_id": item_id,
                    "query": q_rel,
                    "gallery_dir": "gallery",
                    "relevant": rel_paths,
                }
            )

        # 3 дополнительных дистрактора из той же категории (сложные дистракторы)
        added_dist = 0
        for item_id, urls in distractor_candidates:
            if item_id in selected_ids:
                continue
            for idx, img_url in enumerate(urls[:2], start=1):
                g_rel = f"gallery/dist_{cat_slug}_{item_id}_{idx:02d}.jpg"
                download_jobs.append((img_url, SOP_DIR / g_rel))
                extra_distractors.append(g_rel)
            added_dist += 1
            if added_dist >= 3:
                break

    print(f"[DL] Скачивание {len(download_jobs)} изображений SOP...")
    _download_batch(download_jobs, max_workers=8)

    manifest = {
        "dataset_name": "stanford_online_products_subset",
        "source": "nyris/stanford-online-products-v1 (Hugging Face, split=test)",
        "description": (
            "Компактная подвыборка Stanford Online Products: 10 категорий реальных товаров, "
            "20 разноракурсных запросов и общая галерея со сложными внутрикатегорийными "
            "и межкатегорийными дистракторами."
        ),
        "num_tasks": len(manifest_tasks),
        "num_gallery_images": len(list(gallery_dir.glob("*.jpg"))),
        "extra_distractors": extra_distractors,
        "tasks": manifest_tasks,
    }
    gt_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[OK] SOP готов: {manifest['num_tasks']} задач, "
        f"{manifest['num_gallery_images']} изображений в галерее."
    )
    return manifest


def build_coil100_benchmark(force: bool = False) -> dict[str, Any]:
    """Скачивает компактную подвыборку COIL-100 (15 объектов, 10 ракурсов на объект)."""
    gt_path = COIL_DIR / "ground_truth.json"
    if gt_path.is_file() and not force:
        print(f"[OK] Бенчмарк COIL-100 уже подготовлен: {gt_path}")
        return json.loads(gt_path.read_text(encoding="utf-8"))

    if force and COIL_DIR.exists():
        shutil.rmtree(COIL_DIR)

    queries_dir = COIL_DIR / "queries"
    gallery_dir = COIL_DIR / "gallery"
    queries_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir.mkdir(parents=True, exist_ok=True)

    print("[DL] Поиск объектов COIL-100 на Hugging Face (Voxel51/COIL-100)...")
    # Собираем по 5 объектов из шардов data_0, data_1, data_2 (= 15 объектов)
    obj_to_shard: dict[str, str] = {}
    for shard in ["data_0", "data_1", "data_2"]:
        api_url = f"https://huggingface.co/api/datasets/Voxel51/COIL-100/tree/main/data/{shard}"
        entries = requests.get(api_url, timeout=30).json()
        shard_objs = sorted(
            {
                entry["path"].split("/")[-1].split("__")[0]
                for entry in entries
                if entry["path"].endswith(".png")
            }
        )
        # Убедимся, что у объекта в этом шарде есть все нужные углы
        existing_files = {entry["path"].split("/")[-1] for entry in entries}
        picked = 0
        for obj in shard_objs:
            if obj in obj_to_shard:
                continue
            needed = [f"{obj}__{COIL_ANGLES_QUERY}.png"] + [
                f"{obj}__{ang}.png" for ang in COIL_ANGLES_GALLERY
            ]
            if all(fn in existing_files for fn in needed):
                obj_to_shard[obj] = shard
                picked += 1
                if picked >= 5:
                    break

    download_jobs: list[tuple[str, Path]] = []
    manifest_tasks: list[dict[str, Any]] = []
    base_raw = "https://huggingface.co/datasets/Voxel51/COIL-100/resolve/main/data"

    for obj, shard in sorted(obj_to_shard.items()):
        q_fn = f"{obj}__{COIL_ANGLES_QUERY}.png"
        q_rel = f"queries/{q_fn}"
        download_jobs.append((f"{base_raw}/{shard}/{q_fn}", COIL_DIR / q_rel))

        rel_paths: list[str] = []
        for ang in COIL_ANGLES_GALLERY:
            g_fn = f"{obj}__{ang}.png"
            g_rel = f"gallery/{g_fn}"
            download_jobs.append((f"{base_raw}/{shard}/{g_fn}", COIL_DIR / g_rel))
            rel_paths.append(g_rel)

        manifest_tasks.append(
            {
                "task_id": f"coil_{obj}",
                "category": obj,
                "object_id": obj,
                "query": q_rel,
                "gallery_dir": "gallery",
                "relevant": rel_paths,
            }
        )

    print(f"[DL] Скачивание {len(download_jobs)} изображений COIL-100...")
    _download_batch(download_jobs, max_workers=8)

    manifest = {
        "dataset_name": "coil100_subset",
        "source": "Voxel51/COIL-100 (Hugging Face)",
        "description": (
            "Компактная подвыборка COIL-100: 15 реальных 3D-объектов, эталон при 0° и "
            "9 ракурсов в галерее (15°, 30°, 45°, 60°, 90°, 180°, 270°, 315°, 345°)."
        ),
        "angles_gallery_deg": COIL_ANGLES_GALLERY,
        "num_tasks": len(manifest_tasks),
        "num_gallery_images": len(list(gallery_dir.glob("*.png"))),
        "tasks": manifest_tasks,
    }
    gt_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[OK] COIL-100 готов: {manifest['num_tasks']} задач, "
        f"{manifest['num_gallery_images']} изображений в галерее."
    )
    return manifest


def build_empty_gallery(
    sop_manifest: dict[str, Any],
    coil_manifest: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Формирует стресс-тест «пустой» галереи (0 релевантных изображений)."""
    gt_path = EMPTY_DIR / "ground_truth.json"
    if gt_path.is_file() and not force:
        print(f"[OK] Стресс-тест empty_gallery уже подготовлен: {gt_path}")
        return json.loads(gt_path.read_text(encoding="utf-8"))

    if force and EMPTY_DIR.exists():
        shutil.rmtree(EMPTY_DIR)

    queries_dir = EMPTY_DIR / "queries"
    gallery_dir = EMPTY_DIR / "gallery"
    queries_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir.mkdir(parents=True, exist_ok=True)

    # Выбираем 5 запросов из SOP (разные категории) и 5 из COIL-100
    sop_queries = [sop_manifest["tasks"][i] for i in [0, 2, 4, 6, 8]]
    coil_queries = coil_manifest["tasks"][:5]

    used_sop_ids = {t["item_id"] for t in sop_queries}
    used_coil_ids = {t["object_id"] for t in coil_queries}

    # Галерея дистракторов: 30 дистракторов из SOP (другие item_id) + 20 из COIL (другие объекты)
    gallery_files: list[str] = []
    sop_dist_added = 0
    for rel_path in sop_manifest["extra_distractors"]:
        src = SOP_DIR / rel_path
        if any(uid in src.name for uid in used_sop_ids):
            continue
        dst_name = f"sop_{src.name}"
        shutil.copy2(src, gallery_dir / dst_name)
        gallery_files.append(f"gallery/{dst_name}")
        sop_dist_added += 1
        if sop_dist_added >= 30:
            break

    coil_dist_added = 0
    for task in coil_manifest["tasks"]:
        if task["object_id"] in used_coil_ids:
            continue
        for rel_path in task["relevant"][:2]:
            src = COIL_DIR / rel_path
            dst_name = f"coil_{src.name}"
            shutil.copy2(src, gallery_dir / dst_name)
            gallery_files.append(f"gallery/{dst_name}")
            coil_dist_added += 1
            if coil_dist_added >= 20:
                break
        if coil_dist_added >= 20:
            break

    tasks: list[dict[str, Any]] = []
    for t in sop_queries:
        src = SOP_DIR / t["query"]
        dst_rel = f"queries/{src.name}"
        shutil.copy2(src, EMPTY_DIR / dst_rel)
        tasks.append(
            {
                "task_id": f"empty_{t['task_id']}",
                "source_benchmark": "sop",
                "category": t["category"],
                "query": dst_rel,
                "gallery_dir": "gallery",
                "relevant": [],
            }
        )

    for t in coil_queries:
        src = COIL_DIR / t["query"]
        dst_rel = f"queries/{src.name}"
        shutil.copy2(src, EMPTY_DIR / dst_rel)
        tasks.append(
            {
                "task_id": f"empty_{t['task_id']}",
                "source_benchmark": "coil100",
                "category": t["category"],
                "query": dst_rel,
                "gallery_dir": "gallery",
                "relevant": [],
            }
        )

    manifest = {
        "dataset_name": "empty_gallery_stress_test",
        "is_empty_gallery": True,
        "description": (
            "Стресс-тест «пустой» галереи: 10 эталонных запросов (5 SOP + 5 COIL-100) "
            "против галереи из 50 посторонних дистракторов без единого релевантного кадра."
        ),
        "num_tasks": len(tasks),
        "num_gallery_images": len(gallery_files),
        "tasks": tasks,
    }
    gt_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[OK] Стресс-тест empty_gallery готов: {manifest['num_tasks']} задач, "
        f"{manifest['num_gallery_images']} дистракторов (0 релевантных)."
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка тестовых датасетов проекта.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Пересоздать и перезагрузить датасеты с нуля.",
    )
    args = parser.parse_args()

    sop = build_sop_benchmark(force=args.force)
    coil = build_coil100_benchmark(force=args.force)
    build_empty_gallery(sop, coil, force=args.force)


if __name__ == "__main__":
    main()
