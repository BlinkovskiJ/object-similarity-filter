"""Комплексные тесты вычислительного ядра гибридного критерия визуального сходства (src/core/)."""

from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

import src.core as core_pkg
from src.core.fusion import compute_integral_score
from src.core.global_branch import compute_global_similarity, extract_embedding, extract_query_embedding
from src.core.local_branch import extract_query_local_features, match_local_features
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CORE_DIR = PROJECT_ROOT / "src" / "core"


def _save_rgb_cyrillic(path: Path, image_rgb: np.ndarray) -> None:
    """Сохраняет RGB-массив по кириллическому пути через cv2.imencode + tofile."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(path.suffix or ".png", bgr)
    if not ok:
        raise RuntimeError(f"Не удалось закодировать изображение: {path}")
    encoded.tofile(str(path))


class TestCoreArchitectureAndContract(unittest.TestCase):
    """Проверка архитектурной чистоты слоёв и строгого соблюдения публичного контракта."""

    def test_no_forbidden_imports_or_cv2_imread_in_core(self) -> None:
        py_files = sorted(CORE_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 7)

        for py_path in py_files:
            source = py_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_path))

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        self.assertNotIn(
                            root_mod,
                            {"tkinter", "docx"},
                            f"Запрещённый импорт {alias.name} в {py_path.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_mod = node.module.split(".")[0]
                    self.assertNotIn(
                        root_mod,
                        {"tkinter", "docx"},
                        f"Запрещённый импорт {node.module} в {py_path.name}",
                    )
                elif isinstance(node, ast.Attribute):
                    self.assertNotIn(
                        node.attr,
                        {"imread", "imwrite"},
                        f"Запрещённый вызов cv2.{node.attr} в {py_path.name}",
                    )

    def test_public_contract_exports_and_dataclass_fields(self) -> None:
        self.assertEqual(
            SUPPORTED_EXTENSIONS,
            (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"),
        )

        expected_exports = [
            "SUPPORTED_EXTENSIONS",
            "list_gallery_images",
            "load_image_rgb",
            "PipelineConfig",
            "QueryPrepared",
            "FrameResult",
            "ThresholdResult",
            "GalleryAnalysisResult",
            "SimilarityPipeline",
            "prepare_query",
            "recompute_scores_and_threshold",
            "render_match_visualization",
        ]
        for sym in expected_exports:
            self.assertTrue(hasattr(core_pkg, sym), f"В src.core отсутствует экспорт {sym}")

        self.assertEqual(
            [f.name for f in dataclasses.fields(PipelineConfig)],
            [
                "descriptor",
                "criterion_mode",
                "alpha",
                "threshold_method",
                "manual_threshold",
                "check_bimodality",
                "onnx_model_name",
                "random_state",
            ],
        )
        self.assertEqual(
            [f.name for f in dataclasses.fields(QueryPrepared)],
            ["image_path", "image_rgb", "mask", "bbox", "roi_mode", "masked_preview_rgb"],
        )
        self.assertEqual(
            [f.name for f in dataclasses.fields(FrameResult)],
            [
                "image_path",
                "filename",
                "score",
                "s_loc",
                "s_glob",
                "num_inliers",
                "num_good_matches",
                "homography_valid",
                "homography_matrix",
                "projected_corners",
                "localized_bbox",
                "elapsed_ms",
                "is_relevant",
            ],
        )
        self.assertEqual(
            [f.name for f in dataclasses.fields(ThresholdResult)],
            ["threshold", "method", "is_bimodal", "separability_metric", "details"],
        )
        self.assertEqual(
            [f.name for f in dataclasses.fields(GalleryAnalysisResult)],
            ["query", "config", "items", "threshold_result", "total_elapsed_sec", "mean_frame_ms"],
        )


class TestPreprocessingAndROI(unittest.TestCase):
    """Проверка кириллической загрузки, CLAHE и выделения объекта (авто и ручной ROI)."""

    def setUp(self) -> None:
        self.sample_query = DATA_DIR / "custom" / "queries" / "south_bank_london_eye_q.jpg"

    def test_cyrillic_paths_and_gallery_listing(self) -> None:
        orig_rgb = load_image_rgb(self.sample_query)
        self.assertEqual(orig_rgb.ndim, 3)
        self.assertEqual(orig_rgb.shape[2], 3)
        self.assertEqual(orig_rgb.dtype, np.uint8)

        with tempfile.TemporaryDirectory(prefix="тест_кириллица_") as tmp_str:
            cyr_dir = Path(tmp_str) / "галерея_объектов"
            cyr_dir.mkdir(parents=True, exist_ok=True)
            img_path = cyr_dir / "образец_кадра_01.png"
            _save_rgb_cyrillic(img_path, orig_rgb)
            (cyr_dir / ".gitkeep").write_text("", encoding="utf-8")

            loaded_rgb = load_image_rgb(img_path)
            loaded_bgr = load_image_bgr(img_path)
            self.assertEqual(loaded_rgb.shape, orig_rgb.shape)
            np.testing.assert_array_equal(loaded_rgb[:, :, 0], loaded_bgr[:, :, 2])

            listed = list_gallery_images(cyr_dir)
            self.assertEqual(listed, [img_path])

    def test_clahe_rgb_and_gray(self) -> None:
        rgb = load_image_rgb(self.sample_query)
        eq_rgb = apply_clahe(rgb)
        self.assertEqual(eq_rgb.shape, rgb.shape)
        self.assertEqual(eq_rgb.dtype, np.uint8)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        eq_gray = apply_clahe(gray)
        self.assertEqual(eq_gray.shape, gray.shape)
        self.assertEqual(eq_gray.dtype, np.uint8)

    def test_prepare_query_auto_and_manual_roi(self) -> None:
        q_auto = prepare_query(self.sample_query, roi=None)
        h, w = q_auto.image_rgb.shape[:2]
        self.assertEqual(q_auto.roi_mode, "auto")
        self.assertEqual(q_auto.mask.shape, (h, w))
        self.assertEqual(q_auto.mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(q_auto.mask)).issubset({0, 255}))
        self.assertGreaterEqual(float(np.count_nonzero(q_auto.mask)) / float(h * w), 0.03)
        self.assertEqual(q_auto.masked_preview_rgb.shape, q_auto.image_rgb.shape)

        # Ручной ROI внутри кадра
        roi_box = (w // 5, h // 5, w // 2, h // 2)
        q_manual = prepare_query(self.sample_query, roi=roi_box)
        self.assertEqual(q_manual.roi_mode, "manual")
        bx, by, bw, bh = q_manual.bbox
        self.assertGreaterEqual(bx, roi_box[0])
        self.assertGreaterEqual(by, roi_box[1])
        self.assertLessEqual(bx + bw, roi_box[0] + roi_box[2])
        self.assertLessEqual(by + bh, roi_box[1] + roi_box[3])

        # Ручной ROI на весь кадр (проверка фоллбэка на прямоугольную маску)
        q_full = prepare_query(self.sample_query, roi=(-20, -20, w + 50, h + 50))
        self.assertEqual(q_full.roi_mode, "manual")
        self.assertEqual(q_full.bbox, (0, 0, w, h))
        self.assertEqual(int(np.count_nonzero(q_full.mask)), h * w)


class TestBranchesFusionAndThresholding(unittest.TestCase):
    """Модульная проверка локальной ветви, глобальной ветви ONNX, слияния и 4 методов порога."""

    def test_local_branch_sift_and_akaze(self) -> None:
        q_path = DATA_DIR / "benchmark" / "sop" / "queries" / "bicycle_251965640823_q.jpg"
        pos_path = DATA_DIR / "benchmark" / "sop" / "gallery" / "bicycle_251965640823_01.jpg"
        neg_path = DATA_DIR / "custom" / "gallery" / "brad_pitt_01.jpg"

        q = prepare_query(q_path)
        pos_rgb = load_image_rgb(pos_path)
        neg_rgb = load_image_rgb(neg_path)

        for desc in ("SIFT", "AKAZE"):
            qlf = extract_query_local_features(q, descriptor=desc)
            pos_res = match_local_features(qlf, pos_rgb, random_state=42)
            neg_res = match_local_features(qlf, neg_rgb, random_state=42)

            self.assertGreaterEqual(pos_res.s_loc, 0.0)
            self.assertLessEqual(pos_res.s_loc, 1.0)
            self.assertGreater(pos_res.s_loc, neg_res.s_loc)
            self.assertTrue(pos_res.homography_valid)
            self.assertFalse(neg_res.homography_valid)
            self.assertIsNotNone(pos_res.projected_corners)
            self.assertEqual(pos_res.projected_corners.shape, (4, 2))
            self.assertIsNotNone(pos_res.localized_bbox)

    def test_global_branch_dinov2_and_mobilenetv3(self) -> None:
        q = prepare_query(DATA_DIR / "custom" / "queries" / "south_bank_london_eye_q.jpg")
        pos_rgb = load_image_rgb(DATA_DIR / "custom" / "gallery" / "london_eye_02.jpg")
        neg_rgb = load_image_rgb(DATA_DIR / "custom" / "gallery" / "michael_c_hall_01.jpg")

        expected_dims = {"dinov2_small": 384, "mobilenetv3_large": 1000}
        for model_name, dim in expected_dims.items():
            emb = extract_embedding(pos_rgb, model_name=model_name)
            self.assertEqual(emb.shape, (dim,))
            self.assertAlmostEqual(float(np.linalg.norm(emb)), 1.0, places=5)

            q_emb = extract_query_embedding(q, model_name=model_name)
            s_pos = compute_global_similarity(q_emb, pos_rgb, model_name=model_name)
            s_neg = compute_global_similarity(q_emb, neg_rgb, model_name=model_name)
            self.assertGreaterEqual(s_pos, 0.0)
            self.assertLessEqual(s_pos, 1.0)
            self.assertGreater(s_pos, s_neg + 0.25)

    def test_fusion_modes(self) -> None:
        self.assertAlmostEqual(compute_integral_score(0.8, 0.2, "local", alpha=0.3), 0.8)
        self.assertAlmostEqual(compute_integral_score(0.8, 0.2, "global", alpha=0.3), 0.2)
        self.assertAlmostEqual(compute_integral_score(0.8, 0.4, "hybrid", alpha=0.25), 0.5)
        with self.assertRaises(ValueError):
            compute_integral_score(0.5, 0.5, "invalid_mode")

    def test_all_four_threshold_strategies_synthetic(self) -> None:
        rng = np.random.default_rng(42)
        bimodal_scores = np.concatenate(
            [
                rng.uniform(0.02, 0.12, size=35),
                rng.uniform(0.62, 0.85, size=6),
            ]
        )
        unimodal_noise = rng.uniform(0.02, 0.14, size=45)

        for method in ("gmm", "otsu", "max_gap"):
            res_bi = compute_threshold(bimodal_scores, method=method, check_bimodality=True)
            self.assertTrue(res_bi.is_bimodal, f"{method} должен подтвердить бимодальность")
            self.assertGreater(res_bi.threshold, 0.12)
            self.assertLess(res_bi.threshold, 0.62)

            res_uni = compute_threshold(unimodal_noise, method=method, check_bimodality=True)
            self.assertFalse(res_uni.is_bimodal, f"{method} должен отклонить однородный шум")

        # Классический Оцу без проверки бимодальности не отказывает
        res_otsu_classic = compute_threshold(unimodal_noise, method="otsu", check_bimodality=False)
        self.assertTrue(res_otsu_classic.is_bimodal)

        # Ручной и фиксированный порог
        for m_name in ("manual", "fixed"):
            res_man = compute_threshold(unimodal_noise, method=m_name, manual_threshold=0.42)
            self.assertTrue(res_man.is_bimodal)
            self.assertAlmostEqual(res_man.threshold, 0.42)


class TestPipelineIntegrationAndDatasets(unittest.TestCase):
    """Интеграционные тесты полного пайплайна на data/custom/, data/empty_gallery/ и визуализаций."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = SimilarityPipeline()

    def test_custom_dataset_separation_and_recompute_and_visualizations(self) -> None:
        gt = json.loads((DATA_DIR / "custom" / "ground_truth.json").read_text(encoding="utf-8"))
        task = next(t for t in gt["tasks"] if t["task_id"] == "custom_south_bank_london_eye")
        q_path = DATA_DIR / "custom" / task["query"]
        g_dir = DATA_DIR / "custom" / task["gallery_dir"]
        rel_names = {Path(p).name for p in task["relevant"]}

        progress_calls: list[tuple[int, int, str]] = []

        def on_progress(curr: int, total: int, fname: str) -> None:
            progress_calls.append((curr, total, fname))

        cfg = PipelineConfig(
            descriptor="SIFT",
            criterion_mode="hybrid",
            alpha=0.5,
            threshold_method="gmm",
            check_bimodality=True,
            onnx_model_name="dinov2_small",
        )
        result = self.pipeline.analyze_gallery(
            query=q_path,
            gallery_dir_or_paths=g_dir,
            config=cfg,
            progress_callback=on_progress,
        )

        self.assertEqual(len(result.items), 44)
        self.assertEqual(len(progress_calls), 44)
        self.assertTrue(result.threshold_result.is_bimodal)

        selected = {it.filename for it in result.items if it.is_relevant}
        tp = len(selected & rel_names)
        fp = len(selected - rel_names)
        self.assertGreaterEqual(tp, 5)
        self.assertEqual(fp, 0)

        # Проверка мгновенного пересчёта (recompute_scores_and_threshold) для всех режимов
        t0 = time.perf_counter()
        res_otsu = recompute_scores_and_threshold(
            result,
            PipelineConfig(criterion_mode="global", threshold_method="otsu"),
        )
        elapsed_recompute_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_recompute_ms, 200.0)
        self.assertTrue(res_otsu.threshold_result.is_bimodal)

        res_manual = recompute_scores_and_threshold(
            result,
            PipelineConfig(threshold_method="manual", manual_threshold=0.35),
        )
        self.assertTrue(all((it.score >= 0.35) == it.is_relevant for it in res_manual.items))

        # Проверка AKAZE + MobileNetV3 на подвыборке кадров
        subset_paths = [it.image_path for it in result.items[:6]] + [it.image_path for it in result.items[-6:]]
        res_fast = self.pipeline.analyze_gallery(
            query=result.query,
            gallery_dir_or_paths=subset_paths,
            config=PipelineConfig(
                descriptor="AKAZE",
                onnx_model_name="mobilenetv3_large",
                threshold_method="otsu",
            ),
        )
        self.assertEqual(len(res_fast.items), 12)

        # Проверка 3 режимов визуализации (на валидной гомографии и на фоллбэке)
        top_frame = result.items[0]
        bottom_frame = result.items[-1]
        for target_frame in (top_frame, bottom_frame):
            for vis_mode in ("projection", "inliers", "pair"):
                vis_rgb = render_match_visualization(
                    result.query,
                    target_frame,
                    mode=vis_mode,
                    descriptor="SIFT",
                )
                self.assertEqual(vis_rgb.ndim, 3)
                self.assertEqual(vis_rgb.shape[2], 3)
                self.assertEqual(vis_rgb.dtype, np.uint8)
                self.assertGreater(vis_rgb.shape[0], 64)
                self.assertGreater(vis_rgb.shape[1], 64)

    def test_empty_gallery_zero_false_positives(self) -> None:
        """Стресс-тест на пустой галерее: отсутствие целевого объекта -> is_bimodal=False и 0 ложных срабатываний."""
        gt = json.loads((DATA_DIR / "empty_gallery" / "ground_truth.json").read_text(encoding="utf-8"))
        g_dir = DATA_DIR / "empty_gallery" / "gallery"

        for task in gt["tasks"]:
            q_path = DATA_DIR / "empty_gallery" / task["query"]
            res_gmm = self.pipeline.analyze_gallery(
                query=q_path,
                gallery_dir_or_paths=g_dir,
                config=PipelineConfig(
                    descriptor="SIFT",
                    criterion_mode="hybrid",
                    alpha=0.5,
                    threshold_method="gmm",
                    check_bimodality=True,
                ),
            )
            fp_gmm = sum(1 for it in res_gmm.items if it.is_relevant)
            self.assertFalse(
                res_gmm.threshold_result.is_bimodal,
                f"Ложная бимодальность GMM на пустой галерее для {task['task_id']}: {res_gmm.threshold_result.details}",
            )
            self.assertEqual(fp_gmm, 0, f"Ложные срабатывания GMM на {task['task_id']}")

            res_otsu = self.pipeline.recompute_scores_and_threshold(
                res_gmm,
                PipelineConfig(threshold_method="otsu", check_bimodality=True),
            )
            fp_otsu = sum(1 for it in res_otsu.items if it.is_relevant)
            self.assertFalse(
                res_otsu.threshold_result.is_bimodal,
                f"Ложная бимодальность Otsu на пустой галерее для {task['task_id']}: {res_otsu.threshold_result.details}",
            )
            self.assertEqual(fp_otsu, 0, f"Ложные срабатывания Otsu на {task['task_id']}")

    def test_cancel_event_stops_analysis_cleanly(self) -> None:
        q_path = DATA_DIR / "custom" / "queries" / "south_bank_london_eye_q.jpg"
        paths = list_gallery_images(DATA_DIR / "custom" / "gallery")[:10]
        cancel_ev = threading.Event()

        def cb(curr: int, total: int, fname: str) -> None:
            if curr >= 2:
                cancel_ev.set()

        res = self.pipeline.analyze_gallery(
            query=q_path,
            gallery_dir_or_paths=paths,
            progress_callback=cb,
            cancel_event=cancel_ev,
        )
        self.assertLessEqual(len(res.items), 3)
        self.assertTrue(res.threshold_result.details.get("cancelled", False))


if __name__ == "__main__":
    unittest.main()
