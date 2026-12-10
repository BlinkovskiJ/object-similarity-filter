"""Автотесты графического интерфейса tkinter (src/gui/ и run_gui.py).

Проверяет:
- создание всех панелей главного окна в скрытом режиме (root.withdraw());
- загрузку эталона и галереи с кириллическими путями, переключение «Оригинал / Маска объекта»;
- модальный редактор ROIEditor: зум 100%–400% относительно курсора, панорамирование, точный пересчёт
  координат холста в пиксели оригинала, закрытие по клику вне окна / Esc, применение и сброс ROI;
- фоновый анализ в threading.Thread с очередью queue.Queue, прогресс-баром и отменой (Event);
- мгновенный пересчёт оценок и порога (вес alpha, режим критерия, стратегия порога, ручной T)
  без повторного запуска SIFT/ONNX;
- фильтры («Все / Релевантные / Шум»), сортировку, разделительную линию порога, баннер унимодальности;
- интерактивную диаграмму сходства («Ранговая / Гистограмма»), выбор столбца и 3 режима инспектора;
- экспорт CSV, копирование релевантных файлов и сохранение PNG диаграммы по кириллическим путям;
- сквозную живую интеграцию с реальным SimilarityPipeline на изображениях из data/custom/.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import tkinter as tk
import unittest

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.pipeline import (  # noqa: E402
    FrameResult,
    GalleryAnalysisResult,
    PipelineConfig,
    QueryPrepared,
    SimilarityPipeline,
    ThresholdResult,
    load_image_rgb,
)
from src.gui.app import SimilarityApp  # noqa: E402
from src.gui.roi_editor import ROIEditor  # noqa: E402
from src.gui.widgets import UNIMODAL_BANNER_TEXT  # noqa: E402


def _make_synthetic_rgb(width: int, height: int, color: tuple[int, int, int]) -> np.ndarray:
    """Создаёт тестовое RGB-изображение с контрастными деталями."""
    img = Image.new("RGB", (width, height), (235, 240, 246))
    draw = ImageDraw.Draw(img)
    x0, y0 = width // 5, height // 5
    x1, y1 = width * 4 // 5, height * 4 // 5
    draw.rectangle((x0, y0, x1, y1), fill=color, outline=(20, 30, 45), width=3)
    draw.ellipse((width // 3, height // 3, width * 2 // 3, height * 2 // 3), fill=(250, 220, 90))
    return np.asarray(img, dtype=np.uint8)


class MockSimilarityPipeline:
    """Детерминированный mock-пайплайн, реализующий контракт SimilarityPipeline для быстрых UI-тестов."""

    def __init__(self, bimodal: bool = True, step_delay_sec: float = 0.01) -> None:
        self.bimodal = bimodal
        self.step_delay_sec = step_delay_sec
        self.prepare_calls: int = 0
        self.analyze_calls: int = 0
        self.recompute_calls: int = 0
        self.render_calls: list[str] = []

    def prepare_query(
        self,
        image_path: Path | str,
        roi: tuple[int, int, int, int] | None = None,
    ) -> QueryPrepared:
        self.prepare_calls += 1
        path = Path(image_path)
        rgb = load_image_rgb(path)
        h, w = rgb.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if roi is not None:
            rx, ry, rw, rh = roi
            rx = max(0, min(rx, w - 1))
            ry = max(0, min(ry, h - 1))
            rw = max(1, min(rw, w - rx))
            rh = max(1, min(rh, h - ry))
            bbox = (rx, ry, rw, rh)
            roi_mode = "manual"
        else:
            bbox = (w // 5, h // 5, w * 3 // 5, h * 3 // 5)
            roi_mode = "auto"

        bx, by, bw, bh = bbox
        mask[by : by + bh, bx : bx + bw] = 255
        preview = (rgb.astype(np.float32) * 0.25).astype(np.uint8)
        preview[mask > 0] = rgb[mask > 0]
        return QueryPrepared(
            image_path=path,
            image_rgb=rgb,
            mask=mask,
            bbox=bbox,
            roi_mode=roi_mode,
            masked_preview_rgb=preview,
        )

    def _fuse(self, s_loc: float, s_glob: float, config: PipelineConfig) -> float:
        if config.criterion_mode == "local":
            return float(s_loc)
        if config.criterion_mode == "global":
            return float(s_glob)
        return float(config.alpha * s_loc + (1.0 - config.alpha) * s_glob)

    def _compute_thr(self, scores: list[float], config: PipelineConfig) -> ThresholdResult:
        if config.threshold_method in ("manual", "fixed"):
            return ThresholdResult(
                threshold=float(config.manual_threshold),
                method=config.threshold_method,
                is_bimodal=True,
                separability_metric=1.0,
                details={"mode": "manual"},
            )
        if not self.bimodal:
            return ThresholdResult(
                threshold=0.52,
                method=config.threshold_method,
                is_bimodal=False,
                separability_metric=0.18,
                details={"reason": "unimodal"},
            )
        thr_val = 0.55 if config.threshold_method == "gmm" else 0.50
        return ThresholdResult(
            threshold=thr_val,
            method=config.threshold_method,
            is_bimodal=True,
            separability_metric=2.85,
            details={},
        )

    def analyze_gallery(
        self,
        query: QueryPrepared,
        gallery_dir_or_paths: list[Path] | Path | str,
        config: PipelineConfig | None = None,
        progress_callback=None,
        cancel_event: threading.Event | None = None,
    ) -> GalleryAnalysisResult:
        self.analyze_calls += 1
        cfg = config or PipelineConfig()
        paths = [Path(p) for p in gallery_dir_or_paths] if isinstance(gallery_dir_or_paths, list) else []
        total = len(paths)
        raw_items: list[FrameResult] = []
        t0 = time.perf_counter()

        for idx, p in enumerate(paths):
            if cancel_event is not None and cancel_event.is_set():
                break
            if self.step_delay_sec > 0:
                time.sleep(self.step_delay_sec)
            is_rel_seed = self.bimodal and ("релев" in p.stem.lower() or idx < 2)
            if is_rel_seed:
                s_loc = 0.88 - 0.08 * idx
                s_glob = 0.92 - 0.05 * idx
                inliers = 36 - 4 * idx
                hom_valid = True
            else:
                s_loc = 0.06 + 0.03 * (idx % 3)
                s_glob = 0.24 + 0.04 * (idx % 3)
                inliers = 2
                hom_valid = False

            score = self._fuse(s_loc, s_glob, cfg)
            raw_items.append(
                FrameResult(
                    image_path=p,
                    filename=p.name,
                    score=score,
                    s_loc=s_loc,
                    s_glob=s_glob,
                    num_inliers=inliers,
                    num_good_matches=inliers + 3,
                    homography_valid=hom_valid,
                    homography_matrix=np.eye(3, dtype=np.float64) if hom_valid else None,
                    projected_corners=None,
                    localized_bbox=(20, 20, 120, 120) if hom_valid else None,
                    elapsed_ms=14.5,
                    is_relevant=False,
                )
            )
            if progress_callback is not None:
                progress_callback(idx + 1, total, p.name)

        scores = [it.score for it in raw_items]
        thr_res = self._compute_thr(scores, cfg)
        for it in raw_items:
            it.is_relevant = bool((thr_res.is_bimodal or cfg.threshold_method == "manual") and it.score >= thr_res.threshold)

        elapsed = max(0.001, time.perf_counter() - t0)
        return GalleryAnalysisResult(
            query=query,
            config=cfg,
            items=raw_items,
            threshold_result=thr_res,
            total_elapsed_sec=elapsed,
            mean_frame_ms=14.5,
        )

    def recompute_scores_and_threshold(
        self,
        analysis: GalleryAnalysisResult,
        config: PipelineConfig,
    ) -> GalleryAnalysisResult:
        self.recompute_calls += 1
        new_items: list[FrameResult] = []
        for it in analysis.items:
            new_score = self._fuse(it.s_loc, it.s_glob, config)
            new_items.append(replace(it, score=new_score))

        thr_res = self._compute_thr([it.score for it in new_items], config)
        allow_pos = thr_res.is_bimodal or config.threshold_method in ("manual", "fixed")
        for it in new_items:
            it.is_relevant = bool(allow_pos and it.score >= thr_res.threshold)

        return GalleryAnalysisResult(
            query=analysis.query,
            config=config,
            items=new_items,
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
        self.render_calls.append(f"{mode}:{descriptor}")
        gal = load_image_rgb(frame_result.image_path)
        if mode in ("inliers", "pair"):
            h = max(query.image_rgb.shape[0], gal.shape[0])
            w = query.image_rgb.shape[1] + gal.shape[1]
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            canvas[: query.image_rgb.shape[0], : query.image_rgb.shape[1]] = query.image_rgb
            canvas[: gal.shape[0], query.image_rgb.shape[1] :] = gal
            return canvas
        return gal


class GuiTestSuite(unittest.TestCase):
    """Набор модульных и интеграционных тестов GUI на tkinter."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory(prefix="из_тест_gui_")
        self.base_path = Path(self.tmp_dir.name) / "кириллическая_папка"
        self.gallery_dir = self.base_path / "галерея_объектов"
        self.gallery_dir.mkdir(parents=True, exist_ok=True)

        self.query_path = self.base_path / "эталон_кружка.png"
        Image.fromarray(_make_synthetic_rgb(320, 240, (210, 50, 50))).save(self.query_path)

        # 2 релевантных и 3 дистрактора с кириллическими именами и разными расширениями
        specs = [
            ("релев_ракурс_01.jpg", (215, 55, 55)),
            ("релев_масштаб_02.PNG", (200, 48, 48)),
            ("шум_фон_01.bmp", (50, 120, 210)),
            ("шум_дистрактор_02.webp", (60, 170, 90)),
            ("шум_сцена_03.jpg", (130, 90, 180)),
        ]
        for fname, col in specs:
            Image.fromarray(_make_synthetic_rgb(280, 210, col)).save(self.gallery_dir / fname)

        self.root = tk.Tk()
        self.root.withdraw()
        self._apps: list[SimilarityApp] = []

    def tearDown(self) -> None:
        for app in self._apps:
            app.close()
        try:
            self.root.destroy()
        except tk.TclError:
            pass
        self.tmp_dir.cleanup()

    def _make_app(self, pipeline) -> SimilarityApp:
        app = SimilarityApp(self.root, pipeline=pipeline, show_dialogs=False)
        self._apps.append(app)
        return app

    def _pump_until_done(self, app: SimilarityApp, timeout_sec: float = 10.0) -> None:
        deadline = time.perf_counter() + timeout_sec
        while app.is_analyzing and time.perf_counter() < deadline:
            self.root.update()
            time.sleep(0.015)
        self.root.update()
        self.assertFalse(app.is_analyzing, "Фоновый анализ не завершился за отведённое время.")

    def test_01_layout_and_cyrillic_query_loading(self) -> None:
        mock_pipe = MockSimilarityPipeline()
        app = self._make_app(mock_pipe)
        self.root.update_idletasks()

        # Проверка наличия всех ключевых панелей спецификации
        self.assertIsNotNone(app.query_panel)
        self.assertIsNotNone(app.results_panel)
        self.assertIsNotNone(app.chart_panel)
        self.assertIsNotNone(app.inspector_panel)
        self.assertEqual(app.relevant_counter_var.get(), "Релев.: 0 / 0")
        self.assertFalse(app.query_panel.is_reset_roi_visible)

        # Загрузка эталона с кириллическим путём
        prepared = app.load_query_image(self.query_path)
        self.assertEqual(prepared.roi_mode, "auto")
        self.assertIn("эталон_кружка.png", app.query_panel.title_var.get())
        self.assertEqual(app.query_panel.roi_mode_var.get(), "Авто (GrabCut)")
        self.assertFalse(app.query_panel.is_reset_roi_visible)
        self.assertIsNotNone(app.query_panel._preview_photo)

        # Переключение «Оригинал / Маска объекта»
        app.query_panel.set_view_mode("mask")
        self.assertEqual(app.query_panel.view_mode, "mask")
        self.assertIsNotNone(app.query_panel._preview_photo)
        app.query_panel.set_view_mode("original")
        self.assertEqual(app.query_panel.view_mode, "original")

    def test_02_roi_editor_zoom_pan_coordinates_and_outside_click(self) -> None:
        mock_pipe = MockSimilarityPipeline()
        app = self._make_app(mock_pipe)
        app.load_query_image(self.query_path)

        editor = app.open_roi_editor()
        self.assertIsInstance(editor, ROIEditor)
        assert editor is not None
        editor.withdraw()
        editor.update_idletasks()

        # Проверка границ зума 100%–400% и инвариантности точки под курсором
        editor.set_zoom(0.4)
        self.assertAlmostEqual(editor.zoom_factor, 1.0)
        self.assertEqual(editor.zoom_badge_var.get(), "100%")

        anchor_cx, anchor_cy = 310.0, 210.0
        before_ix, before_iy = editor.canvas_to_image(anchor_cx, anchor_cy)
        editor.set_zoom(2.5, anchor_canvas=(anchor_cx, anchor_cy))
        self.assertAlmostEqual(editor.zoom_factor, 2.5)
        self.assertEqual(editor.zoom_badge_var.get(), "250%")
        after_ix, after_iy = editor.canvas_to_image(anchor_cx, anchor_cy)
        self.assertAlmostEqual(before_ix, after_ix, places=5)
        self.assertAlmostEqual(before_iy, after_iy, places=5)

        editor.set_zoom(9.0)
        self.assertAlmostEqual(editor.zoom_factor, 4.0)
        self.assertEqual(editor.zoom_badge_var.get(), "400%")

        # Панорамирование и точное преобразование координат ROI обратно в пиксели оригинала
        editor.reset_zoom_100()
        editor.set_zoom(2.0, anchor_canvas=(250.0, 180.0))
        editor.pan_by(35.0, -22.0)

        target_roi = (40, 30, 160, 110)
        c0x, c0y = editor.image_to_canvas(target_roi[0], target_roi[1])
        c1x, c1y = editor.image_to_canvas(
            target_roi[0] + target_roi[2],
            target_roi[1] + target_roi[3],
        )
        computed_roi = editor.set_roi_from_canvas_drag(c0x, c0y, c1x, c1y)
        self.assertEqual(computed_roi, target_roi)

        # Применение ROI обновляет эталон в приложении и показывает кнопку «Сбросить ROI»
        editor.apply_roi()
        self.assertEqual(editor.result_action, "apply")
        assert app.current_query is not None
        self.assertEqual(app.current_query.roi_mode, "manual")
        self.assertEqual(app.current_query.bbox, target_roi)
        self.assertTrue(app.query_panel.is_reset_roi_visible)
        self.assertEqual(app.query_panel.roi_mode_var.get(), "ROI: задан вручную")

        # Открываем повторно и проверяем закрытие по клику вне границ окна без сохранения правок
        editor2 = app.open_roi_editor()
        assert editor2 is not None
        editor2.withdraw()
        editor2.geometry("800x600+100+100")
        editor2.update_idletasks()
        editor2.selected_roi = (10, 10, 50, 50)
        outside_event = SimpleNamespace(widget=editor2, x=-25, y=40, x_root=75, y_root=140)
        self.assertTrue(editor2.is_outside_window_event(outside_event))  # type: ignore[arg-type]
        editor2._on_toplevel_button_press(outside_event)  # type: ignore[arg-type]
        self.assertEqual(editor2.result_action, "cancel")
        # Старый ROI остался нетронутым
        self.assertEqual(app.current_query.bbox, target_roi)

        # Сброс ROI возвращает авто-сегментацию и скрывает кнопку «Сбросить ROI»
        app.reset_query_roi()
        self.assertEqual(app.current_query.roi_mode, "auto")
        self.assertFalse(app.query_panel.is_reset_roi_visible)

    def test_03_threaded_analysis_instant_recompute_filters_chart_and_exports(self) -> None:
        mock_pipe = MockSimilarityPipeline(bimodal=True, step_delay_sec=0.01)
        app = self._make_app(mock_pipe)

        app.load_query_image(self.query_path)
        found = app.load_gallery_dir(self.gallery_dir)
        self.assertEqual(len(found), 5)

        started = app.start_analysis()
        self.assertTrue(started)
        self._pump_until_done(app)

        self.assertEqual(mock_pipe.analyze_calls, 1)
        self.assertAlmostEqual(app.progress_var.get(), 100.0)
        self.assertEqual(app.relevant_counter_var.get(), "Релев.: 2 / 5")
        self.assertFalse(app.results_panel.unimodal_banner_visible)
        self.assertIsNotNone(app.results_panel.threshold_divider_widget)
        self.assertEqual(len(app.results_panel.visible_items), 5)
        self.assertGreaterEqual(len(app.results_panel._active_photos), 5)

        # Фильтры карточек
        app.results_panel.set_filter_mode("relevant")
        self.assertEqual(len(app.results_panel.visible_items), 2)
        app.results_panel.set_filter_mode("noise")
        self.assertEqual(len(app.results_panel.visible_items), 3)
        app.results_panel.set_filter_mode("all")
        self.assertEqual(len(app.results_panel.visible_items), 5)

        # Переключение диаграммы и выбор столбца на ранговом графике
        app.chart_panel.set_chart_mode("histogram")
        self.assertEqual(app.chart_panel.chart_mode, "histogram")
        app.chart_panel.set_chart_mode("ranked")
        picked = app.chart_panel.select_rank_index(3)
        self.assertIsNotNone(picked)
        self.assertEqual(app.selected_item_path, picked)

        # Переключение 3 режимов детального инспектора
        for vis_mode in ("projection", "inliers", "pair"):
            app.inspector_panel.set_vis_mode(vis_mode)
            self.assertIsNotNone(app.inspector_panel._raw_vis_rgb)

        # Мгновенный пересчёт при смене alpha, режима критерия и ручного порога (без перезапуска analyze_gallery!)
        app.set_alpha(0.8)
        app.set_criterion_mode("Только глобальный (ONNX)")
        self.assertIn("disabled", app.alpha_scale.state())
        app.set_criterion_mode("Гибридный")
        self.assertNotIn("disabled", app.alpha_scale.state())

        app.set_threshold_method("Ручной")
        self.assertTrue(app._manual_thr_visible)
        app.set_manual_threshold(0.87)
        self.assertEqual(mock_pipe.analyze_calls, 1)
        self.assertGreaterEqual(mock_pipe.recompute_calls, 4)
        self.assertEqual(app.relevant_counter_var.get(), "Релев.: 1 / 5")

        app.set_threshold_method("GMM (авто)")
        self.assertFalse(app._manual_thr_visible)
        self.assertEqual(app.relevant_counter_var.get(), "Релев.: 2 / 5")

        # Экспорт CSV, копирование релевантных фото и сохранение PNG по кириллическим путям
        export_dir = self.base_path / "экспорт_результатов"
        csv_path = app.export_csv(export_dir / "таблица_сходства.csv")
        self.assertIsNotNone(csv_path)
        assert csv_path is not None and csv_path.exists()
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 5)
        self.assertEqual(sum(1 for r in rows if r["status"] == "Релевантно"), 2)

        copied_files = app.copy_relevant_images(export_dir / "отобранные")
        self.assertEqual(len(copied_files), 2)
        for cf in copied_files:
            self.assertTrue(cf.exists())

        png_path = app.export_chart_png(export_dir / "диаграмма.png")
        self.assertIsNotNone(png_path)
        assert png_path is not None and png_path.exists()
        with Image.open(png_path) as saved_img:
            self.assertGreater(saved_img.width, 300)
            self.assertGreater(saved_img.height, 150)

    def test_04_unimodal_empty_gallery_banner_and_cancellation(self) -> None:
        # 1. Унимодальная галерея («пустая») -> баннер и 0 релевантных
        unimodal_pipe = MockSimilarityPipeline(bimodal=False, step_delay_sec=0.005)
        app = self._make_app(unimodal_pipe)
        app.load_query_image(self.query_path)
        app.load_gallery_dir(self.gallery_dir)
        app.start_analysis()
        self._pump_until_done(app)

        self.assertEqual(app.relevant_counter_var.get(), "Релев.: 0 / 5")
        self.assertTrue(app.results_panel.unimodal_banner_visible)
        self.assertIn(UNIMODAL_BANNER_TEXT, app.results_panel.unimodal_banner_label.cget("text"))
        assert app.analysis_result is not None
        self.assertTrue(all(not it.is_relevant for it in app.analysis_result.items))

        # 2. Отмена длительного фонового анализа
        slow_pipe = MockSimilarityPipeline(bimodal=True, step_delay_sec=0.08)
        app.pipeline = slow_pipe  # type: ignore[assignment]
        app.start_analysis()
        self.assertTrue(app.is_analyzing)
        self.assertIn("Отмена", app.btn_run.cget("text"))
        time.sleep(0.05)
        app.cancel_analysis()
        self._pump_until_done(app)
        self.assertIn("отменён", app.status_text_var.get().lower())
        self.assertIn("Запустить", app.btn_run.cget("text"))

    def test_05_entrypoints_and_live_core_pipeline_integration(self) -> None:
        # Проверка запуска точек входа run_gui.py и python -m src.gui.app с флагом --self-check
        for cmd in (
            [sys.executable, str(PROJECT_ROOT / "run_gui.py"), "--self-check"],
            [sys.executable, "-m", "src.gui.app", "--self-check"],
        ):
            proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, f"Ошибка запуска {cmd}: {proc.stderr}")

        # Живая сквозная интеграция с реальным SimilarityPipeline на кадрах из data/custom/
        custom_root = PROJECT_ROOT / "data" / "custom"
        real_query = custom_root / "queries" / "shanghai_jiuguang_q.jpg"
        real_gallery = custom_root / "gallery"
        if not (real_query.exists() and real_gallery.exists()):
            self.skipTest("Тестовый набор data/custom/ не найден.")

        subset_dir = self.base_path / "живая_галерея_custom"
        subset_dir.mkdir(parents=True, exist_ok=True)
        selected_names = [
            "jiuguang_01.jpg",
            "jiuguang_02.jpg",
            "jiuguang_03.jpg",
            "brad_pitt_01.jpg",
            "margot_robbie_01.jpg",
            "mug_red_01.png",
            "london_eye_01.jpg",
        ]
        for name in selected_names:
            src_file = real_gallery / name
            if src_file.exists():
                (subset_dir / name).write_bytes(src_file.read_bytes())

        real_app = self._make_app(SimilarityPipeline())
        q_prep = real_app.load_query_image(real_query)
        self.assertEqual(q_prep.image_rgb.ndim, 3)

        loaded_paths = real_app.load_gallery_dir(subset_dir)
        self.assertGreaterEqual(len(loaded_paths), 6)

        real_app.start_analysis()
        self._pump_until_done(real_app, timeout_sec=60.0)

        assert real_app.analysis_result is not None
        self.assertEqual(len(real_app.analysis_result.items), len(loaded_paths))
        top_item = max(real_app.analysis_result.items, key=lambda x: x.score)
        self.assertTrue(
            top_item.filename.startswith("jiuguang_"),
            f"Топ-1 кадр должен относиться к целевому объекту, получен: {top_item.filename}",
        )

        # Проверка живой визуализации 3 вкладок инспектора и мгновенного пересчёта Оцу
        for mode in ("projection", "inliers", "pair"):
            real_app.inspector_panel.set_vis_mode(mode)
            self.assertIsNotNone(real_app.inspector_panel._raw_vis_rgb)

        real_app.set_threshold_method("Оцу (авто)")
        self.assertEqual(real_app.analysis_result.threshold_result.method, "otsu")

    def test_06_alpha_inline_edit_toolbar_sizing_resizable_preview_and_inliers_dimming(self) -> None:
        mock_pipe = MockSimilarityPipeline(bimodal=True, step_delay_sec=0.005)
        app = self._make_app(mock_pipe)
        app.load_query_image(self.query_path)
        app.load_gallery_dir(self.gallery_dir)
        app.start_analysis()
        self._pump_until_done(app)

        # 1. Ввод параметра alpha по клику на значение (включая запятую, clamping, отмену и невалидный ввод)
        recompute_before = mock_pipe.recompute_calls
        self.assertTrue(app.begin_alpha_edit())
        self.assertTrue(app._editing_alpha)
        app.alpha_edit_var.set("0,35")
        committed = app.commit_alpha_edit()
        self.assertAlmostEqual(committed, 0.35, places=2)
        self.assertAlmostEqual(app.alpha_var.get(), 0.35, places=2)
        self.assertEqual(app.alpha_val_var.get(), "0.35")
        self.assertFalse(app._editing_alpha)
        self.assertGreater(mock_pipe.recompute_calls, recompute_before)

        # Ограничение диапазона [0.1; 0.9]
        self.assertTrue(app.begin_alpha_edit())
        app.alpha_edit_var.set("1.5")
        app.commit_alpha_edit()
        self.assertAlmostEqual(app.alpha_var.get(), 0.9, places=2)
        self.assertEqual(app.alpha_val_var.get(), "0.90")

        # Невалидный ввод не ломает текущее значение
        self.assertTrue(app.begin_alpha_edit())
        app.alpha_edit_var.set("abc")
        app.commit_alpha_edit()
        self.assertAlmostEqual(app.alpha_var.get(), 0.9, places=2)

        # Отмена по Esc сохраняет прежнее значение
        self.assertTrue(app.begin_alpha_edit())
        app.alpha_edit_var.set("0.20")
        app.cancel_alpha_edit()
        self.assertFalse(app._editing_alpha)
        self.assertAlmostEqual(app.alpha_var.get(), 0.9, places=2)

        # В негибридном режиме редактирование alpha заблокировано
        app.set_criterion_mode("Только глобальный (ONNX)")
        self.assertFalse(app.begin_alpha_edit())
        app.set_criterion_mode("Гибридный")
        self.assertTrue(app.begin_alpha_edit())
        app.cancel_alpha_edit()

        # Клик на другую область окна деактивирует inline-ввод и применяет значение
        self.assertTrue(app.begin_alpha_edit())
        app.alpha_edit_var.set("0.42")
        app._on_root_click(SimpleNamespace(widget=app.status_label))  # type: ignore[arg-type]
        self.assertFalse(app._editing_alpha)
        self.assertAlmostEqual(app.alpha_var.get(), 0.42, places=2)
        self.assertEqual(app.alpha_val_var.get(), "0.42")

        # Проверка стиля TCombobox: текст остаётся видимым (#0F172A на #FFFFFF) в состоянии readonly+focus
        self.assertEqual(str(app.style.lookup("TCombobox", "foreground", ("readonly", "focus"))), "#0F172A")
        self.assertEqual(str(app.style.lookup("TCombobox", "selectforeground", ("readonly", "focus"))), "#0F172A")
        self.assertEqual(str(app.style.lookup("TCombobox", "fieldbackground", ("readonly", "focus"))), "#FFFFFF")

        # 2. Увеличенные шрифты подписей параметров и длина слайдеров
        self.assertGreaterEqual(int(app.alpha_scale.cget("length")), 120)
        self.assertGreaterEqual(int(app.manual_thr_scale.cget("length")), 110)
        self.assertIn("11", str(app.alpha_title_label.cget("font")))
        self.assertIn("11", str(app.alpha_val_label.cget("font")))

        # 3. Изменяемый перетягиванием разделитель для области предпросмотра эталона
        panes = app.left_paned.panes()
        self.assertEqual(len(panes), 2)
        self.assertEqual(str(app.query_panel), str(panes[0]))
        self.assertEqual(str(app.results_panel), str(panes[1]))
        self.assertGreaterEqual(app.query_panel.PREVIEW_HEIGHT, 240)

        # 4. Усиленное затемнение (~42%) только в режиме визуализации «Инлайеры», но не в «Пара»
        real_pipe = SimilarityPipeline()
        q_prep = real_pipe.prepare_query(self.query_path)
        dummy_frame = FrameResult(
            image_path=self.query_path,
            filename=self.query_path.name,
            score=0.8,
            s_loc=0.7,
            s_glob=0.9,
            num_inliers=0,
            num_good_matches=0,
            homography_valid=False,
            homography_matrix=None,
            projected_corners=None,
            localized_bbox=None,
            elapsed_ms=10.0,
            is_relevant=True,
        )
        vis_pair = real_pipe.render_match_visualization(q_prep, dummy_frame, mode="pair", descriptor="AKAZE")
        vis_inliers = real_pipe.render_match_visualization(q_prep, dummy_frame, mode="inliers", descriptor="AKAZE")
        # Сравниваем нижнюю часть изображения (без верхних текстовых бейджей)
        pair_bottom_mean = float(vis_pair[120:, : vis_pair.shape[1] // 3].mean())
        inliers_bottom_mean = float(vis_inliers[120:, : vis_inliers.shape[1] // 3].mean())
        ratio = inliers_bottom_mean / max(pair_bottom_mean, 1.0)
        self.assertLess(ratio, 0.70)
        self.assertGreater(ratio, 0.45)


if __name__ == "__main__":
    unittest.main()
