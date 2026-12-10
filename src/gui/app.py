"""Главное окно и контроллер приложения автоматического отбора релевантных изображений объекта.

Точка входа:
    python -m src.gui.app
или из корня ИЗ/:
    python run_gui.py

Взаимодействует исключительно с публичным API src.core.pipeline и не дублирует
математику расчёта локального/глобального сходства или адаптивного порога.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import queue
import shutil
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np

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
)
from src.gui.charts import SimilarityChartPanel
from src.gui.roi_editor import ROIEditor
from src.gui.widgets import DetailInspectorPanel, QueryPanel, ResultsListPanel


DESCRIPTOR_UI_TO_CODE: dict[str, str] = {
    "SIFT + RANSAC": "SIFT",
    "AKAZE + RANSAC": "AKAZE",
}
DESCRIPTOR_CODE_TO_UI: dict[str, str] = {v: k for k, v in DESCRIPTOR_UI_TO_CODE.items()}

CRITERION_UI_TO_CODE: dict[str, str] = {
    "Гибридный": "hybrid",
    "Только локальный": "local",
    "Только глобальный (ONNX)": "global",
}
CRITERION_CODE_TO_UI: dict[str, str] = {v: k for k, v in CRITERION_UI_TO_CODE.items()}

THRESHOLD_UI_TO_CODE: dict[str, str] = {
    "GMM (авто)": "gmm",
    "Оцу (авто)": "otsu",
    "Ручной": "manual",
}
THRESHOLD_CODE_TO_UI: dict[str, str] = {v: k for k, v in THRESHOLD_UI_TO_CODE.items()}


def configure_ttk_styles(root: tk.Misc) -> ttk.Style:
    """Настраивает современную светлую тему ttk ('clam') для всего приложения."""
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    style.configure(".", font=("Segoe UI", 9), background="#F4F6F9", foreground="#0F172A")
    style.configure("TFrame", background="#F4F6F9")
    style.configure("Card.TFrame", background="#FFFFFF", relief="solid", borderwidth=1)
    style.configure("Toolbar.TFrame", background="#FFFFFF")
    style.configure("TLabel", background="#F4F6F9", foreground="#0F172A", font=("Segoe UI", 9))
    style.configure("Toolbar.TLabel", background="#FFFFFF", foreground="#1E293B", font=("Segoe UI", 11, "bold"))

    style.configure(
        "TButton",
        font=("Segoe UI", 9),
        padding=(10, 4),
        background="#FFFFFF",
        foreground="#1E293B",
        bordercolor="#CBD5E1",
    )
    style.map(
        "TButton",
        background=[("active", "#F1F5F9"), ("disabled", "#F8FAFC")],
        foreground=[("disabled", "#94A3B8")],
    )

    style.configure(
        "Primary.TButton",
        font=("Segoe UI", 9, "bold"),
        padding=(12, 5),
        background="#2563EB",
        foreground="#FFFFFF",
        bordercolor="#1D4ED8",
    )
    style.map(
        "Primary.TButton",
        background=[("active", "#1D4ED8"), ("disabled", "#93C5FD")],
        foreground=[("disabled", "#EFF6FF")],
    )

    style.configure(
        "Danger.TButton",
        font=("Segoe UI", 9, "bold"),
        padding=(12, 5),
        background="#DC2626",
        foreground="#FFFFFF",
        bordercolor="#B91C1C",
    )
    style.map(
        "Danger.TButton",
        background=[("active", "#B91C1C")],
    )

    style.configure(
        "TCombobox",
        padding=(6, 3),
        fieldbackground="#FFFFFF",
        background="#F8FAFC",
        foreground="#0F172A",
        selectbackground="#FFFFFF",
        selectforeground="#0F172A",
        bordercolor="#CBD5E1",
    )
    style.map(
        "TCombobox",
        fieldbackground=[("disabled", "#F8FAFC"), ("readonly", "#FFFFFF")],
        foreground=[
            ("disabled", "#94A3B8"),
            ("readonly", "focus", "#0F172A"),
            ("readonly", "#0F172A"),
        ],
        selectbackground=[
            ("readonly", "focus", "#FFFFFF"),
            ("readonly", "#FFFFFF"),
        ],
        selectforeground=[
            ("readonly", "focus", "#0F172A"),
            ("readonly", "#0F172A"),
        ],
    )

    style.configure("Horizontal.TScale", background="#FFFFFF")
    style.configure(
        "Toolbar.Horizontal.TScale",
        background="#FFFFFF",
        sliderlength=26,
    )
    style.configure(
        "Horizontal.TProgressbar",
        troughcolor="#E2E8F0",
        background="#2563EB",
        bordercolor="#E2E8F0",
        lightcolor="#2563EB",
        darkcolor="#2563EB",
        thickness=12,
    )
    style.configure("TPanedwindow", background="#E2E8F0")
    return style


class SimilarityApp:
    """Главный контроллер GUI-приложения оценки визуального сходства и отбора объектов."""

    POLL_INTERVAL_MS = 35
    SLIDER_DEBOUNCE_MS = 35

    def __init__(
        self,
        root: tk.Tk,
        pipeline: SimilarityPipeline | None = None,
        show_dialogs: bool = True,
    ) -> None:
        self.root = root
        self.pipeline = pipeline if pipeline is not None else SimilarityPipeline()
        self.show_dialogs = show_dialogs

        self.current_query: QueryPrepared | None = None
        self.gallery_dir: Path | None = None
        self.gallery_paths: list[Path] = []
        self.analysis_result: GalleryAnalysisResult | None = None
        self.selected_item_path: Path | None = None
        self.active_roi_editor: ROIEditor | None = None

        # Состояние фонового потока расчёта
        self._is_analyzing: bool = False
        self._worker_thread: threading.Thread | None = None
        self._worker_queue: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._cancel_event: threading.Event = threading.Event()
        self._poll_after_id: str | None = None
        self._recompute_after_id: str | None = None
        self._sash_after_id: str | None = None
        self._suppress_trace_recompute: bool = False

        self._setup_window()
        self._build_menubar()
        self._build_export_strip()
        self._build_toolbar()
        self._build_statusbar()
        self._build_workspace()
        self.root.bind("<Button-1>", self._on_root_click, add="+")
        self._refresh_status_summary("Готово к работе")

    # ------------------------------------------------------------------
    # Инициализация окна и макета по docs/gui_spec.md
    # ------------------------------------------------------------------

    def _setup_window(self) -> None:
        self.root.title(
            "Интегральный критерий визуального сходства — Автоматический отбор изображений объекта"
        )
        self.root.geometry("1280x800")
        self.root.minsize(1024, 680)
        self.root.configure(bg="#F4F6F9")
        self.style = configure_ttk_styles(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_menubar(self) -> None:
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Загрузить эталон...", command=self.select_query_dialog)
        file_menu.add_command(label="Выбрать папку галереи...", command=self.select_gallery_dialog)
        file_menu.add_separator()
        file_menu.add_command(label="Экспорт CSV...", command=self.export_csv)
        file_menu.add_command(label="Копировать релевантные...", command=self.copy_relevant_images)
        file_menu.add_command(label="Сохранить график PNG...", command=self.export_chart_png)
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.close)
        menubar.add_cascade(label="Файл и экспорт", menu=file_menu)
        self.root.config(menu=menubar)

    def _build_export_strip(self) -> None:
        """Верхняя панель экспорта и счётчик Релев.: K / N (п. 1 и 2.1 спецификации)."""
        strip = tk.Frame(
            self.root,
            bg="#F8FAFC",
            padx=12,
            pady=5,
            highlightthickness=1,
            highlightbackground="#E2E8F0",
        )
        strip.pack(side=tk.TOP, fill=tk.X)

        tk.Label(
            strip,
            text="Экспорт:",
            font=("Segoe UI", 8, "bold"),
            bg="#F8FAFC",
            fg="#475569",
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.btn_export_csv = ttk.Button(
            strip,
            text="Экспорт CSV",
            command=self.export_csv,
        )
        self.btn_export_csv.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_copy_relevant = ttk.Button(
            strip,
            text="Копировать релевантные",
            command=self.copy_relevant_images,
        )
        self.btn_copy_relevant.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_export_png = ttk.Button(
            strip,
            text="Сохранить график PNG",
            command=self.export_chart_png,
        )
        self.btn_export_png.pack(side=tk.LEFT)

        self.relevant_counter_var = tk.StringVar(value="Релев.: 0 / 0")
        self.relevant_counter_badge = tk.Label(
            strip,
            textvariable=self.relevant_counter_var,
            font=("Segoe UI", 9, "bold"),
            bg="#EFF6FF",
            fg="#1D4ED8",
            padx=10,
            pady=2,
        )
        self.relevant_counter_badge.pack(side=tk.RIGHT)

        self._sync_export_buttons_state()

    def _build_toolbar(self) -> None:
        """Основная панель параметров метода и запуска/отмены анализа (п. 2.1 спецификации)."""
        bar = tk.Frame(
            self.root,
            bg="#FFFFFF",
            padx=10,
            pady=6,
            highlightthickness=1,
            highlightbackground="#CBD5E1",
        )
        bar.pack(side=tk.TOP, fill=tk.X)

        # Кнопка запуска / отмены пакуется первой справа, чтобы никогда не обрезаться при любом DPI
        self.btn_run = ttk.Button(
            bar,
            text="▶ Запустить анализ",
            style="Primary.TButton",
            command=self.toggle_analysis,
        )
        self.btn_run.pack(side=tk.RIGHT, padx=(8, 0))

        # 1. Выбор папки галереи
        self.gallery_btn_var = tk.StringVar(value="Папка галереи (0)...")
        self.btn_select_gallery = ttk.Button(
            bar,
            textvariable=self.gallery_btn_var,
            command=self.select_gallery_dialog,
        )
        self.btn_select_gallery.pack(side=tk.LEFT, padx=(0, 6))

        # 2. Локальный дескриптор
        self.descriptor_var = tk.StringVar(value="SIFT + RANSAC")
        self.descriptor_combo = ttk.Combobox(
            bar,
            textvariable=self.descriptor_var,
            values=list(DESCRIPTOR_UI_TO_CODE.keys()),
            state="readonly",
            font=("Segoe UI", 10),
            width=15,
        )
        self.descriptor_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.descriptor_combo.bind("<<ComboboxSelected>>", self._on_descriptor_changed)

        # 3. Режим критерия
        self.criterion_var = tk.StringVar(value="Гибридный")
        self.criterion_combo = ttk.Combobox(
            bar,
            textvariable=self.criterion_var,
            values=list(CRITERION_UI_TO_CODE.keys()),
            state="readonly",
            font=("Segoe UI", 10),
            width=23,
        )
        self.criterion_combo.pack(side=tk.LEFT, padx=(0, 10))
        self.criterion_combo.bind("<<ComboboxSelected>>", self._on_criterion_changed)

        # 4. Ползунок веса локальной ветви alpha in [0.1; 0.9] + ввод по клику на значение
        self.alpha_box = tk.Frame(bar, bg="#FFFFFF")
        self.alpha_box.pack(side=tk.LEFT, padx=(0, 10))

        self.alpha_title_label = tk.Label(
            self.alpha_box,
            text="α:",
            font=("Segoe UI", 11, "bold"),
            bg="#FFFFFF",
            fg="#1E293B",
        )
        self.alpha_title_label.pack(side=tk.LEFT, padx=(0, 5))

        self.alpha_var = tk.DoubleVar(value=0.50)
        self.alpha_scale = ttk.Scale(
            self.alpha_box,
            from_=0.1,
            to=0.9,
            orient=tk.HORIZONTAL,
            length=140,
            style="Toolbar.Horizontal.TScale",
            variable=self.alpha_var,
            command=self._on_alpha_slider_moved,
        )
        self.alpha_scale.pack(side=tk.LEFT)
        self.alpha_scale.bind("<ButtonRelease-1>", lambda _e: self._flush_instant_recompute())

        self.alpha_val_var = tk.StringVar(value="0.50")
        self.alpha_val_label = tk.Label(
            self.alpha_box,
            textvariable=self.alpha_val_var,
            font=("Segoe UI", 11, "bold"),
            bg="#F1F5F9",
            fg="#0F172A",
            width=5,
            padx=5,
            pady=2,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground="#CBD5E1",
        )
        self.alpha_val_label.pack(side=tk.LEFT, padx=(6, 0))
        self.alpha_val_label.bind("<Button-1>", self.begin_alpha_edit)

        self.alpha_edit_var = tk.StringVar(value="0.50")
        self.alpha_entry = tk.Entry(
            self.alpha_box,
            textvariable=self.alpha_edit_var,
            font=("Segoe UI", 11, "bold"),
            width=5,
            justify=tk.CENTER,
            bg="#FFFFFF",
            fg="#0F172A",
            relief=tk.SOLID,
            bd=1,
        )
        self.alpha_entry.bind("<Return>", self.commit_alpha_edit)
        self.alpha_entry.bind("<KP_Enter>", self.commit_alpha_edit)
        self.alpha_entry.bind("<FocusOut>", self.commit_alpha_edit)
        self.alpha_entry.bind("<Escape>", self.cancel_alpha_edit)
        self._editing_alpha: bool = False

        # 5. Стратегия порога + опциональный ручной ползунок T in [0.1; 0.9]
        self.threshold_title_label = ttk.Label(bar, text="Порог:", style="Toolbar.TLabel")
        self.threshold_title_label.pack(side=tk.LEFT, padx=(0, 5))
        self.threshold_var = tk.StringVar(value="GMM (авто)")
        self.threshold_combo = ttk.Combobox(
            bar,
            textvariable=self.threshold_var,
            values=list(THRESHOLD_UI_TO_CODE.keys()),
            state="readonly",
            font=("Segoe UI", 10),
            width=12,
        )
        self.threshold_combo.pack(side=tk.LEFT, padx=(0, 6))
        self.threshold_combo.bind("<<ComboboxSelected>>", self._on_threshold_method_changed)

        self.manual_thr_box = tk.Frame(bar, bg="#FFFFFF")
        self.manual_thr_title_label = tk.Label(
            self.manual_thr_box,
            text="T:",
            font=("Segoe UI", 11, "bold"),
            bg="#FFFFFF",
            fg="#B91C1C",
        )
        self.manual_thr_title_label.pack(side=tk.LEFT, padx=(4, 5))

        self.manual_thr_var = tk.DoubleVar(value=0.50)
        self.manual_thr_scale = ttk.Scale(
            self.manual_thr_box,
            from_=0.1,
            to=0.9,
            orient=tk.HORIZONTAL,
            length=120,
            style="Toolbar.Horizontal.TScale",
            variable=self.manual_thr_var,
            command=self._on_manual_thr_slider_moved,
        )
        self.manual_thr_scale.pack(side=tk.LEFT)
        self.manual_thr_scale.bind("<ButtonRelease-1>", lambda _e: self._flush_instant_recompute())

        self.manual_thr_val_var = tk.StringVar(value="0.50")
        self.manual_thr_val_label = tk.Label(
            self.manual_thr_box,
            textvariable=self.manual_thr_val_var,
            font=("Segoe UI", 11, "bold"),
            bg="#FEE2E2",
            fg="#B91C1C",
            width=5,
            padx=5,
            pady=2,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground="#FCA5A5",
        )
        self.manual_thr_val_label.pack(side=tk.LEFT, padx=(6, 2))
        self.manual_thr_val_label.bind("<Button-1>", self.begin_manual_thr_edit)

        self.manual_thr_edit_var = tk.StringVar(value="0.50")
        self.manual_thr_entry = tk.Entry(
            self.manual_thr_box,
            textvariable=self.manual_thr_edit_var,
            font=("Segoe UI", 11, "bold"),
            width=5,
            justify=tk.CENTER,
            bg="#FFFFFF",
            fg="#B91C1C",
            relief=tk.SOLID,
            bd=1,
        )
        self.manual_thr_entry.bind("<Return>", self.commit_manual_thr_edit)
        self.manual_thr_entry.bind("<KP_Enter>", self.commit_manual_thr_edit)
        self.manual_thr_entry.bind("<FocusOut>", self.commit_manual_thr_edit)
        self.manual_thr_entry.bind("<Escape>", self.cancel_manual_thr_edit)
        self._editing_manual_thr: bool = False
        self._manual_thr_visible: bool = False

    def _build_workspace(self) -> None:
        """Двухколоночная рабочая область (~42% слева / ~58% справа) на ttk.PanedWindow."""
        self.main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=8)

        # Левая колонка (~42% ширины): вертикальный PanedWindow (блок эталона + список карточек)
        # Позволяет изменять размер области предпросмотра эталона перетягиванием разделителя
        self.left_paned = ttk.PanedWindow(self.main_paned, orient=tk.VERTICAL)
        self.left_column = self.left_paned
        self.query_panel = QueryPanel(
            self.left_paned,
            on_load_query=self.select_query_dialog,
            on_open_roi_editor=self.open_roi_editor,
            on_reset_roi=self.reset_query_roi,
        )
        self.results_panel = ResultsListPanel(
            self.left_paned,
            on_select_item=lambda path: self._select_item(path, from_chart=False),
        )
        self.left_paned.add(self.query_panel, weight=42)
        self.left_paned.add(self.results_panel, weight=58)

        # Правая колонка (~58% ширины): вертикальный PanedWindow (диаграмма + инспектор)
        self.right_paned = ttk.PanedWindow(self.main_paned, orient=tk.VERTICAL)
        self.chart_panel = SimilarityChartPanel(
            self.right_paned,
            on_select_item=lambda path: self._select_item(path, from_chart=True),
        )
        self.inspector_panel = DetailInspectorPanel(
            self.right_paned,
            render_fn=self._render_inspector_image,
        )

        self.right_paned.add(self.chart_panel, weight=46)
        self.right_paned.add(self.inspector_panel, weight=54)

        self.main_paned.add(self.left_paned, weight=42)
        self.main_paned.add(self.right_paned, weight=58)

        self._sash_after_id = self.root.after(60, self._apply_initial_pane_sashes)

    def _apply_initial_pane_sashes(self) -> None:
        self._sash_after_id = None
        try:
            self.root.update_idletasks()
            total_w = self.main_paned.winfo_width()
            if total_w > 600:
                self.main_paned.sashpos(0, int(total_w * 0.42))
            left_h = self.left_paned.winfo_height()
            if left_h > 400:
                self.left_paned.sashpos(0, int(left_h * 0.42))
            total_h = self.right_paned.winfo_height()
            if total_h > 400:
                self.right_paned.sashpos(0, int(total_h * 0.47))
        except tk.TclError:
            pass

    def _build_statusbar(self) -> None:
        """Нижняя статусная строка с Progressbar, статусом, дескриптором/папкой и таймингом."""
        status_frame = tk.Frame(
            self.root,
            bg="#FFFFFF",
            padx=12,
            pady=6,
            highlightthickness=1,
            highlightbackground="#CBD5E1",
        )
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progressbar = ttk.Progressbar(
            status_frame,
            orient=tk.HORIZONTAL,
            mode="determinate",
            maximum=100.0,
            length=180,
            variable=self.progress_var,
        )
        self.progressbar.pack(side=tk.LEFT, padx=(0, 10))

        self.status_text_var = tk.StringVar(value="Готово")
        self.status_label = tk.Label(
            status_frame,
            textvariable=self.status_text_var,
            font=("Segoe UI", 8),
            bg="#FFFFFF",
            fg="#1E293B",
            anchor="w",
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.timing_text_var = tk.StringVar(value="Ср. время: — мс/кадр · Итого: — с")
        self.timing_label = tk.Label(
            status_frame,
            textvariable=self.timing_text_var,
            font=("Segoe UI", 8, "bold"),
            bg="#FFFFFF",
            fg="#334155",
            anchor="e",
        )
        self.timing_label.pack(side=tk.RIGHT)

    # ------------------------------------------------------------------
    # Построение конфигурации PipelineConfig и мгновенный пересчёт
    # ------------------------------------------------------------------

    def build_pipeline_config(self) -> PipelineConfig:
        descriptor = DESCRIPTOR_UI_TO_CODE.get(self.descriptor_var.get(), "SIFT")
        criterion_mode = CRITERION_UI_TO_CODE.get(self.criterion_var.get(), "hybrid")
        threshold_method = THRESHOLD_UI_TO_CODE.get(self.threshold_var.get(), "gmm")
        alpha = round(min(max(0.1, float(self.alpha_var.get())), 0.9), 3)
        manual_thr = round(min(max(0.1, float(self.manual_thr_var.get())), 0.9), 3)
        check_bimodality = threshold_method != "manual"
        return PipelineConfig(
            descriptor=descriptor,
            criterion_mode=criterion_mode,
            alpha=alpha,
            threshold_method=threshold_method,
            manual_threshold=manual_thr,
            check_bimodality=check_bimodality,
        )

    def set_criterion_mode(self, ui_or_code: str) -> None:
        ui_val = CRITERION_CODE_TO_UI.get(ui_or_code, ui_or_code)
        if ui_val not in CRITERION_UI_TO_CODE:
            raise ValueError(f"Неизвестный режим критерия: {ui_or_code!r}")
        self.criterion_var.set(ui_val)
        self._sync_alpha_slider_state()
        self.recompute_current_results()

    def set_alpha(self, alpha: float) -> None:
        clamped = round(min(max(0.1, float(alpha)), 0.9), 2)
        self._suppress_trace_recompute = True
        try:
            self.alpha_var.set(clamped)
            self.alpha_val_var.set(f"{clamped:.2f}")
        finally:
            self._suppress_trace_recompute = False
        self.recompute_current_results()

    def set_threshold_method(self, ui_or_code: str) -> None:
        ui_val = THRESHOLD_CODE_TO_UI.get(ui_or_code, ui_or_code)
        if ui_val not in THRESHOLD_UI_TO_CODE:
            raise ValueError(f"Неизвестный метод порога: {ui_or_code!r}")
        self.threshold_var.set(ui_val)
        self._sync_manual_threshold_visibility()
        self.recompute_current_results()

    def set_manual_threshold(self, threshold: float) -> None:
        clamped = round(min(max(0.1, float(threshold)), 0.9), 2)
        self._suppress_trace_recompute = True
        try:
            self.manual_thr_var.set(clamped)
            self.manual_thr_val_var.set(f"{clamped:.2f}")
        finally:
            self._suppress_trace_recompute = False
        self.recompute_current_results()

    def _sync_alpha_slider_state(self) -> None:
        mode = CRITERION_UI_TO_CODE.get(self.criterion_var.get(), "hybrid")
        if mode == "hybrid" and not self._is_analyzing:
            self.alpha_scale.state(["!disabled"])
            self.alpha_val_label.configure(cursor="hand2", fg="#0F172A", bg="#F1F5F9")
        else:
            self.cancel_alpha_edit()
            self.alpha_scale.state(["disabled"])
            self.alpha_val_label.configure(cursor="arrow", fg="#94A3B8", bg="#F8FAFC")

    def _on_root_click(self, event: tk.Event) -> None:
        """Снимает активность с inline-полей ввода (alpha / T) при клике на любую другую область окна."""
        widget = getattr(event, "widget", None)
        if self._editing_alpha and widget not in (self.alpha_entry, self.alpha_val_label):
            self.commit_alpha_edit()
            try:
                if self.root.focus_get() is self.alpha_entry:
                    self.root.focus_set()
            except (tk.TclError, KeyError):
                pass
        if self._editing_manual_thr and widget not in (self.manual_thr_entry, self.manual_thr_val_label):
            self.commit_manual_thr_edit()
            try:
                if self.root.focus_get() is self.manual_thr_entry:
                    self.root.focus_set()
            except (tk.TclError, KeyError):
                pass

    def begin_alpha_edit(self, _event: tk.Event | None = None) -> bool:
        """Открывает inline-поле ввода значения параметра alpha по клику на метку."""
        mode = CRITERION_UI_TO_CODE.get(self.criterion_var.get(), "hybrid")
        if mode != "hybrid" or self._is_analyzing:
            return False
        if self._editing_alpha:
            return True
        self._editing_alpha = True
        self.alpha_edit_var.set(self.alpha_val_var.get())
        self.alpha_val_label.pack_forget()
        self.alpha_entry.pack(side=tk.LEFT, padx=(6, 0))
        self.alpha_entry.focus_set()
        self.alpha_entry.select_range(0, tk.END)
        self.alpha_entry.icursor(tk.END)
        return True

    def commit_alpha_edit(self, _event: tk.Event | None = None) -> float | None:
        """Применяет введённое вручную значение alpha с ограничением [0.1; 0.9]."""
        if not self._editing_alpha:
            return None
        self._editing_alpha = False
        raw = self.alpha_edit_var.get().strip().replace(",", ".")
        self.alpha_entry.pack_forget()
        self.alpha_val_label.pack(side=tk.LEFT, padx=(6, 0))
        try:
            parsed = float(raw)
        except ValueError:
            parsed = float("nan")
        if np.isfinite(parsed):
            self.set_alpha(parsed)
        else:
            cur = round(min(max(0.1, float(self.alpha_var.get())), 0.9), 2)
            self.alpha_val_var.set(f"{cur:.2f}")
        return float(self.alpha_var.get())

    def cancel_alpha_edit(self, _event: tk.Event | None = None) -> None:
        """Отменяет ручной ввод alpha и возвращает отображение метки."""
        if not self._editing_alpha:
            return
        self._editing_alpha = False
        self.alpha_entry.pack_forget()
        self.alpha_val_label.pack(side=tk.LEFT, padx=(6, 0))

    def begin_manual_thr_edit(self, _event: tk.Event | None = None) -> bool:
        """Открывает inline-поле ввода ручного порога T по клику на метку."""
        if self._is_analyzing or not self._manual_thr_visible:
            return False
        if self._editing_manual_thr:
            return True
        self._editing_manual_thr = True
        self.manual_thr_edit_var.set(self.manual_thr_val_var.get())
        self.manual_thr_val_label.pack_forget()
        self.manual_thr_entry.pack(side=tk.LEFT, padx=(6, 2))
        self.manual_thr_entry.focus_set()
        self.manual_thr_entry.select_range(0, tk.END)
        self.manual_thr_entry.icursor(tk.END)
        return True

    def commit_manual_thr_edit(self, _event: tk.Event | None = None) -> float | None:
        """Применяет введённое вручную значение порога T с ограничением [0.1; 0.9]."""
        if not self._editing_manual_thr:
            return None
        self._editing_manual_thr = False
        raw = self.manual_thr_edit_var.get().strip().replace(",", ".")
        self.manual_thr_entry.pack_forget()
        self.manual_thr_val_label.pack(side=tk.LEFT, padx=(6, 2))
        try:
            parsed = float(raw)
        except ValueError:
            parsed = float("nan")
        if np.isfinite(parsed):
            self.set_manual_threshold(parsed)
        else:
            cur = round(min(max(0.1, float(self.manual_thr_var.get())), 0.9), 2)
            self.manual_thr_val_var.set(f"{cur:.2f}")
        return float(self.manual_thr_var.get())

    def cancel_manual_thr_edit(self, _event: tk.Event | None = None) -> None:
        """Отменяет ручной ввод порога T и возвращает отображение метки."""
        if not self._editing_manual_thr:
            return
        self._editing_manual_thr = False
        self.manual_thr_entry.pack_forget()
        self.manual_thr_val_label.pack(side=tk.LEFT, padx=(6, 2))

    def _sync_manual_threshold_visibility(self) -> None:
        method = THRESHOLD_UI_TO_CODE.get(self.threshold_var.get(), "gmm")
        should_show = method == "manual"
        if should_show and not self._manual_thr_visible:
            self.manual_thr_box.pack(side=tk.LEFT, after=self.threshold_combo, padx=(0, 6))
            self._manual_thr_visible = True
        elif not should_show and self._manual_thr_visible:
            self.cancel_manual_thr_edit()
            self.manual_thr_box.pack_forget()
            self._manual_thr_visible = False

    def _on_descriptor_changed(self, _event: tk.Event | None = None) -> None:
        if self.analysis_result is not None and not self._is_analyzing:
            self._refresh_status_summary(
                "Дескриптор изменён — нажмите «▶ Запустить анализ» для пересчёта признаков"
            )
        else:
            self._refresh_status_summary("Готово к работе")

    def _on_criterion_changed(self, _event: tk.Event | None = None) -> None:
        self._sync_alpha_slider_state()
        self.recompute_current_results()

    def _on_threshold_method_changed(self, _event: tk.Event | None = None) -> None:
        self._sync_manual_threshold_visibility()
        self.recompute_current_results()

    def _on_alpha_slider_moved(self, raw_val: str) -> None:
        val = round(min(max(0.1, float(raw_val)), 0.9), 2)
        self.alpha_val_var.set(f"{val:.2f}")
        if not self._suppress_trace_recompute:
            self._schedule_instant_recompute()

    def _on_manual_thr_slider_moved(self, raw_val: str) -> None:
        val = round(min(max(0.1, float(raw_val)), 0.9), 2)
        self.manual_thr_val_var.set(f"{val:.2f}")
        if not self._suppress_trace_recompute:
            self._schedule_instant_recompute()

    def _schedule_instant_recompute(self) -> None:
        if self.analysis_result is None or self._is_analyzing:
            return
        if self._recompute_after_id is not None:
            try:
                self.root.after_cancel(self._recompute_after_id)
            except tk.TclError:
                pass
        self._recompute_after_id = self.root.after(
            self.SLIDER_DEBOUNCE_MS, self._flush_instant_recompute
        )

    def _flush_instant_recompute(self) -> None:
        if self._recompute_after_id is not None:
            try:
                self.root.after_cancel(self._recompute_after_id)
            except tk.TclError:
                pass
            self._recompute_after_id = None
        self.recompute_current_results()

    def recompute_current_results(self) -> GalleryAnalysisResult | None:
        """Мгновенно пересчитывает оценки S и порог T без повторного запуска SIFT/ONNX."""
        if self.analysis_result is None or self._is_analyzing:
            return None
        config = self.build_pipeline_config()
        updated = self.pipeline.recompute_scores_and_threshold(self.analysis_result, config)
        self._apply_analysis_result(updated, preserve_selection=True, status_prefix="Пересчитано")
        return updated

    # ------------------------------------------------------------------
    # Загрузка эталона (Query), модальный редактор ROI и папка галереи
    # ------------------------------------------------------------------

    def select_query_dialog(self) -> None:
        if self._is_analyzing:
            return
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_EXTENSIONS)
        chosen = filedialog.askopenfilename(
            parent=self.root,
            title="Выберите эталонное изображение объекта (Query)",
            filetypes=[("Изображения", patterns), ("Все файлы", "*.*")],
        )
        if chosen:
            self.load_query_image(Path(chosen))

    def load_query_image(
        self,
        image_path: Path | str,
        roi: tuple[int, int, int, int] | None = None,
    ) -> QueryPrepared:
        """Загружает и сегментирует эталонное изображение через pipeline.prepare_query."""
        path = Path(image_path)
        prepared = self.pipeline.prepare_query(path, roi=roi)
        is_different_file = (
            self.current_query is None or Path(self.current_query.image_path) != Path(prepared.image_path)
        )
        self.current_query = prepared
        self.query_panel.set_query(prepared)

        if is_different_file and self.analysis_result is not None:
            self._clear_analysis_display()
            self._refresh_status_summary(f"Эталон загружен: {path.name} — запустите анализ")
        elif self.analysis_result is not None:
            self._refresh_status_summary("ROI эталона обновлён — нажмите «▶ Запустить анализ»")
        else:
            self._refresh_status_summary(f"Эталон загружен: {path.name}")
        return prepared

    def open_roi_editor(self) -> ROIEditor | None:
        """Открывает модальное окно редактирования ROI по клику на превью эталона."""
        if self.current_query is None or self._is_analyzing:
            return None
        if self.active_roi_editor is not None and self.active_roi_editor.winfo_exists():
            self.active_roi_editor.focus_set()
            return self.active_roi_editor

        initial_roi = self.current_query.bbox
        editor = ROIEditor(
            parent=self.root,
            image_rgb=self.current_query.image_rgb,
            initial_roi=initial_roi,
            on_apply=self.apply_manual_roi,
            on_reset=self.reset_query_roi,
        )
        self.active_roi_editor = editor
        return editor

    def apply_manual_roi(self, roi: tuple[int, int, int, int]) -> QueryPrepared | None:
        if self.current_query is None:
            return None
        return self.load_query_image(self.current_query.image_path, roi=roi)

    def reset_query_roi(self) -> QueryPrepared | None:
        if self.current_query is None:
            return None
        return self.load_query_image(self.current_query.image_path, roi=None)

    def select_gallery_dialog(self) -> None:
        if self._is_analyzing:
            return
        chosen = filedialog.askdirectory(
            parent=self.root,
            title="Выберите директорию с изображениями галереи",
        )
        if chosen:
            self.load_gallery_dir(Path(chosen))

    def load_gallery_dir(self, folder_path: Path | str) -> list[Path]:
        """Сканирует выбранную папку галереи через list_gallery_images."""
        folder = Path(folder_path)
        paths = list_gallery_images(folder)
        self.gallery_dir = folder
        self.gallery_paths = list(paths)

        short_name = folder.name if len(folder.name) <= 18 else folder.name[:15] + "..."
        self.gallery_btn_var.set(f"{short_name} ({len(self.gallery_paths)})...")

        self._clear_analysis_display()
        self.results_panel.clear_thumbnail_cache()
        self.results_panel.set_gallery_preview(self.gallery_paths)
        self._refresh_status_summary(f"Найдено фото в галерее: {len(self.gallery_paths)}")
        return self.gallery_paths

    # ------------------------------------------------------------------
    # Потокобезопасный запуск и отмена анализа галереи
    # ------------------------------------------------------------------

    @property
    def is_analyzing(self) -> bool:
        return self._is_analyzing

    def toggle_analysis(self) -> None:
        if self._is_analyzing:
            self.cancel_analysis()
        else:
            self.start_analysis()

    def start_analysis(self) -> bool:
        """Запускает расчёт сходства в фоновом потоке threading.Thread."""
        if self._is_analyzing:
            return False

        if self.current_query is None:
            self._notify_warning(
                "Эталон не выбран",
                "Сначала загрузите эталонное изображение объекта («Загрузить эталон...»).",
            )
            return False

        if self.gallery_dir is None or not self.gallery_paths:
            self._notify_warning(
                "Галерея пуста или не выбрана",
                "Выберите директорию галереи, содержащую поддерживаемые изображения.",
            )
            return False

        config = self.build_pipeline_config()
        self._cancel_event = threading.Event()
        self._worker_queue = queue.Queue()
        self._is_analyzing = True

        self._set_controls_analyzing_state(True)
        self.progress_var.set(0.0)
        self._refresh_status_summary(f"Запуск анализа ({len(self.gallery_paths)} кадров)...")

        query_snapshot = self.current_query
        gallery_snapshot = list(self.gallery_paths)
        cancel_ev = self._cancel_event
        work_q = self._worker_queue

        self._worker_thread = threading.Thread(
            target=self._analysis_worker_entry,
            args=(query_snapshot, gallery_snapshot, config, cancel_ev, work_q),
            daemon=True,
            name="SimilarityGalleryWorker",
        )
        self._worker_thread.start()
        self._schedule_queue_poll()
        return True

    def cancel_analysis(self) -> None:
        if self._is_analyzing:
            self._cancel_event.set()
            self._refresh_status_summary("Остановка расчёта...")

    def _analysis_worker_entry(
        self,
        query: QueryPrepared,
        gallery_paths: list[Path],
        config: PipelineConfig,
        cancel_event: threading.Event,
        out_queue: queue.Queue[tuple[Any, ...]],
    ) -> None:
        """Фоновый поток расчёта: никаких обращений к виджетам tkinter."""

        def _progress_cb(current: int, total: int, filename: str) -> None:
            out_queue.put(("progress", int(current), int(total), str(filename)))

        try:
            result = self.pipeline.analyze_gallery(
                query,
                gallery_paths,
                config=config,
                progress_callback=_progress_cb,
                cancel_event=cancel_event,
            )
            if cancel_event.is_set():
                out_queue.put(("cancelled", result))
            else:
                out_queue.put(("done", result))
        except Exception as exc:
            if cancel_event.is_set():
                out_queue.put(("cancelled", None))
            else:
                out_queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _schedule_queue_poll(self) -> None:
        self._poll_after_id = self.root.after(self.POLL_INTERVAL_MS, self._poll_worker_queue)

    def _poll_worker_queue(self) -> None:
        self._poll_after_id = None
        while True:
            try:
                msg = self._worker_queue.get_nowait()
            except queue.Empty:
                break

            kind = msg[0]
            if kind == "progress":
                _, current, total, filename = msg
                pct = (current / max(1, total)) * 100.0
                self.progress_var.set(min(100.0, max(0.0, pct)))
                self._refresh_status_summary(f"Обработка {current}/{total}: {filename}")
            elif kind == "done":
                _, result = msg
                self._is_analyzing = False
                self._set_controls_analyzing_state(False)
                self.progress_var.set(100.0)
                self._apply_analysis_result(result, preserve_selection=False, status_prefix="Анализ завершён")
            elif kind == "cancelled":
                self._is_analyzing = False
                self._set_controls_analyzing_state(False)
                self.progress_var.set(0.0)
                self._refresh_status_summary("Анализ отменён пользователем")
            elif kind == "error":
                _, err_text = msg
                self._is_analyzing = False
                self._set_controls_analyzing_state(False)
                self.progress_var.set(0.0)
                self._refresh_status_summary(f"Ошибка анализа: {err_text}")
                self._notify_error("Ошибка при анализе галереи", err_text)

        if self._is_analyzing:
            self._schedule_queue_poll()

    def _set_controls_analyzing_state(self, analyzing: bool) -> None:
        if analyzing:
            self.cancel_alpha_edit()
            self.cancel_manual_thr_edit()
            self.btn_run.configure(text="⏹ Отмена", style="Danger.TButton")
            for w in (
                self.btn_select_gallery,
                self.descriptor_combo,
                self.criterion_combo,
                self.threshold_combo,
                self.query_panel.btn_load_query,
                self.query_panel.btn_reset_roi,
            ):
                w.state(["disabled"])
            self.alpha_scale.state(["disabled"])
            self.manual_thr_scale.state(["disabled"])
            self.alpha_val_label.configure(cursor="arrow", fg="#94A3B8", bg="#F8FAFC")
            self.manual_thr_val_label.configure(cursor="arrow", fg="#94A3B8", bg="#F8FAFC")
        else:
            self.btn_run.configure(text="▶ Запустить анализ", style="Primary.TButton")
            for w in (
                self.btn_select_gallery,
                self.query_panel.btn_load_query,
                self.query_panel.btn_reset_roi,
            ):
                w.state(["!disabled"])
            for combo in (self.descriptor_combo, self.criterion_combo, self.threshold_combo):
                combo.configure(state="readonly")
            self._sync_alpha_slider_state()
            self.manual_thr_scale.state(["!disabled"])
            self.manual_thr_val_label.configure(cursor="hand2", fg="#B91C1C", bg="#FEE2E2")
            self._sync_export_buttons_state()

    # ------------------------------------------------------------------
    # Отображение результатов, выбор карточки и рендер инспектора
    # ------------------------------------------------------------------

    def _clear_analysis_display(self) -> None:
        self.analysis_result = None
        self.selected_item_path = None
        self.relevant_counter_var.set(f"Релев.: 0 / {len(self.gallery_paths)}")
        self.chart_panel.set_analysis_result(None)
        self.inspector_panel.set_item(None, None)
        self.results_panel.set_analysis_result(None)
        self.timing_text_var.set("Ср. время: — мс/кадр · Итого: — с")
        self._sync_export_buttons_state()

    def _apply_analysis_result(
        self,
        result: GalleryAnalysisResult,
        preserve_selection: bool = False,
        status_prefix: str = "Готово",
    ) -> None:
        self.analysis_result = result
        total_n = len(result.items)
        rel_k = sum(1 for it in result.items if it.is_relevant)
        self.relevant_counter_var.set(f"Релев.: {rel_k} / {total_n}")

        # Определяем выбранный элемент (сохраняем прежний или берём топ-1 по оценке S)
        chosen_path: Path | None = None
        if preserve_selection and self.selected_item_path is not None:
            if any(Path(it.image_path) == self.selected_item_path for it in result.items):
                chosen_path = self.selected_item_path
        if chosen_path is None and result.items:
            best_item = max(result.items, key=lambda it: (float(it.score), -result.items.index(it)))
            chosen_path = Path(best_item.image_path)

        self.selected_item_path = chosen_path
        self.results_panel.set_analysis_result(result, selected_path=chosen_path)
        self.chart_panel.set_analysis_result(result, selected_path=chosen_path)
        self._update_inspector_for_path(chosen_path)

        self.timing_text_var.set(
            f"Ср. время: {result.mean_frame_ms:.1f} мс/кадр · Итого: {result.total_elapsed_sec:.2f} с"
        )
        self._refresh_status_summary(f"{status_prefix} (релевантных: {rel_k} из {total_n})")
        self._sync_export_buttons_state()

    def _select_item(self, item_path: Path, from_chart: bool = False) -> None:
        path = Path(item_path)
        self.selected_item_path = path
        if from_chart:
            # Если текущий фильтр скрывает выбранный на графике кадр, переключаем на «Все»
            if self.analysis_result is not None and path not in self.results_panel.card_widgets:
                self.results_panel.set_filter_mode("all")
            self.results_panel.set_selected_path(path, scroll_into_view=True)
        else:
            self.chart_panel.set_selected_path(path)
        self._update_inspector_for_path(path)

    def _update_inspector_for_path(self, item_path: Path | None) -> None:
        if self.analysis_result is None or item_path is None:
            self.inspector_panel.set_item(None, None)
            return
        frame_res = next(
            (it for it in self.analysis_result.items if Path(it.image_path) == Path(item_path)),
            None,
        )
        self.inspector_panel.set_item(self.analysis_result.query, frame_res)

    def _render_inspector_image(
        self,
        query: QueryPrepared,
        frame_result: FrameResult,
        mode: str,
    ) -> np.ndarray:
        descriptor = (
            self.analysis_result.config.descriptor
            if self.analysis_result is not None
            else DESCRIPTOR_UI_TO_CODE.get(self.descriptor_var.get(), "SIFT")
        )
        return self.pipeline.render_match_visualization(
            query,
            frame_result,
            mode=mode,
            descriptor=descriptor,
        )

    # ------------------------------------------------------------------
    # Экспорт результатов: CSV, копирование релевантных фото, PNG графика
    # ------------------------------------------------------------------

    def _sync_export_buttons_state(self) -> None:
        has_results = self.analysis_result is not None and len(self.analysis_result.items) > 0
        state_flag = ["!disabled"] if has_results and not self._is_analyzing else ["disabled"]
        for btn in (self.btn_export_csv, self.btn_copy_relevant, self.btn_export_png):
            btn.state(state_flag)

    def export_csv(self, dest_path: Path | str | None = None) -> Path | None:
        """Экспортирует таблицу метрик по всей галерее в CSV (UTF-8)."""
        if self.analysis_result is None or not self.analysis_result.items:
            self._notify_warning("Нет данных для экспорта", "Сначала выполните анализ галереи.")
            return None

        if dest_path is None:
            chosen = filedialog.asksaveasfilename(
                parent=self.root,
                title="Сохранить таблицу метрик в CSV",
                defaultextension=".csv",
                initialfile="similarity_results.csv",
                filetypes=[("CSV таблица", "*.csv"), ("Все файлы", "*.*")],
            )
            if not chosen:
                return None
            out_path = Path(chosen)
        else:
            out_path = Path(dest_path)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        thr = self.analysis_result.threshold_result
        ranked = sorted(
            self.analysis_result.items,
            key=lambda it: (-float(it.score), it.filename.lower()),
        )

        fieldnames = [
            "rank",
            "filename",
            "image_path",
            "score",
            "score_pct",
            "s_loc",
            "s_glob",
            "num_inliers",
            "num_good_matches",
            "homography_valid",
            "is_relevant",
            "status",
            "threshold",
            "threshold_method",
            "is_bimodal",
            "elapsed_ms",
        ]
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank_idx, item in enumerate(ranked, start=1):
                writer.writerow(
                    {
                        "rank": rank_idx,
                        "filename": item.filename,
                        "image_path": str(item.image_path),
                        "score": f"{item.score:.6f}",
                        "score_pct": f"{item.score * 100.0:.2f}",
                        "s_loc": f"{item.s_loc:.6f}",
                        "s_glob": f"{item.s_glob:.6f}",
                        "num_inliers": item.num_inliers,
                        "num_good_matches": item.num_good_matches,
                        "homography_valid": item.homography_valid,
                        "is_relevant": item.is_relevant,
                        "status": "Релевантно" if item.is_relevant else "Шум",
                        "threshold": f"{thr.threshold:.6f}",
                        "threshold_method": thr.method,
                        "is_bimodal": thr.is_bimodal,
                        "elapsed_ms": f"{item.elapsed_ms:.2f}",
                    }
                )

        self._refresh_status_summary(f"Экспортирован CSV: {out_path.name}")
        return out_path

    def copy_relevant_images(self, dest_dir: Path | str | None = None) -> list[Path]:
        """Копирует отобранные релевантные изображения в целевую директорию."""
        if self.analysis_result is None:
            self._notify_warning("Нет данных", "Сначала выполните анализ галереи.")
            return []

        relevant_items = [it for it in self.analysis_result.items if it.is_relevant]
        if not relevant_items:
            self._notify_warning(
                "Нет релевантных изображений",
                "По текущему порогу релевантные изображения не обнаружены (0 файлов).",
            )
            return []

        if dest_dir is None:
            chosen = filedialog.askdirectory(
                parent=self.root,
                title="Выберите папку для копирования релевантных изображений",
            )
            if not chosen:
                return []
            target_dir = Path(chosen)
        else:
            target_dir = Path(dest_dir)

        target_dir.mkdir(parents=True, exist_ok=True)
        copied: list[Path] = []
        used_names: set[str] = set()

        for item in relevant_items:
            src = Path(item.image_path)
            if not src.exists():
                continue
            candidate_name = src.name
            if candidate_name.lower() in used_names:
                idx = 1
                while f"{src.stem}_{idx}{src.suffix}".lower() in used_names:
                    idx += 1
                candidate_name = f"{src.stem}_{idx}{src.suffix}"
            used_names.add(candidate_name.lower())
            dst = target_dir / candidate_name
            shutil.copy2(src, dst)
            copied.append(dst)

        self._refresh_status_summary(f"Скопировано релевантных файлов: {len(copied)} -> {target_dir.name}")
        return copied

    def export_chart_png(self, dest_path: Path | str | None = None) -> Path | None:
        """Сохраняет текущую диаграмму сходства в PNG."""
        if self.analysis_result is None or not self.analysis_result.items:
            self._notify_warning("Нет графика для сохранения", "Сначала выполните анализ галереи.")
            return None

        if dest_path is None:
            chosen = filedialog.asksaveasfilename(
                parent=self.root,
                title="Сохранить диаграмму сходства в PNG",
                defaultextension=".png",
                initialfile="similarity_diagram.png",
                filetypes=[("PNG изображение", "*.png"), ("Все файлы", "*.*")],
            )
            if not chosen:
                return None
            out_path = Path(chosen)
        else:
            out_path = Path(dest_path)

        saved = self.chart_panel.save_png(out_path)
        self._refresh_status_summary(f"График сохранён: {saved.name}")
        return saved

    # ------------------------------------------------------------------
    # Вспомогательные методы статуса, уведомлений и завершения
    # ------------------------------------------------------------------

    def _refresh_status_summary(self, status: str) -> None:
        descriptor = DESCRIPTOR_UI_TO_CODE.get(self.descriptor_var.get(), "SIFT")
        folder_name = self.gallery_dir.name if self.gallery_dir is not None else "папка не выбрана"
        self.status_text_var.set(f"{status}  ·  {descriptor}  ·  {folder_name}")

    def _notify_warning(self, title: str, message: str) -> None:
        self._refresh_status_summary(message)
        if self.show_dialogs:
            messagebox.showwarning(title, message, parent=self.root)

    def _notify_error(self, title: str, message: str) -> None:
        if self.show_dialogs:
            messagebox.showerror(title, message, parent=self.root)

    def close(self) -> None:
        if self._is_analyzing:
            self._cancel_event.set()
        for after_id in (self._poll_after_id, self._recompute_after_id, self._sash_after_id):
            if after_id is not None:
                try:
                    self.root.after_cancel(after_id)
                except tk.TclError:
                    pass
        self._poll_after_id = None
        self._recompute_after_id = None
        self._sash_after_id = None
        try:
            idle_id = getattr(self.chart_panel.canvas, "_idle_draw_id", None)
            if idle_id is not None:
                self.root.after_cancel(idle_id)
        except tk.TclError:
            pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GUI-приложение автоматического отбора релевантных изображений объекта."
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Инициализировать главное окно в скрытом режиме, проверить виджеты и завершиться с кодом 0.",
    )
    args = parser.parse_args(argv)

    root = tk.Tk()
    if args.self_check:
        root.withdraw()
        app = SimilarityApp(root, show_dialogs=False)
        root.update_idletasks()
        app.close()
        return 0

    _app = SimilarityApp(root, show_dialogs=True)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
