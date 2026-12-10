"""Виджеты рабочей области GUI: блок эталона, список карточек результатов и детальный инспектор.

Реализует спецификацию docs/gui_spec.md (разделы 2.2 и 2.3.2):
- QueryPanel: крупный предпросмотр эталона (~210 px), индикатор сегментации, клик ЛКМ -> ROIEditor,
  переключатель «Оригинал / Маска объекта», кнопки «Загрузить эталон...» и «Сбросить ROI»;
- ResultsListPanel: прокручиваемый список карточек с миниатюрами (PIL + ImageTk.PhotoImage с удержанием ссылок),
  фильтрами «Все / Релевантные / Шум», сортировкой, разделительной линией порога и баннером унимодальности;
- DetailInspectorPanel: детальный просмотр выбранного кадра («Проекция / Инлайеры / Пара») и плашка метрик.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING, Callable

import numpy as np
from PIL import Image, ImageOps, ImageTk

if TYPE_CHECKING:
    from src.core.pipeline import FrameResult, GalleryAnalysisResult, QueryPrepared


SORT_OPTIONS: tuple[str, ...] = (
    "По S (убыв.)",
    "По S_loc",
    "По S_glob",
    "По имени",
)

UNIMODAL_BANNER_TEXT = "Целевой объект не обнаружен: распределение оценок унимодально"


def _fit_pil_image(pil_img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    """Масштабирует изображение с сохранением пропорций под заданный прямоугольник."""
    max_w = max(16, int(max_w))
    max_h = max(16, int(max_h))
    src_w, src_h = pil_img.size
    if src_w <= 0 or src_h <= 0:
        return Image.new("RGB", (max_w, max_h), (30, 41, 59))
    scale = min(max_w / src_w, max_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    return pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)


# ======================================================================
# 1. Крупный блок эталонного изображения (QueryPanel)
# ======================================================================


class QueryPanel(ttk.Frame):
    """Панель эталонного изображения (Query) в верхней части левой колонки."""

    PREVIEW_HEIGHT = 260

    def __init__(
        self,
        parent: tk.Misc,
        on_load_query: Callable[[], None] | None = None,
        on_open_roi_editor: Callable[[], None] | None = None,
        on_reset_roi: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent, style="Card.TFrame")
        self._on_load_query = on_load_query
        self._on_open_roi_editor = on_open_roi_editor
        self._on_reset_roi = on_reset_roi

        self._query: QueryPrepared | None = None
        self.view_mode: str = "original"  # "original" | "mask"
        self._preview_photo: ImageTk.PhotoImage | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        # Заголовок с именем файла и бейджем режима сегментации
        header = tk.Frame(self, bg="#FFFFFF", padx=10, pady=6)
        header.pack(side=tk.TOP, fill=tk.X)

        self.title_var = tk.StringVar(value="ЭТАЛОН (QUERY): не выбран")
        self.title_lbl = tk.Label(
            header,
            textvariable=self.title_var,
            font=("Segoe UI", 9, "bold"),
            bg="#FFFFFF",
            fg="#0F172A",
            anchor="w",
        )
        self.title_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.roi_mode_var = tk.StringVar(value="Нет эталона")
        self.roi_mode_badge = tk.Label(
            header,
            textvariable=self.roi_mode_var,
            font=("Segoe UI", 8, "bold"),
            bg="#F1F5F9",
            fg="#475569",
            padx=8,
            pady=2,
        )
        self.roi_mode_badge.pack(side=tk.RIGHT)

        # Нижняя панель переключателя «Оригинал / Маска объекта» и кнопок загрузки/сброса ROI
        # Пакуем до холста, чтобы кнопки не обрезались при изменении размера панели перетягиванием
        controls = tk.Frame(self, bg="#FFFFFF", padx=10, pady=4)
        controls.pack(side=tk.BOTTOM, fill=tk.X, pady=(0, 4))

        toggle_box = tk.Frame(controls, bg="#F1F5F9", padx=2, pady=2)
        toggle_box.pack(side=tk.LEFT)

        self.btn_view_orig = tk.Button(
            toggle_box,
            text="Оригинал",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=3,
            cursor="hand2",
            command=lambda: self.set_view_mode("original"),
        )
        self.btn_view_orig.pack(side=tk.LEFT, padx=(0, 2))

        self.btn_view_mask = tk.Button(
            toggle_box,
            text="Маска объекта",
            font=("Segoe UI", 8),
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=3,
            cursor="hand2",
            command=lambda: self.set_view_mode("mask"),
        )
        self.btn_view_mask.pack(side=tk.LEFT)

        self.btn_load_query = ttk.Button(
            controls,
            text="Загрузить эталон...",
            command=self._trigger_load_query,
        )
        self.btn_load_query.pack(side=tk.RIGHT)

        self.btn_reset_roi = ttk.Button(
            controls,
            text="Сбросить ROI",
            command=self._trigger_reset_roi,
        )
        # По спецификации кнопка «Сбросить ROI» отображается только при ручном ROI
        self._reset_roi_visible: bool = False

        # Крупное растягиваемое превью эталона (меняется при перетягивании разделителя)
        preview_wrap = tk.Frame(self, bg="#0F172A", padx=1, pady=1)
        preview_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))

        self.preview_canvas = tk.Canvas(
            preview_wrap,
            height=self.PREVIEW_HEIGHT,
            bg="#1E293B",
            highlightthickness=0,
            cursor="arrow",
        )
        self.preview_canvas.pack(fill=tk.BOTH, expand=True)
        self.preview_canvas.bind("<Configure>", lambda _e: self._redraw_preview())
        self.preview_canvas.bind("<Button-1>", self._handle_preview_click)

        self._sync_view_buttons()
        self._redraw_preview()

    def _sync_view_buttons(self) -> None:
        if self.view_mode == "original":
            self.btn_view_orig.configure(bg="#2563EB", fg="#FFFFFF", font=("Segoe UI", 8, "bold"))
            self.btn_view_mask.configure(bg="#F1F5F9", fg="#475569", font=("Segoe UI", 8))
        else:
            self.btn_view_orig.configure(bg="#F1F5F9", fg="#475569", font=("Segoe UI", 8))
            self.btn_view_mask.configure(bg="#2563EB", fg="#FFFFFF", font=("Segoe UI", 8, "bold"))

    def set_view_mode(self, mode: str) -> None:
        if mode not in ("original", "mask"):
            raise ValueError(f"Недопустимый режим просмотра эталона: {mode!r}")
        if self.view_mode != mode:
            self.view_mode = mode
            self._sync_view_buttons()
            self._redraw_preview()

    def set_query(self, query: QueryPrepared | None) -> None:
        self._query = query
        if query is None:
            self.title_var.set("ЭТАЛОН (QUERY): не выбран")
            self.roi_mode_var.set("Нет эталона")
            self.roi_mode_badge.configure(bg="#F1F5F9", fg="#475569")
            self.preview_canvas.configure(cursor="arrow")
            self._set_reset_roi_visibility(False)
        else:
            fname = Path(query.image_path).name
            if len(fname) > 30:
                fname = fname[:27] + "..."
            self.title_var.set(f"ЭТАЛОН (QUERY): {fname}")
            if query.roi_mode == "manual":
                self.roi_mode_var.set("ROI: задан вручную")
                self.roi_mode_badge.configure(bg="#FEF3C7", fg="#B45309")
                self._set_reset_roi_visibility(True)
            else:
                self.roi_mode_var.set("Авто (GrabCut)")
                self.roi_mode_badge.configure(bg="#DCFCE7", fg="#15803D")
                self._set_reset_roi_visibility(False)
            self.preview_canvas.configure(cursor="hand2")
        self._redraw_preview()

    @property
    def is_reset_roi_visible(self) -> bool:
        return self._reset_roi_visible

    def _set_reset_roi_visibility(self, visible: bool) -> None:
        if visible and not self._reset_roi_visible:
            self.btn_reset_roi.pack(side=tk.RIGHT, padx=(0, 6))
            self._reset_roi_visible = True
        elif not visible and self._reset_roi_visible:
            self.btn_reset_roi.pack_forget()
            self._reset_roi_visible = False

    def _redraw_preview(self) -> None:
        self.preview_canvas.delete("all")
        cw = int(self.preview_canvas.winfo_width())
        ch = int(self.preview_canvas.winfo_height())
        if cw <= 10:
            cw = 460
        if ch <= 10:
            ch = self.PREVIEW_HEIGHT

        if self._query is None:
            self.preview_canvas.create_text(
                cw // 2,
                ch // 2 - 8,
                text="Нажмите «Загрузить эталон...» для выбора изображения объекта",
                fill="#94A3B8",
                font=("Segoe UI", 9),
                width=max(200, cw - 36),
                justify=tk.CENTER,
            )
            self.preview_canvas.create_text(
                cw // 2,
                ch // 2 + 18,
                text="После загрузки кликните по фото для ручного уточнения ROI",
                fill="#64748B",
                font=("Segoe UI", 8),
            )
            return

        src_arr = (
            self._query.masked_preview_rgb
            if self.view_mode == "mask" and self._query.masked_preview_rgb is not None
            else self._query.image_rgb
        )
        pil_img = Image.fromarray(np.ascontiguousarray(src_arr, dtype=np.uint8), mode="RGB")
        avail_w = max(40, cw - 12)
        avail_h = max(40, ch - 26)
        fitted = _fit_pil_image(pil_img, avail_w, avail_h)
        self._preview_photo = ImageTk.PhotoImage(fitted)

        img_x = (cw - fitted.width) // 2
        img_y = max(4, (ch - 20 - fitted.height) // 2)
        self.preview_canvas.create_image(img_x, img_y, anchor=tk.NW, image=self._preview_photo)

        # Отображаем контур bbox/ROI поверх оригинала
        if self.view_mode == "original" and self._query.bbox is not None:
            src_h, src_w = src_arr.shape[:2]
            if src_w > 0 and src_h > 0:
                bx, by, bw, bh = self._query.bbox
                sx = fitted.width / src_w
                sy = fitted.height / src_h
                rx0 = img_x + bx * sx
                ry0 = img_y + by * sy
                rx1 = img_x + (bx + bw) * sx
                ry1 = img_y + (by + bh) * sy
                color = "#F59E0B" if self._query.roi_mode == "manual" else "#22C55E"
                dash = () if self._query.roi_mode == "manual" else (4, 3)
                self.preview_canvas.create_rectangle(
                    rx0, ry0, rx1, ry1, outline=color, width=2, dash=dash
                )

        # Плашка-подсказка внизу превью
        self.preview_canvas.create_rectangle(
            0, ch - 20, cw, ch, fill="#0F172A", outline=""
        )
        self.preview_canvas.create_text(
            cw // 2,
            ch - 10,
            text="Клик ЛКМ по фото — редактировать область объекта (ROI)",
            fill="#CBD5E1",
            font=("Segoe UI", 8),
        )

    def _handle_preview_click(self, _event: tk.Event) -> None:
        if self._query is not None and self._on_open_roi_editor is not None:
            self._on_open_roi_editor()

    def _trigger_load_query(self) -> None:
        if self._on_load_query is not None:
            self._on_load_query()

    def _trigger_reset_roi(self) -> None:
        if self._on_reset_roi is not None:
            self._on_reset_roi()


# ======================================================================
# 2. Прокручиваемый список карточек результатов (ResultsListPanel)
# ======================================================================


class ResultsListPanel(ttk.Frame):
    """Панель фильтрации, сортировки и карточек результатов поиска по галерее."""

    THUMB_SIZE = (58, 58)

    def __init__(
        self,
        parent: tk.Misc,
        on_select_item: Callable[[Path], None] | None = None,
    ) -> None:
        super().__init__(parent, style="Card.TFrame")
        self._on_select_item = on_select_item

        self._analysis: GalleryAnalysisResult | None = None
        self._preview_gallery_paths: list[Path] = []
        self.filter_mode: str = "all"  # "all" | "relevant" | "noise"
        self._selected_path: Path | None = None

        # Удержание ссылок на ImageTk.PhotoImage, чтобы сборщик мусора их не удалил
        self._thumb_cache: dict[Path, ImageTk.PhotoImage] = {}
        self._active_photos: list[ImageTk.PhotoImage] = []

        # Виджеты карточек для выделения, прокрутки и автотестов
        self.card_widgets: dict[Path, tk.Frame] = {}
        self.visible_items: list[FrameResult] = []
        self.threshold_divider_widget: tk.Frame | None = None
        self.unimodal_banner_visible: bool = False

        self._build_ui()

    def _build_ui(self) -> None:
        # Верхняя панель фильтров и сортировки
        toolbar = tk.Frame(self, bg="#FFFFFF", padx=8, pady=6)
        toolbar.pack(side=tk.TOP, fill=tk.X)

        filter_box = tk.Frame(toolbar, bg="#F1F5F9", padx=2, pady=2)
        filter_box.pack(side=tk.LEFT)

        self.btn_filter_all = tk.Button(
            filter_box,
            text="Все (0)",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            bd=0,
            padx=7,
            pady=3,
            cursor="hand2",
            command=lambda: self.set_filter_mode("all"),
        )
        self.btn_filter_all.pack(side=tk.LEFT, padx=(0, 2))

        self.btn_filter_rel = tk.Button(
            filter_box,
            text="Релевантные (0)",
            font=("Segoe UI", 8),
            relief=tk.FLAT,
            bd=0,
            padx=7,
            pady=3,
            cursor="hand2",
            command=lambda: self.set_filter_mode("relevant"),
        )
        self.btn_filter_rel.pack(side=tk.LEFT, padx=(0, 2))

        self.btn_filter_noise = tk.Button(
            filter_box,
            text="Шум (0)",
            font=("Segoe UI", 8),
            relief=tk.FLAT,
            bd=0,
            padx=7,
            pady=3,
            cursor="hand2",
            command=lambda: self.set_filter_mode("noise"),
        )
        self.btn_filter_noise.pack(side=tk.LEFT)

        self.sort_var = tk.StringVar(value=SORT_OPTIONS[0])
        self.sort_combo = ttk.Combobox(
            toolbar,
            textvariable=self.sort_var,
            values=list(SORT_OPTIONS),
            state="readonly",
            width=13,
        )
        self.sort_combo.pack(side=tk.RIGHT)
        self.sort_combo.bind("<<ComboboxSelected>>", lambda _e: self.refresh_cards())

        # Информационный баннер при унимодальном распределении («пустой» галерее)
        self.unimodal_banner = tk.Frame(
            self,
            bg="#FEF3C7",
            padx=10,
            pady=7,
            highlightthickness=1,
            highlightbackground="#F59E0B",
        )
        self.unimodal_banner_label = tk.Label(
            self.unimodal_banner,
            text=f"⚠ {UNIMODAL_BANNER_TEXT}",
            font=("Segoe UI", 8, "bold"),
            bg="#FEF3C7",
            fg="#92400E",
            anchor="w",
            justify=tk.LEFT,
            wraplength=420,
        )
        self.unimodal_banner_label.pack(fill=tk.X)

        # Контейнер прокручиваемого списка карточек
        self.list_container = tk.Frame(self, bg="#F8FAFC")
        self.list_container.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        self.scroll_canvas = tk.Canvas(
            self.list_container,
            bg="#F8FAFC",
            highlightthickness=0,
        )
        self.scrollbar = ttk.Scrollbar(
            self.list_container,
            orient=tk.VERTICAL,
            command=self.scroll_canvas.yview,
        )
        self.scroll_canvas.configure(yscrollcommand=self.scrollbar.set)

        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.cards_inner = tk.Frame(self.scroll_canvas, bg="#F8FAFC")
        self._inner_window_id = self.scroll_canvas.create_window(
            (0, 0), window=self.cards_inner, anchor=tk.NW
        )

        self.cards_inner.bind("<Configure>", self._on_inner_configure)
        self.scroll_canvas.bind("<Configure>", self._on_canvas_configure)
        self.scroll_canvas.bind("<Enter>", self._bind_mousewheel)
        self.scroll_canvas.bind("<Leave>", self._unbind_mousewheel)

        self._sync_filter_buttons()
        self._render_placeholder()

    def _on_inner_configure(self, _event: tk.Event) -> None:
        self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        if event.width > 10:
            self.scroll_canvas.itemconfigure(self._inner_window_id, width=event.width)

    def _bind_mousewheel(self, _event: tk.Event) -> None:
        self.scroll_canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _unbind_mousewheel(self, _event: tk.Event) -> None:
        self.scroll_canvas.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event: tk.Event) -> None:
        # Не прокручиваем список, если открыто модальное окно с grab_set()
        top = self.winfo_toplevel()
        grab_win = self.grab_current()
        if grab_win is not None and grab_win is not top:
            return
        if event.delta:
            steps = -int(event.delta / 120) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
            self.scroll_canvas.yview_scroll(steps, "units")

    # ------------------------------------------------------------------
    # Управление данными, фильтрацией и сортировкой
    # ------------------------------------------------------------------

    def clear_thumbnail_cache(self) -> None:
        self._thumb_cache.clear()

    def set_gallery_preview(self, image_paths: list[Path]) -> None:
        """Отображает сводку по выбранной папке галереи до запуска анализа."""
        self._analysis = None
        self._preview_gallery_paths = [Path(p) for p in image_paths]
        self._selected_path = None
        self._set_unimodal_banner(False)
        n = len(self._preview_gallery_paths)
        self.btn_filter_all.configure(text=f"Все ({n})")
        self.btn_filter_rel.configure(text="Релевантные (0)")
        self.btn_filter_noise.configure(text="Шум (0)")
        self._render_placeholder()

    def set_analysis_result(
        self,
        analysis: GalleryAnalysisResult | None,
        selected_path: Path | None = None,
    ) -> None:
        self._analysis = analysis
        self._selected_path = Path(selected_path) if selected_path is not None else None

        if analysis is None:
            self._set_unimodal_banner(False)
            self.btn_filter_all.configure(text="Все (0)")
            self.btn_filter_rel.configure(text="Релевантные (0)")
            self.btn_filter_noise.configure(text="Шум (0)")
            self._render_placeholder()
            return

        total_n = len(analysis.items)
        rel_k = sum(1 for it in analysis.items if it.is_relevant)
        noise_m = total_n - rel_k

        self.btn_filter_all.configure(text=f"Все ({total_n})")
        self.btn_filter_rel.configure(text=f"Релевантные ({rel_k})")
        self.btn_filter_noise.configure(text=f"Шум ({noise_m})")

        show_unimodal = (
            total_n > 0
            and not analysis.threshold_result.is_bimodal
            and analysis.threshold_result.method not in ("manual", "fixed")
        )
        self._set_unimodal_banner(show_unimodal)
        self.refresh_cards()

    def set_filter_mode(self, mode: str) -> None:
        if mode not in ("all", "relevant", "noise"):
            raise ValueError(f"Неизвестный фильтр карточек: {mode!r}")
        if self.filter_mode != mode:
            self.filter_mode = mode
            self._sync_filter_buttons()
            self.refresh_cards()

    def set_sort_mode(self, sort_label: str) -> None:
        if sort_label not in SORT_OPTIONS:
            raise ValueError(f"Неизвестный режим сортировки: {sort_label!r}")
        self.sort_var.set(sort_label)
        self.refresh_cards()

    def set_selected_path(self, selected_path: Path | None, scroll_into_view: bool = False) -> None:
        new_path = Path(selected_path) if selected_path is not None else None
        old_path = self._selected_path
        self._selected_path = new_path

        if old_path is not None and old_path in self.card_widgets:
            self._apply_card_selection_style(self.card_widgets[old_path], False)
        if new_path is not None and new_path in self.card_widgets:
            self._apply_card_selection_style(self.card_widgets[new_path], True)
            if scroll_into_view:
                self.scroll_to_path(new_path)

    def scroll_to_path(self, path: Path) -> None:
        card = self.card_widgets.get(Path(path))
        if card is None:
            return
        self.update_idletasks()
        total_h = max(1, self.cards_inner.winfo_height())
        canvas_h = max(1, self.scroll_canvas.winfo_height())
        if total_h <= canvas_h:
            return
        card_y = card.winfo_y()
        card_h = card.winfo_height()
        target_frac = max(0.0, min(1.0, (card_y - canvas_h / 2 + card_h / 2) / total_h))
        self.scroll_canvas.yview_moveto(target_frac)

    def _sync_filter_buttons(self) -> None:
        mapping = {
            "all": self.btn_filter_all,
            "relevant": self.btn_filter_rel,
            "noise": self.btn_filter_noise,
        }
        for key, btn in mapping.items():
            if key == self.filter_mode:
                btn.configure(bg="#2563EB", fg="#FFFFFF", font=("Segoe UI", 8, "bold"))
            else:
                btn.configure(bg="#F1F5F9", fg="#475569", font=("Segoe UI", 8))

    def _set_unimodal_banner(self, visible: bool) -> None:
        if visible and not self.unimodal_banner_visible:
            self.unimodal_banner.pack(
                side=tk.TOP,
                fill=tk.X,
                padx=6,
                pady=(0, 4),
                before=self.list_container,
            )
            self.unimodal_banner_visible = True
        elif not visible and self.unimodal_banner_visible:
            self.unimodal_banner.pack_forget()
            self.unimodal_banner_visible = False

    # ------------------------------------------------------------------
    # Построение карточек и разделительной линии порога
    # ------------------------------------------------------------------

    def _clear_cards_inner(self) -> None:
        for child in self.cards_inner.winfo_children():
            child.destroy()
        self.card_widgets.clear()
        self.visible_items.clear()
        self._active_photos.clear()
        self.threshold_divider_widget = None

    def _render_placeholder(self) -> None:
        self._clear_cards_inner()
        box = tk.Frame(self.cards_inner, bg="#F8FAFC", padx=16, pady=28)
        box.pack(fill=tk.BOTH, expand=True)

        if self._preview_gallery_paths:
            n = len(self._preview_gallery_paths)
            sample_names = ", ".join(p.name for p in self._preview_gallery_paths[:4])
            if n > 4:
                sample_names += f" и ещё {n - 4}..."
            msg = (
                f"Галерея загружена: {n} изображений\n"
                f"({sample_names})\n\n"
                "Загрузите эталон и нажмите «▶ Запустить анализ»."
            )
        else:
            msg = "Выберите папку галереи и эталонное изображение,\nчтобы запустить расчёт сходства."

        tk.Label(
            box,
            text=msg,
            font=("Segoe UI", 9),
            bg="#F8FAFC",
            fg="#64748B",
            justify=tk.CENTER,
        ).pack(expand=True)

    def _get_thumbnail(self, image_path: Path) -> ImageTk.PhotoImage:
        path = Path(image_path)
        cached = self._thumb_cache.get(path)
        if cached is not None:
            return cached

        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                thumb_pil = ImageOps.pad(
                    rgb,
                    self.THUMB_SIZE,
                    method=Image.Resampling.BILINEAR,
                    color=(241, 245, 249),
                )
        except Exception:
            thumb_pil = Image.new("RGB", self.THUMB_SIZE, (226, 232, 240))

        photo = ImageTk.PhotoImage(thumb_pil)
        self._thumb_cache[path] = photo
        return photo

    def _sort_items(self, items: list[FrameResult]) -> list[FrameResult]:
        sort_label = self.sort_var.get()
        if sort_label == "По S_loc":
            return sorted(items, key=lambda x: (-float(x.s_loc), -float(x.score), x.filename.lower()))
        if sort_label == "По S_glob":
            return sorted(items, key=lambda x: (-float(x.s_glob), -float(x.score), x.filename.lower()))
        if sort_label == "По имени":
            return sorted(items, key=lambda x: x.filename.lower())
        return sorted(items, key=lambda x: (-float(x.score), x.filename.lower()))

    def refresh_cards(self) -> None:
        if self._analysis is None:
            self._render_placeholder()
            return

        self._clear_cards_inner()
        items = list(self._analysis.items)
        if self.filter_mode == "relevant":
            items = [it for it in items if it.is_relevant]
        elif self.filter_mode == "noise":
            items = [it for it in items if not it.is_relevant]

        sorted_items = self._sort_items(items)
        self.visible_items = sorted_items

        if not sorted_items:
            empty_box = tk.Frame(self.cards_inner, bg="#F8FAFC", padx=16, pady=24)
            empty_box.pack(fill=tk.X)
            tk.Label(
                empty_box,
                text="Нет изображений для выбранного фильтра.",
                font=("Segoe UI", 9),
                bg="#F8FAFC",
                fg="#64748B",
            ).pack()
            self.scroll_canvas.yview_moveto(0.0)
            return

        thr = float(self._analysis.threshold_result.threshold)
        is_sorted_by_s = self.sort_var.get() == "По S (убыв.)"
        has_rel = any(it.is_relevant for it in sorted_items)
        has_noise = any(not it.is_relevant for it in sorted_items)
        divider_inserted = False

        for item in sorted_items:
            if (
                is_sorted_by_s
                and self.filter_mode == "all"
                and has_rel
                and has_noise
                and not divider_inserted
                and not item.is_relevant
            ):
                self.threshold_divider_widget = self._create_threshold_divider(thr)
                self.threshold_divider_widget.pack(fill=tk.X, padx=4, pady=5)
                divider_inserted = True

            card = self._create_card_widget(item, thr)
            card.pack(fill=tk.X, padx=4, pady=3)
            self.card_widgets[Path(item.image_path)] = card

        self.scroll_canvas.yview_moveto(0.0)

    def _create_threshold_divider(self, threshold: float) -> tk.Frame:
        row = tk.Frame(self.cards_inner, bg="#F8FAFC", pady=2)
        left_line = tk.Frame(row, bg="#DC2626", height=1)
        left_line.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 8))

        lbl = tk.Label(
            row,
            text=f"--- Порог отсечения {threshold * 100.0:.1f}% ---",
            font=("Segoe UI", 8, "bold"),
            bg="#FEE2E2",
            fg="#B91C1C",
            padx=8,
            pady=1,
        )
        lbl.pack(side=tk.LEFT)

        right_line = tk.Frame(row, bg="#DC2626", height=1)
        right_line.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 2))
        return row

    def _create_card_widget(self, item: FrameResult, threshold: float) -> tk.Frame:
        item_path = Path(item.image_path)
        is_selected = self._selected_path is not None and item_path == self._selected_path
        bg_color = "#EFF6FF" if is_selected else "#FFFFFF"
        border_color = "#2563EB" if is_selected else "#E2E8F0"

        card = tk.Frame(
            self.cards_inner,
            bg=bg_color,
            padx=7,
            pady=6,
            highlightthickness=2 if is_selected else 1,
            highlightbackground=border_color,
            highlightcolor=border_color,
            cursor="hand2",
        )
        card._bg_widgets = []  # type: ignore[attr-defined]

        # Миниатюра
        photo = self._get_thumbnail(item_path)
        self._active_photos.append(photo)
        thumb_lbl = tk.Label(card, image=photo, bg=bg_color, bd=1, relief=tk.SOLID)
        thumb_lbl.pack(side=tk.LEFT, padx=(0, 9))

        body = tk.Frame(card, bg=bg_color)
        body.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        card._bg_widgets.extend([thumb_lbl, body])  # type: ignore[attr-defined]

        # Верхняя строка: имя файла + бейдж S%
        top_row = tk.Frame(body, bg=bg_color)
        top_row.pack(fill=tk.X)
        card._bg_widgets.append(top_row)  # type: ignore[attr-defined]

        disp_name = item.filename if len(item.filename) <= 32 else item.filename[:29] + "..."
        name_lbl = tk.Label(
            top_row,
            text=disp_name,
            font=("Segoe UI", 9, "bold"),
            bg=bg_color,
            fg="#0F172A",
            anchor="w",
        )
        name_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
        card._bg_widgets.append(name_lbl)  # type: ignore[attr-defined]

        badge_bg = "#DCFCE7" if item.is_relevant else "#F1F5F9"
        badge_fg = "#15803D" if item.is_relevant else "#475569"
        score_badge = tk.Label(
            top_row,
            text=f"{float(item.score) * 100.0:.1f}%",
            font=("Segoe UI", 8, "bold"),
            bg=badge_bg,
            fg=badge_fg,
            padx=7,
            pady=1,
        )
        score_badge.pack(side=tk.RIGHT)

        # Средняя строка: статус + S_loc, S_glob, инлайеры
        mid_row = tk.Frame(body, bg=bg_color)
        mid_row.pack(fill=tk.X, pady=(2, 3))
        card._bg_widgets.append(mid_row)  # type: ignore[attr-defined]

        status_txt = "● Релевантно" if item.is_relevant else "○ Шум"
        status_fg = "#15803D" if item.is_relevant else "#64748B"
        status_lbl = tk.Label(
            mid_row,
            text=status_txt,
            font=("Segoe UI", 8, "bold"),
            bg=bg_color,
            fg=status_fg,
        )
        status_lbl.pack(side=tk.LEFT)
        card._bg_widgets.append(status_lbl)  # type: ignore[attr-defined]

        metrics_lbl = tk.Label(
            mid_row,
            text=f"  |  loc: {item.s_loc:.2f}   glob: {item.s_glob:.2f}   инл.: {item.num_inliers}",
            font=("Segoe UI", 8),
            bg=bg_color,
            fg="#475569",
        )
        metrics_lbl.pack(side=tk.LEFT)
        card._bg_widgets.append(metrics_lbl)  # type: ignore[attr-defined]

        # Полоса интегрального сходства с риской порога T
        bar_canvas = tk.Canvas(body, height=6, bg="#E2E8F0", highlightthickness=0)
        bar_canvas.pack(fill=tk.X)
        bar_color = "#16A34A" if item.is_relevant else "#94A3B8"
        score_clamped = min(max(0.0, float(item.score)), 1.0)
        thr_clamped = min(max(0.0, float(threshold)), 1.0)

        def _draw_bar(event: tk.Event, c=bar_canvas, sc=score_clamped, tc=thr_clamped, col=bar_color) -> None:
            c.delete("all")
            w = max(10, int(event.width))
            fill_w = int(round(w * sc))
            if fill_w > 0:
                c.create_rectangle(0, 0, fill_w, 6, fill=col, outline="")
            tx = int(round(w * tc))
            c.create_line(tx, 0, tx, 6, fill="#DC2626", width=2)

        bar_canvas.bind("<Configure>", _draw_bar)

        # Клик по любой части карточки выбирает этот кадр
        def _on_click(_event: tk.Event, p=item_path) -> None:
            self.set_selected_path(p, scroll_into_view=False)
            if self._on_select_item is not None:
                self._on_select_item(p)

        for widget in (card, thumb_lbl, body, top_row, name_lbl, score_badge, mid_row, status_lbl, metrics_lbl, bar_canvas):
            widget.bind("<Button-1>", _on_click)

        return card

    def _apply_card_selection_style(self, card: tk.Frame, selected: bool) -> None:
        bg_color = "#EFF6FF" if selected else "#FFFFFF"
        border_color = "#2563EB" if selected else "#E2E8F0"
        card.configure(
            bg=bg_color,
            highlightthickness=2 if selected else 1,
            highlightbackground=border_color,
            highlightcolor=border_color,
        )
        for w in getattr(card, "_bg_widgets", []):
            try:
                w.configure(bg=bg_color)
            except tk.TclError:
                pass


# ======================================================================
# 3. Детальный инспектор выбранного кадра (DetailInspectorPanel)
# ======================================================================


class DetailInspectorPanel(ttk.Frame):
    """Панель детального просмотра выбранного совпадения в нижней части правой колонки."""

    def __init__(
        self,
        parent: tk.Misc,
        render_fn: Callable[[QueryPrepared, FrameResult, str], np.ndarray] | None = None,
    ) -> None:
        super().__init__(parent, style="Card.TFrame")
        self._render_fn = render_fn
        self._query: QueryPrepared | None = None
        self._frame_result: FrameResult | None = None
        self.vis_mode: str = "projection"  # "projection" | "inliers" | "pair"

        self._raw_vis_rgb: np.ndarray | None = None
        self._vis_photo: ImageTk.PhotoImage | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        # Верхняя строка: имя выбранного кадра + бейдж статуса и S%
        header = tk.Frame(self, bg="#FFFFFF", padx=10, pady=6)
        header.pack(side=tk.TOP, fill=tk.X)

        self.header_var = tk.StringVar(value="ДЕТАЛИ: кадр не выбран")
        self.header_lbl = tk.Label(
            header,
            textvariable=self.header_var,
            font=("Segoe UI", 9, "bold"),
            bg="#FFFFFF",
            fg="#0F172A",
            anchor="w",
        )
        self.header_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.status_badge_var = tk.StringVar(value="—")
        self.status_badge = tk.Label(
            header,
            textvariable=self.status_badge_var,
            font=("Segoe UI", 8, "bold"),
            bg="#F1F5F9",
            fg="#475569",
            padx=8,
            pady=2,
        )
        self.status_badge.pack(side=tk.RIGHT)

        # Строка переключения режимов визуализации: Проекция | Инлайеры | Пара
        mode_row = tk.Frame(self, bg="#FFFFFF", padx=10, pady=2)
        mode_row.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))

        mode_box = tk.Frame(mode_row, bg="#F1F5F9", padx=2, pady=2)
        mode_box.pack(side=tk.LEFT)

        self.btn_mode_proj = tk.Button(
            mode_box,
            text="Проекция",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self.set_vis_mode("projection"),
        )
        self.btn_mode_proj.pack(side=tk.LEFT, padx=(0, 2))

        self.btn_mode_inliers = tk.Button(
            mode_box,
            text="Инлайеры",
            font=("Segoe UI", 8),
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self.set_vis_mode("inliers"),
        )
        self.btn_mode_inliers.pack(side=tk.LEFT, padx=(0, 2))

        self.btn_mode_pair = tk.Button(
            mode_box,
            text="Пара",
            font=("Segoe UI", 8),
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self.set_vis_mode("pair"),
        )
        self.btn_mode_pair.pack(side=tk.LEFT)

        # Нижняя плашка метрик кадра (пакуем до холста, чтобы не обрезалась при малом окне)
        metrics_bar = tk.Frame(
            self,
            bg="#F8FAFC",
            padx=10,
            pady=6,
            highlightthickness=1,
            highlightbackground="#E2E8F0",
        )
        metrics_bar.pack(side=tk.BOTTOM, fill=tk.X)

        self.metric_sloc_var = tk.StringVar(value="S_loc: —")
        self.metric_sglob_var = tk.StringVar(value="S_glob: —")
        self.metric_inliers_var = tk.StringVar(value="Инлайеры: —")
        self.metric_time_var = tk.StringVar(value="Время: —")

        for idx, var in enumerate(
            (self.metric_sloc_var, self.metric_sglob_var, self.metric_inliers_var, self.metric_time_var)
        ):
            chip = tk.Label(
                metrics_bar,
                textvariable=var,
                font=("Segoe UI", 8, "bold"),
                bg="#FFFFFF",
                fg="#1E293B",
                padx=8,
                pady=3,
                highlightthickness=1,
                highlightbackground="#CBD5E1",
            )
            chip.pack(side=tk.LEFT, padx=(0 if idx == 0 else 6, 0))

        # Холст визуализации совпадения
        vis_wrap = tk.Frame(self, bg="#0F172A", padx=1, pady=1)
        vis_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))

        self.vis_canvas = tk.Canvas(vis_wrap, bg="#1E293B", highlightthickness=0)
        self.vis_canvas.pack(fill=tk.BOTH, expand=True)
        self.vis_canvas.bind("<Configure>", lambda _e: self._redraw_canvas())

        self._sync_mode_buttons()
        self._redraw_canvas()

    def _sync_mode_buttons(self) -> None:
        buttons = {
            "projection": self.btn_mode_proj,
            "inliers": self.btn_mode_inliers,
            "pair": self.btn_mode_pair,
        }
        for key, btn in buttons.items():
            if key == self.vis_mode:
                btn.configure(bg="#2563EB", fg="#FFFFFF", font=("Segoe UI", 8, "bold"))
            else:
                btn.configure(bg="#F1F5F9", fg="#475569", font=("Segoe UI", 8))

    def set_render_fn(self, render_fn: Callable[[QueryPrepared, FrameResult, str], np.ndarray]) -> None:
        self._render_fn = render_fn

    def set_vis_mode(self, mode: str) -> None:
        if mode not in ("projection", "inliers", "pair"):
            raise ValueError(f"Неизвестный режим детального инспектора: {mode!r}")
        if self.vis_mode != mode:
            self.vis_mode = mode
            self._sync_mode_buttons()
            self._compute_visualization()
            self._redraw_canvas()

    def set_item(self, query: QueryPrepared | None, frame_result: FrameResult | None) -> None:
        self._query = query
        self._frame_result = frame_result

        if query is None or frame_result is None:
            self.header_var.set("ДЕТАЛИ: кадр не выбран")
            self.status_badge_var.set("—")
            self.status_badge.configure(bg="#F1F5F9", fg="#475569")
            self.metric_sloc_var.set("S_loc: —")
            self.metric_sglob_var.set("S_glob: —")
            self.metric_inliers_var.set("Инлайеры: —")
            self.metric_time_var.set("Время: —")
            self._raw_vis_rgb = None
            self._redraw_canvas()
            return

        self.header_var.set(f"ДЕТАЛИ: {frame_result.filename}")
        pct = float(frame_result.score) * 100.0
        if frame_result.is_relevant:
            self.status_badge_var.set(f"● Релевантно · {pct:.1f}%")
            self.status_badge.configure(bg="#DCFCE7", fg="#15803D")
        else:
            self.status_badge_var.set(f"○ Шум · {pct:.1f}%")
            self.status_badge.configure(bg="#F1F5F9", fg="#475569")

        geom_mode = "Гомография" if frame_result.homography_valid else "Фоллбэк"
        self.metric_sloc_var.set(f"S_loc: {frame_result.s_loc:.3f}")
        self.metric_sglob_var.set(f"S_glob: {frame_result.s_glob:.3f}")
        self.metric_inliers_var.set(f"Инлайеры: {frame_result.num_inliers} ({geom_mode})")
        self.metric_time_var.set(f"Время: {frame_result.elapsed_ms:.1f} мс")

        self._compute_visualization()
        self._redraw_canvas()

    def _compute_visualization(self) -> None:
        if self._query is None or self._frame_result is None or self._render_fn is None:
            self._raw_vis_rgb = None
            return
        try:
            vis = self._render_fn(self._query, self._frame_result, self.vis_mode)
            self._raw_vis_rgb = np.ascontiguousarray(vis, dtype=np.uint8)
        except Exception:
            self._raw_vis_rgb = None

    def _redraw_canvas(self) -> None:
        self.vis_canvas.delete("all")
        cw = int(self.vis_canvas.winfo_width())
        ch = int(self.vis_canvas.winfo_height())
        if cw <= 10:
            cw = 580
        if ch <= 10:
            ch = 240

        if self._raw_vis_rgb is None:
            self.vis_canvas.create_text(
                cw // 2,
                ch // 2,
                text="Выберите карточку результата слева или столбец на диаграмме,\nчтобы просмотреть проекцию объекта и ключевые точки",
                fill="#94A3B8",
                font=("Segoe UI", 9),
                justify=tk.CENTER,
                width=max(200, cw - 40),
            )
            return

        pil_img = Image.fromarray(self._raw_vis_rgb, mode="RGB")
        fitted = _fit_pil_image(pil_img, max(32, cw - 12), max(32, ch - 12))
        self._vis_photo = ImageTk.PhotoImage(fitted)
        x = (cw - fitted.width) // 2
        y = (ch - fitted.height) // 2
        self.vis_canvas.create_image(x, y, anchor=tk.NW, image=self._vis_photo)
