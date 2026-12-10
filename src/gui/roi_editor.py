"""Модальный редактор области интереса (ROI) эталонного изображения.

Реализует спецификацию docs/gui_spec.md (раздел 3):
- полная блокировка главного окна через transient(root), grab_set(), focus_set();
- масштабирование 100%–400% колесом мыши относительно позиции курсора и кнопками − / 100% / +;
- панорамирование зажатым Space + ЛКМ или средней кнопкой мыши (СКМ) со сменой курсора;
- выделение прямоугольника ROI зажатой ЛКМ с точным пересчётом координат в пиксели исходного кадра;
- закрытие без применения правок по клику вне границ окна, клавише Esc или кнопке «Закрыть»;
- применение ROI («Применить ROI») и возврат авто-сегментации («Сбросить (Авто)»).
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

import numpy as np
from PIL import Image, ImageTk


MIN_ZOOM = 1.0
MAX_ZOOM = 4.0
ZOOM_WHEEL_FACTOR = 1.15
ZOOM_BUTTON_STEP = 0.25
MIN_ROI_SIZE_PX = 4


class ROIEditor(tk.Toplevel):
    """Модальное окно выбора и уточнения прямоугольной области объекта (ROI)."""

    def __init__(
        self,
        parent: tk.Misc,
        image_rgb: np.ndarray,
        initial_roi: tuple[int, int, int, int] | None = None,
        on_apply: Callable[[tuple[int, int, int, int]], None] | None = None,
        on_reset: Callable[[], None] | None = None,
        title: str = "Редактор области объекта (ROI)",
    ) -> None:
        super().__init__(parent)
        if image_rgb is None or image_rgb.ndim != 3:
            raise ValueError("image_rgb должен быть трёхканальным RGB-массивом (H, W, 3).")

        self._parent = parent
        self._image_rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        self._pil_image = Image.fromarray(self._image_rgb, mode="RGB")
        self.img_h, self.img_w = self._image_rgb.shape[:2]

        self._on_apply = on_apply
        self._on_reset = on_reset

        self.result_action: str | None = None
        self.selected_roi: tuple[int, int, int, int] | None = (
            self._sanitize_roi(initial_roi) if initial_roi is not None else None
        )

        # Параметры трансформации: canvas_coord = offset + image_coord * (base_scale * zoom_factor)
        self.zoom_factor: float = 1.0
        self.base_scale: float = 1.0
        self.offset_x: float = 0.0
        self.offset_y: float = 0.0
        self._initial_fit_done: bool = False

        # Состояния интеракции на холсте
        self._space_pressed: bool = False
        self._interaction_mode: str = "idle"  # "idle" | "pan" | "roi"
        self._pan_last_xy: tuple[float, float] = (0.0, 0.0)
        self._roi_drag_start_img: tuple[float, float] | None = None
        self._canvas_photo: ImageTk.PhotoImage | None = None
        self._has_grab: bool = False

        self.title(title)
        self.configure(bg="#F4F6F9")
        self.minsize(700, 500)
        self._position_over_parent(920, 660)

        self._build_ui()
        self._bind_events()

        # Модальная блокировка родительского окна
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self.cancel)
        self.update_idletasks()
        self._acquire_modal_grab()
        self._fit_image_to_canvas()

    # ------------------------------------------------------------------
    # Построение интерфейса и модальный захват
    # ------------------------------------------------------------------

    def _position_over_parent(self, width: int, height: int) -> None:
        try:
            self._parent.update_idletasks()
            px = self._parent.winfo_rootx()
            py = self._parent.winfo_rooty()
            pw = self._parent.winfo_width()
            ph = self._parent.winfo_height()
            if pw > 100 and ph > 100:
                x = max(20, px + (pw - width) // 2)
                y = max(20, py + (ph - height) // 2)
                self.geometry(f"{width}x{height}+{x}+{y}")
                return
        except tk.TclError:
            pass
        self.geometry(f"{width}x{height}")

    def _acquire_modal_grab(self) -> None:
        try:
            self.grab_set()
            self._has_grab = True
        except tk.TclError:
            self._has_grab = False
            self.bind("<Map>", self._on_map_acquire_grab, add="+")
        try:
            self.focus_set()
        except tk.TclError:
            pass

    def _on_map_acquire_grab(self, _event: tk.Event | None = None) -> None:
        if not self._has_grab:
            try:
                self.grab_set()
                self._has_grab = True
                self.focus_set()
            except tk.TclError:
                pass

    def _build_ui(self) -> None:
        # Верхняя панель управления масштабом и подсказкой
        header = tk.Frame(self, bg="#FFFFFF", padx=14, pady=10, highlightthickness=1, highlightbackground="#E2E8F0")
        header.pack(side=tk.TOP, fill=tk.X)

        title_lbl = tk.Label(
            header,
            text="Выделение области объекта (ROI)",
            font=("Segoe UI", 11, "bold"),
            bg="#FFFFFF",
            fg="#0F172A",
        )
        title_lbl.pack(side=tk.LEFT)

        hint_lbl = tk.Label(
            header,
            text="ЛКМ — рамка ROI   |   Колесо — зум   |   Space+ЛКМ / СКМ — панорама   |   Клик вне окна / Esc — отмена",
            font=("Segoe UI", 8),
            bg="#FFFFFF",
            fg="#64748B",
        )
        hint_lbl.pack(side=tk.LEFT, padx=(14, 8))

        zoom_box = tk.Frame(header, bg="#FFFFFF")
        zoom_box.pack(side=tk.RIGHT)

        self.btn_zoom_out = ttk.Button(
            zoom_box,
            text="−",
            width=3,
            command=lambda: self.step_zoom(-ZOOM_BUTTON_STEP),
        )
        self.btn_zoom_out.pack(side=tk.LEFT, padx=(0, 3))

        self.btn_zoom_reset = ttk.Button(
            zoom_box,
            text="100%",
            width=6,
            command=self.reset_zoom_100,
        )
        self.btn_zoom_reset.pack(side=tk.LEFT, padx=3)

        self.btn_zoom_in = ttk.Button(
            zoom_box,
            text="+",
            width=3,
            command=lambda: self.step_zoom(ZOOM_BUTTON_STEP),
        )
        self.btn_zoom_in.pack(side=tk.LEFT, padx=(3, 8))

        self.zoom_badge_var = tk.StringVar(value="100%")
        self.zoom_badge = tk.Label(
            zoom_box,
            textvariable=self.zoom_badge_var,
            font=("Segoe UI", 9, "bold"),
            bg="#EFF6FF",
            fg="#1D4ED8",
            padx=8,
            pady=3,
            width=5,
        )
        self.zoom_badge.pack(side=tk.LEFT)

        # Центральный холст редактирования
        canvas_wrap = tk.Frame(self, bg="#1E293B", padx=1, pady=1)
        canvas_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=12, pady=10)

        self.canvas = tk.Canvas(
            canvas_wrap,
            bg="#0F172A",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Нижняя панель статуса координат и кнопок действия
        footer = tk.Frame(self, bg="#FFFFFF", padx=14, pady=10, highlightthickness=1, highlightbackground="#E2E8F0")
        footer.pack(side=tk.BOTTOM, fill=tk.X)

        self.roi_info_var = tk.StringVar()
        self._update_roi_info_label()
        self.roi_info_label = tk.Label(
            footer,
            textvariable=self.roi_info_var,
            font=("Segoe UI", 9),
            bg="#FFFFFF",
            fg="#334155",
        )
        self.roi_info_label.pack(side=tk.LEFT)

        btn_frame = tk.Frame(footer, bg="#FFFFFF")
        btn_frame.pack(side=tk.RIGHT)

        self.btn_close = ttk.Button(btn_frame, text="Закрыть", command=self.cancel)
        self.btn_close.pack(side=tk.RIGHT, padx=(6, 0))

        self.btn_reset = ttk.Button(btn_frame, text="Сбросить (Авто)", command=self.reset_auto)
        self.btn_reset.pack(side=tk.RIGHT, padx=6)

        self.btn_apply = ttk.Button(
            btn_frame,
            text="Применить ROI",
            style="Accent.TButton" if "Accent.TButton" in ttk.Style(self).theme_names() else "TButton",
            command=self.apply_roi,
        )
        try:
            self.btn_apply.configure(style="Primary.TButton")
        except tk.TclError:
            pass
        self.btn_apply.pack(side=tk.RIGHT, padx=(0, 6))
        self._sync_apply_button_state()

    def _bind_events(self) -> None:
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas.bind("<Button-4>", lambda e: self._zoom_from_wheel_steps(e.x, e.y, 1))
        self.canvas.bind("<Button-5>", lambda e: self._zoom_from_wheel_steps(e.x, e.y, -1))

        # Выделение ROI или Space+ЛКМ панорама
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_lmb_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_lmb_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_lmb_release)

        # Панорамирование средней кнопкой мыши (СКМ)
        self.canvas.bind("<ButtonPress-2>", self._on_canvas_mmb_press)
        self.canvas.bind("<B2-Motion>", self._on_canvas_mmb_drag)
        self.canvas.bind("<ButtonRelease-2>", self._on_canvas_mmb_release)

        # Клавиши Space и Escape
        self.bind("<KeyPress-space>", self._on_space_press)
        self.bind("<KeyRelease-space>", self._on_space_release)
        self.bind("<Escape>", lambda _e: self.cancel())

        # Отслеживание клика вне границ модального окна при активном grab_set()
        self.bind("<ButtonPress-1>", self._on_toplevel_button_press, add="+")

    # ------------------------------------------------------------------
    # Математика координат, масштабирования (Zoom) и панорамирования (Pan)
    # ------------------------------------------------------------------

    @property
    def effective_scale(self) -> float:
        return max(1e-6, self.base_scale * self.zoom_factor)

    def _get_canvas_size(self) -> tuple[int, int]:
        cw = int(self.canvas.winfo_width())
        ch = int(self.canvas.winfo_height())
        if cw <= 4 or ch <= 4:
            cw, ch = 880, 520
        return cw, ch

    def _fit_image_to_canvas(self) -> None:
        cw, ch = self._get_canvas_size()
        pad = 20
        avail_w = max(64, cw - 2 * pad)
        avail_h = max(64, ch - 2 * pad)
        self.base_scale = min(avail_w / max(1, self.img_w), avail_h / max(1, self.img_h))
        self.zoom_factor = 1.0
        disp_w = self.img_w * self.effective_scale
        disp_h = self.img_h * self.effective_scale
        self.offset_x = (cw - disp_w) / 2.0
        self.offset_y = (ch - disp_h) / 2.0
        self._initial_fit_done = True
        self._update_zoom_badge()
        self._redraw()

    def canvas_to_image(self, cx: float, cy: float, clamp: bool = False) -> tuple[float, float]:
        """Переводит координаты холста (cx, cy) в пиксельные координаты исходного изображения."""
        scale = self.effective_scale
        ix = (cx - self.offset_x) / scale
        iy = (cy - self.offset_y) / scale
        if clamp:
            ix = min(max(0.0, ix), float(self.img_w))
            iy = min(max(0.0, iy), float(self.img_h))
        return ix, iy

    def image_to_canvas(self, ix: float, iy: float) -> tuple[float, float]:
        """Переводит пиксельные координаты исходного изображения (ix, iy) в координаты холста."""
        scale = self.effective_scale
        cx = self.offset_x + ix * scale
        cy = self.offset_y + iy * scale
        return cx, cy

    def set_zoom(self, new_zoom: float, anchor_canvas: tuple[float, float] | None = None) -> None:
        """Устанавливает зум в диапазоне [1.0, 4.0] относительно точки курсора anchor_canvas."""
        clamped_zoom = float(min(max(MIN_ZOOM, new_zoom), MAX_ZOOM))
        if anchor_canvas is None:
            cw, ch = self._get_canvas_size()
            anchor_canvas = (cw / 2.0, ch / 2.0)

        ax, ay = anchor_canvas
        anchor_ix, anchor_iy = self.canvas_to_image(ax, ay, clamp=False)

        self.zoom_factor = clamped_zoom
        new_scale = self.effective_scale
        self.offset_x = ax - anchor_ix * new_scale
        self.offset_y = ay - anchor_iy * new_scale

        self._update_zoom_badge()
        self._redraw()

    def step_zoom(self, delta: float, anchor_canvas: tuple[float, float] | None = None) -> None:
        self.set_zoom(self.zoom_factor + delta, anchor_canvas=anchor_canvas)

    def reset_zoom_100(self) -> None:
        """Сбрасывает масштаб к 100% и центрирует изображение на холсте."""
        self._fit_image_to_canvas()

    def pan_by(self, dx: float, dy: float) -> None:
        """Сдвигает изображение на холсте на (dx, dy) пикселей экрана."""
        self.offset_x += float(dx)
        self.offset_y += float(dy)
        self._redraw()

    def set_roi_from_canvas_drag(
        self, c_x0: float, c_y0: float, c_x1: float, c_y1: float
    ) -> tuple[int, int, int, int] | None:
        """Вычисляет прямоугольник ROI (x, y, w, h) в пикселях оригинала по двум точкам холста."""
        ix0, iy0 = self.canvas_to_image(c_x0, c_y0, clamp=True)
        ix1, iy1 = self.canvas_to_image(c_x1, c_y1, clamp=True)
        roi = self._coords_to_roi(ix0, iy0, ix1, iy1)
        if roi is not None:
            self.selected_roi = roi
        self._update_roi_info_label()
        self._sync_apply_button_state()
        self._redraw()
        return roi

    def _coords_to_roi(
        self, ix0: float, iy0: float, ix1: float, iy1: float
    ) -> tuple[int, int, int, int] | None:
        x_min = int(round(min(ix0, ix1)))
        y_min = int(round(min(iy0, iy1)))
        x_max = int(round(max(ix0, ix1)))
        y_max = int(round(max(iy0, iy1)))

        x_min = min(max(0, x_min), self.img_w)
        y_min = min(max(0, y_min), self.img_h)
        x_max = min(max(0, x_max), self.img_w)
        y_max = min(max(0, y_max), self.img_h)

        w = x_max - x_min
        h = y_max - y_min
        if w < MIN_ROI_SIZE_PX or h < MIN_ROI_SIZE_PX:
            return None
        return (x_min, y_min, w, h)

    def _sanitize_roi(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
        x, y, w, h = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        return self._coords_to_roi(x, y, x + w, y + h)

    # ------------------------------------------------------------------
    # Обработчики событий мыши, клавиатуры и окна
    # ------------------------------------------------------------------

    def _on_canvas_configure(self, event: tk.Event) -> None:
        if event.width <= 4 or event.height <= 4:
            return
        if not self._initial_fit_done:
            self._fit_image_to_canvas()
        else:
            # Пересчитываем base_scale при ресайзе окна, сохраняя текущий zoom_factor и центр кадра
            center_ix, center_iy = self.canvas_to_image(event.width / 2.0, event.height / 2.0, clamp=False)
            pad = 20
            avail_w = max(64, event.width - 2 * pad)
            avail_h = max(64, event.height - 2 * pad)
            self.base_scale = min(avail_w / max(1, self.img_w), avail_h / max(1, self.img_h))
            if abs(self.zoom_factor - 1.0) < 1e-6:
                disp_w = self.img_w * self.effective_scale
                disp_h = self.img_h * self.effective_scale
                self.offset_x = (event.width - disp_w) / 2.0
                self.offset_y = (event.height - disp_h) / 2.0
            else:
                self.offset_x = event.width / 2.0 - center_ix * self.effective_scale
                self.offset_y = event.height / 2.0 - center_iy * self.effective_scale
            self._redraw()

    def _on_mouse_wheel(self, event: tk.Event) -> None:
        if event.delta == 0:
            return
        steps = 1 if event.delta > 0 else -1
        self._zoom_from_wheel_steps(event.x, event.y, steps)

    def _zoom_from_wheel_steps(self, cx: float, cy: float, steps: int) -> None:
        factor = ZOOM_WHEEL_FACTOR if steps > 0 else (1.0 / ZOOM_WHEEL_FACTOR)
        self.set_zoom(self.zoom_factor * factor, anchor_canvas=(cx, cy))

    def _on_space_press(self, _event: tk.Event) -> None:
        if not self._space_pressed:
            self._space_pressed = True
            if self._interaction_mode != "pan":
                self.canvas.configure(cursor="hand2")

    def _on_space_release(self, _event: tk.Event) -> None:
        self._space_pressed = False
        if self._interaction_mode == "pan":
            self._interaction_mode = "idle"
        self.canvas.configure(cursor="crosshair")

    def _on_canvas_lmb_press(self, event: tk.Event) -> None:
        self.canvas.focus_set()
        if self._space_pressed:
            self._interaction_mode = "pan"
            self._pan_last_xy = (float(event.x), float(event.y))
            self.canvas.configure(cursor="fleur")
            return

        self._interaction_mode = "roi"
        self._roi_drag_start_img = self.canvas_to_image(event.x, event.y, clamp=True)
        self.canvas.configure(cursor="crosshair")

    def _on_canvas_lmb_drag(self, event: tk.Event) -> None:
        if self._interaction_mode == "pan":
            dx = float(event.x) - self._pan_last_xy[0]
            dy = float(event.y) - self._pan_last_xy[1]
            self._pan_last_xy = (float(event.x), float(event.y))
            self.pan_by(dx, dy)
        elif self._interaction_mode == "roi" and self._roi_drag_start_img is not None:
            cur_ix, cur_iy = self.canvas_to_image(event.x, event.y, clamp=True)
            sx, sy = self._roi_drag_start_img
            preview_roi = self._coords_to_roi(sx, sy, cur_ix, cur_iy)
            self._redraw(live_roi=preview_roi)
            if preview_roi is not None:
                x, y, w, h = preview_roi
                self.roi_info_var.set(f"Выделение ROI: x={x}, y={y}, {w} × {h} пикс.")

    def _on_canvas_lmb_release(self, event: tk.Event) -> None:
        if self._interaction_mode == "pan":
            self._interaction_mode = "idle"
            self.canvas.configure(cursor="hand2" if self._space_pressed else "crosshair")
            return

        if self._interaction_mode == "roi" and self._roi_drag_start_img is not None:
            cur_ix, cur_iy = self.canvas_to_image(event.x, event.y, clamp=True)
            sx, sy = self._roi_drag_start_img
            roi = self._coords_to_roi(sx, sy, cur_ix, cur_iy)
            if roi is not None:
                self.selected_roi = roi
            self._roi_drag_start_img = None
            self._interaction_mode = "idle"
            self._update_roi_info_label()
            self._sync_apply_button_state()
            self._redraw()

    def _on_canvas_mmb_press(self, event: tk.Event) -> None:
        self._interaction_mode = "pan"
        self._pan_last_xy = (float(event.x), float(event.y))
        self.canvas.configure(cursor="fleur")

    def _on_canvas_mmb_drag(self, event: tk.Event) -> None:
        if self._interaction_mode == "pan":
            dx = float(event.x) - self._pan_last_xy[0]
            dy = float(event.y) - self._pan_last_xy[1]
            self._pan_last_xy = (float(event.x), float(event.y))
            self.pan_by(dx, dy)

    def _on_canvas_mmb_release(self, _event: tk.Event) -> None:
        if self._interaction_mode == "pan":
            self._interaction_mode = "idle"
            self.canvas.configure(cursor="hand2" if self._space_pressed else "crosshair")

    def _on_toplevel_button_press(self, event: tk.Event) -> None:
        """Закрывает модальное окно без сохранения при клике вне его клиентских границ."""
        if self.is_outside_window_event(event):
            self.cancel()

    def is_outside_window_event(self, event: tk.Event) -> bool:
        """Проверяет, произошёл ли клик за пределами модального окна (при активном grab_set)."""
        w = int(self.winfo_width())
        h = int(self.winfo_height())
        if w <= 1 or h <= 1:
            return False

        if getattr(event, "widget", None) is self:
            rx = int(event.x)
            ry = int(event.y)
        else:
            rx = int(event.x_root) - int(self.winfo_rootx())
            ry = int(event.y_root) - int(self.winfo_rooty())

        return rx < 0 or ry < 0 or rx >= w or ry >= h

    # ------------------------------------------------------------------
    # Отрисовка изображения и рамки ROI
    # ------------------------------------------------------------------

    def _redraw(self, live_roi: tuple[int, int, int, int] | None = None) -> None:
        self.canvas.delete("all")
        cw, ch = self._get_canvas_size()
        scale = self.effective_scale

        # Вычисляем видимую область изображения в пикселях оригинала, чтобы рендерить быстро даже при 400%
        vis_ix0 = max(0, int(np.floor((0.0 - self.offset_x) / scale)))
        vis_iy0 = max(0, int(np.floor((0.0 - self.offset_y) / scale)))
        vis_ix1 = min(self.img_w, int(np.ceil((cw - self.offset_x) / scale)))
        vis_iy1 = min(self.img_h, int(np.ceil((ch - self.offset_y) / scale)))

        if vis_ix1 > vis_ix0 and vis_iy1 > vis_iy0:
            crop_pil = self._pil_image.crop((vis_ix0, vis_iy0, vis_ix1, vis_iy1))
            target_w = max(1, int(round((vis_ix1 - vis_ix0) * scale)))
            target_h = max(1, int(round((vis_iy1 - vis_iy0) * scale)))
            resample = Image.Resampling.BILINEAR if self.zoom_factor > 1.5 else Image.Resampling.LANCZOS
            resized = crop_pil.resize((target_w, target_h), resample)
            self._canvas_photo = ImageTk.PhotoImage(resized)
            draw_x = int(round(self.offset_x + vis_ix0 * scale))
            draw_y = int(round(self.offset_y + vis_iy0 * scale))
            self.canvas.create_image(draw_x, draw_y, anchor=tk.NW, image=self._canvas_photo)

        # Рамка границ всего кадра
        img_cx0, img_cy0 = self.image_to_canvas(0, 0)
        img_cx1, img_cy1 = self.image_to_canvas(self.img_w, self.img_h)
        self.canvas.create_rectangle(
            img_cx0,
            img_cy0,
            img_cx1,
            img_cy1,
            outline="#475569",
            width=1,
        )

        roi_to_draw = live_roi if live_roi is not None else self.selected_roi
        if roi_to_draw is not None:
            rx, ry, rw, rh = roi_to_draw
            cx0, cy0 = self.image_to_canvas(rx, ry)
            cx1, cy1 = self.image_to_canvas(rx + rw, ry + rh)

            # Затенение областей вокруг выделенного прямоугольника ROI
            stipple_opts = {"fill": "#0F172A", "stipple": "gray50", "outline": ""}
            if cy0 > img_cy0:
                self.canvas.create_rectangle(img_cx0, img_cy0, img_cx1, cy0, **stipple_opts)
            if cy1 < img_cy1:
                self.canvas.create_rectangle(img_cx0, cy1, img_cx1, img_cy1, **stipple_opts)
            if cx0 > img_cx0:
                self.canvas.create_rectangle(img_cx0, max(img_cy0, cy0), cx0, min(img_cy1, cy1), **stipple_opts)
            if cx1 < img_cx1:
                self.canvas.create_rectangle(cx1, max(img_cy0, cy0), img_cx1, min(img_cy1, cy1), **stipple_opts)

            # Чёткий контур ROI с угловыми маркерами
            self.canvas.create_rectangle(cx0, cy0, cx1, cy1, outline="#FFFFFF", width=3)
            self.canvas.create_rectangle(cx0, cy0, cx1, cy1, outline="#22C55E", width=2)

            handle_r = 4
            for hx, hy in ((cx0, cy0), (cx1, cy0), (cx0, cy1), (cx1, cy1)):
                self.canvas.create_oval(
                    hx - handle_r,
                    hy - handle_r,
                    hx + handle_r,
                    hy + handle_r,
                    fill="#22C55E",
                    outline="#FFFFFF",
                    width=1,
                )

    def _update_zoom_badge(self) -> None:
        pct = int(round(self.zoom_factor * 100))
        self.zoom_badge_var.set(f"{pct}%")

    def _update_roi_info_label(self) -> None:
        if self.selected_roi is not None:
            x, y, w, h = self.selected_roi
            self.roi_info_var.set(
                f"Выбранный ROI: x={x}, y={y}, {w} × {h} пикс. (кадр {self.img_w}×{self.img_h})"
            )
        else:
            self.roi_info_var.set(
                f"Выделите область объекта зажатой ЛКМ (размер кадра: {self.img_w}×{self.img_h} пикс.)"
            )

    def _sync_apply_button_state(self) -> None:
        if self.selected_roi is not None:
            self.btn_apply.state(["!disabled"])
        else:
            self.btn_apply.state(["disabled"])

    # ------------------------------------------------------------------
    # Завершающие действия (Применить / Сбросить / Закрыть)
    # ------------------------------------------------------------------

    def apply_roi(self) -> None:
        if self.selected_roi is None:
            return
        roi = self.selected_roi
        self.result_action = "apply"
        callback = self._on_apply
        self._close_window()
        if callback is not None:
            callback(roi)

    def reset_auto(self) -> None:
        self.selected_roi = None
        self.result_action = "reset"
        callback = self._on_reset
        self._close_window()
        if callback is not None:
            callback()

    def cancel(self) -> None:
        if self.result_action is None:
            self.result_action = "cancel"
        self._close_window()

    def _close_window(self) -> None:
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self._has_grab = False
        try:
            self.destroy()
        except tk.TclError:
            pass
