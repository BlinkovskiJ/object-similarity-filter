"""Встроенная интерактивная диаграмма сходства (matplotlib + FigureCanvasTkAgg).

Реализует спецификацию docs/gui_spec.md (раздел 2.3, п. 1):
- два режима отображения: «Ранговая» (столбцы по убыванию S с горизонтальной пунктирной линией порога T)
  и «Гистограмма» (распределение оценок S с вертикальной линией порога T);
- подпись порога T, метода расчёта порога и статуса проверки бимодальности;
- интерактивный клик по столбцу ранговой диаграммы для выбора кадра в списке и детальном инспекторе;
- экспорт диаграммы в PNG с полной поддержкой кириллических путей на Windows.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING, Callable

import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

if TYPE_CHECKING:
    from src.core.pipeline import FrameResult, GalleryAnalysisResult


# Настройка шрифта с поддержкой кириллицы
matplotlib.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

METHOD_LABELS: dict[str, str] = {
    "gmm": "GMM (авто)",
    "otsu": "Оцу (авто)",
    "max_gap": "Max-Gap",
    "manual": "Ручной",
    "fixed": "Фиксированный",
}


class SimilarityChartPanel(ttk.Frame):
    """Панель диаграммы сходства с переключателем «Ранговая / Гистограмма»."""

    def __init__(
        self,
        parent: tk.Misc,
        on_select_item: Callable[[Path], None] | None = None,
    ) -> None:
        super().__init__(parent, style="Card.TFrame")
        self._on_select_item = on_select_item
        self.chart_mode: str = "ranked"  # "ranked" | "histogram"
        self._analysis: GalleryAnalysisResult | None = None
        self._ranked_items: list[FrameResult] = []
        self._selected_path: Path | None = None

        self._build_ui()
        self._render_empty()

    def _build_ui(self) -> None:
        # Верхняя строка: заголовок + переключатель вида диаграммы
        header = tk.Frame(self, bg="#FFFFFF", padx=10, pady=6)
        header.pack(side=tk.TOP, fill=tk.X)

        title_lbl = tk.Label(
            header,
            text="ДИАГРАММА СХОДСТВА",
            font=("Segoe UI", 9, "bold"),
            bg="#FFFFFF",
            fg="#0F172A",
        )
        title_lbl.pack(side=tk.LEFT)

        mode_box = tk.Frame(header, bg="#F1F5F9", padx=2, pady=2)
        mode_box.pack(side=tk.RIGHT)

        self.btn_ranked = tk.Button(
            mode_box,
            text="Ранговая",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self.set_chart_mode("ranked"),
        )
        self.btn_ranked.pack(side=tk.LEFT, padx=(0, 2))

        self.btn_hist = tk.Button(
            mode_box,
            text="Гистограмма",
            font=("Segoe UI", 8),
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self.set_chart_mode("histogram"),
        )
        self.btn_hist.pack(side=tk.LEFT)

        # Нижняя строка: подпись порога T, метода и бимодальности (пакуем до холста, чтобы всегда была видна)
        footer = tk.Frame(self, bg="#F8FAFC", padx=10, pady=5, highlightthickness=1, highlightbackground="#E2E8F0")
        footer.pack(side=tk.BOTTOM, fill=tk.X)

        self.threshold_info_var = tk.StringVar(value="Порог: —")
        self.threshold_lbl = tk.Label(
            footer,
            textvariable=self.threshold_info_var,
            font=("Segoe UI", 8, "bold"),
            bg="#F8FAFC",
            fg="#1E293B",
        )
        self.threshold_lbl.pack(side=tk.LEFT)

        self.bimodality_info_var = tk.StringVar(value="Бимодальность: —")
        self.bimodality_lbl = tk.Label(
            footer,
            textvariable=self.bimodality_info_var,
            font=("Segoe UI", 8, "bold"),
            bg="#F8FAFC",
            fg="#64748B",
        )
        self.bimodality_lbl.pack(side=tk.RIGHT)

        # Холст Matplotlib
        plot_wrap = tk.Frame(self, bg="#FFFFFF")
        plot_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4, pady=(0, 2))

        self.figure = Figure(figsize=(5.8, 2.55), dpi=100, facecolor="#FFFFFF")
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_wrap)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.configure(bg="#FFFFFF", highlightthickness=0)
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect("button_press_event", self._on_mpl_click)
        self._sync_mode_buttons()

    def _sync_mode_buttons(self) -> None:
        if self.chart_mode == "ranked":
            self.btn_ranked.configure(bg="#2563EB", fg="#FFFFFF", font=("Segoe UI", 8, "bold"))
            self.btn_hist.configure(bg="#F1F5F9", fg="#475569", font=("Segoe UI", 8))
        else:
            self.btn_ranked.configure(bg="#F1F5F9", fg="#475569", font=("Segoe UI", 8))
            self.btn_hist.configure(bg="#2563EB", fg="#FFFFFF", font=("Segoe UI", 8, "bold"))

    # ------------------------------------------------------------------
    # Публичное API обновления и выбора
    # ------------------------------------------------------------------

    def set_chart_mode(self, mode: str) -> None:
        if mode not in ("ranked", "histogram"):
            raise ValueError(f"Неизвестный режим диаграммы: {mode!r}")
        if self.chart_mode != mode:
            self.chart_mode = mode
            self._sync_mode_buttons()
            self.refresh_plot()

    def set_analysis_result(
        self,
        analysis: GalleryAnalysisResult | None,
        selected_path: Path | None = None,
    ) -> None:
        self._analysis = analysis
        self._selected_path = Path(selected_path) if selected_path is not None else None
        if analysis is None or not analysis.items:
            self._ranked_items = []
            self._render_empty()
            return

        self._ranked_items = sorted(
            analysis.items,
            key=lambda item: (-float(item.score), item.filename.lower()),
        )
        self._update_footer(analysis)
        self.refresh_plot()

    def set_selected_path(self, selected_path: Path | None) -> None:
        new_path = Path(selected_path) if selected_path is not None else None
        if self._selected_path == new_path:
            return
        self._selected_path = new_path
        if self._analysis is not None and self.chart_mode == "ranked":
            self.refresh_plot()

    def select_rank_index(self, rank_idx: int) -> Path | None:
        """Выбирает элемент по индексу ранга (0..N-1) и вызывает callback выбора."""
        if 0 <= rank_idx < len(self._ranked_items):
            target_path = Path(self._ranked_items[rank_idx].image_path)
            self._selected_path = target_path
            if self.chart_mode == "ranked":
                self.refresh_plot()
            if self._on_select_item is not None:
                self._on_select_item(target_path)
            return target_path
        return None

    def save_png(self, dest_path: Path | str, dpi: int = 180) -> Path:
        """Сохраняет текущую диаграмму сходства в PNG (поддерживает кириллицу в путях)."""
        out_path = Path(dest_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as stream:
            self.figure.savefig(
                stream,
                format="png",
                dpi=dpi,
                bbox_inches="tight",
                facecolor=self.figure.get_facecolor(),
            )
        return out_path

    # ------------------------------------------------------------------
    # Отрисовка диаграммы
    # ------------------------------------------------------------------

    def _update_footer(self, analysis: GalleryAnalysisResult) -> None:
        thr = analysis.threshold_result
        method_label = METHOD_LABELS.get(thr.method, thr.method)
        self.threshold_info_var.set(
            f"Порог: T = {thr.threshold:.3f} ({thr.threshold * 100.0:.1f}%)  ·  Метод: {method_label}"
        )
        if thr.method in ("manual", "fixed"):
            self.bimodality_info_var.set("Бимодальность: ручной порог")
            self.bimodality_lbl.configure(fg="#475569")
        elif thr.is_bimodal:
            self.bimodality_info_var.set("Бимодальность: Подтверждена")
            self.bimodality_lbl.configure(fg="#15803D")
        else:
            self.bimodality_info_var.set("Бимодальность: Нет (унимодально)")
            self.bimodality_lbl.configure(fg="#B45309")

    def _render_empty(self) -> None:
        self.ax.clear()
        self.ax.set_facecolor("#F8FAFC")
        self.ax.text(
            0.5,
            0.5,
            "Загрузите эталон и галерею, затем запустите анализ,\nчтобы построить диаграмму сходства",
            ha="center",
            va="center",
            fontsize=9.5,
            color="#64748B",
            transform=self.ax.transAxes,
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for spine in self.ax.spines.values():
            spine.set_color("#E2E8F0")
        self.threshold_info_var.set("Порог: —")
        self.bimodality_info_var.set("Бимодальность: —")
        self.bimodality_lbl.configure(fg="#64748B")
        self.figure.tight_layout(pad=0.8)
        self.canvas.draw_idle()

    def refresh_plot(self) -> None:
        if self._analysis is None or not self._ranked_items:
            self._render_empty()
            return

        self.ax.clear()
        self.ax.set_facecolor("#FAFCFF")
        thr = self._analysis.threshold_result
        thr_pct = float(thr.threshold) * 100.0

        if self.chart_mode == "ranked":
            self._draw_ranked_chart(thr_pct, thr.is_bimodal)
        else:
            self._draw_histogram_chart(thr_pct, thr.is_bimodal)

        self.ax.grid(True, linestyle=":", linewidth=0.6, color="#CBD5E1", alpha=0.8)
        self.ax.set_axisbelow(True)
        for side in ("top", "right"):
            self.ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            self.ax.spines[side].set_color("#94A3B8")
        self.ax.tick_params(colors="#334155", labelsize=8)

        self.figure.tight_layout(pad=0.9)
        self.canvas.draw_idle()

    def _draw_ranked_chart(self, thr_pct: float, is_bimodal: bool) -> None:
        n = len(self._ranked_items)
        xs = np.arange(n)
        scores_pct = np.array([float(it.score) * 100.0 for it in self._ranked_items], dtype=float)

        colors: list[str] = []
        edge_colors: list[str] = []
        line_widths: list[float] = []
        for it in self._ranked_items:
            is_sel = self._selected_path is not None and Path(it.image_path) == self._selected_path
            if it.is_relevant:
                colors.append("#16A34A" if not is_sel else "#15803D")
            else:
                colors.append("#94A3B8" if not is_sel else "#64748B")

            if is_sel:
                edge_colors.append("#1D4ED8")
                line_widths.append(2.0)
            else:
                edge_colors.append("none")
                line_widths.append(0.0)

        bar_width = 0.78 if n <= 60 else 0.9
        self.ax.bar(
            xs,
            scores_pct,
            width=bar_width,
            color=colors,
            edgecolor=edge_colors,
            linewidth=line_widths,
        )

        self.ax.axhline(
            thr_pct,
            color="#DC2626",
            linestyle="--",
            linewidth=1.5,
            label=f"Порог T = {thr_pct:.1f}%",
        )

        self.ax.set_ylim(0.0, 106.0)
        self.ax.set_xlim(-0.7, max(0.7, n - 0.3))
        self.ax.set_ylabel("Сходство S, %", fontsize=8.5, color="#1E293B")
        self.ax.set_xlabel("Ранг изображения в галерее (клик по столбцу — выбор кадра)", fontsize=8, color="#475569")

        if n <= 20:
            self.ax.set_xticks(xs)
            self.ax.set_xticklabels([str(i + 1) for i in range(n)], fontsize=7.5)
        else:
            step = max(1, n // 10)
            tick_idx = np.arange(0, n, step)
            self.ax.set_xticks(tick_idx)
            self.ax.set_xticklabels([str(int(i) + 1) for i in tick_idx], fontsize=7.5)

        if not is_bimodal and self._analysis and self._analysis.threshold_result.method not in ("manual", "fixed"):
            self.ax.text(
                0.98,
                0.92,
                "Распределение унимодально (все кадры — Шум)",
                transform=self.ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                color="#92400E",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF3C7", "edgecolor": "#F59E0B", "lw": 0.8},
            )
        else:
            self.ax.legend(loc="upper right", fontsize=8, framealpha=0.92, edgecolor="#E2E8F0")

    def _draw_histogram_chart(self, thr_pct: float, is_bimodal: bool) -> None:
        rel_scores = [float(it.score) * 100.0 for it in self._ranked_items if it.is_relevant]
        noise_scores = [float(it.score) * 100.0 for it in self._ranked_items if not it.is_relevant]

        num_bins = min(max(10, len(self._ranked_items) // 3), 22)
        bins = np.linspace(0.0, 100.0, num_bins + 1)

        if noise_scores:
            self.ax.hist(
                noise_scores,
                bins=bins,
                color="#94A3B8",
                alpha=0.78,
                edgecolor="#FFFFFF",
                linewidth=0.7,
                label=f"Шум ({len(noise_scores)})",
            )
        if rel_scores:
            self.ax.hist(
                rel_scores,
                bins=bins,
                color="#16A34A",
                alpha=0.82,
                edgecolor="#FFFFFF",
                linewidth=0.7,
                label=f"Релевантные ({len(rel_scores)})",
            )

        self.ax.axvline(
            thr_pct,
            color="#DC2626",
            linestyle="--",
            linewidth=1.6,
            label=f"Порог T = {thr_pct:.1f}%",
        )
        self.ax.set_xlim(0.0, 100.0)
        self.ax.set_xlabel("Интегральная оценка сходства S, %", fontsize=8.5, color="#1E293B")
        self.ax.set_ylabel("Число кадров", fontsize=8.5, color="#1E293B")

        if not is_bimodal and self._analysis and self._analysis.threshold_result.method not in ("manual", "fixed"):
            self.ax.set_title(
                "Унимодальное распределение — целевой объект не обнаружен",
                fontsize=8.5,
                color="#92400E",
                pad=4,
            )
        self.ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92, edgecolor="#E2E8F0")

    # ------------------------------------------------------------------
    # Обработка клика по столбцу ранговой диаграммы
    # ------------------------------------------------------------------

    def _on_mpl_click(self, event) -> None:
        if self.chart_mode != "ranked" or not self._ranked_items:
            return
        if event.inaxes != self.ax or event.xdata is None:
            return
        idx = int(round(float(event.xdata)))
        if 0 <= idx < len(self._ranked_items) and abs(float(event.xdata) - idx) <= 0.6:
            self.select_rank_index(idx)
