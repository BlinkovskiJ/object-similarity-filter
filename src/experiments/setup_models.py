"""Загрузка и верификация предобученных ONNX-моделей на CPU.

Использование:
    ..\\..\\venv\\Scripts\\python.exe -m src.experiments.setup_models
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_PATH = MODELS_DIR / "models_config.json"


def load_models_config() -> dict[str, Any]:
    """Читает конфигурацию ONNX-моделей из models/models_config.json."""
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _download_via_hf_cli(repo_id: str, hf_filename: str, target_path: Path) -> bool:
    """Пытается скачать файл через установленный CLI `hf`."""
    if shutil.which("hf") is None:
        return False

    tmp_dir = target_path.parent / f"_tmp_{target_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        cmd = [
            "hf",
            "download",
            repo_id,
            hf_filename,
            "--local-dir",
            str(tmp_dir),
        ]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        downloaded = tmp_dir / hf_filename
        if result.returncode == 0 and downloaded.is_file():
            shutil.move(str(downloaded), str(target_path))
            return True
        return False
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _download_via_http(repo_id: str, hf_filename: str, target_path: Path) -> None:
    """Прямая загрузка файла с Hugging Face Hub по HTTPS."""
    url = f"https://huggingface.co/{repo_id}/resolve/main/{hf_filename}"
    tmp_path = target_path.with_suffix(".onnx.part")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    tmp_path.replace(target_path)


def ensure_model(model_key: str, model_cfg: dict[str, Any], force: bool = False) -> Path:
    """Гарантирует наличие локального ONNX-файла в models/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = MODELS_DIR / model_cfg["local_filename"]

    if target_path.is_file() and not force:
        print(f"[OK] Модель '{model_key}' уже загружена: {target_path.name}")
        return target_path

    repo_id = model_cfg["hf_repo"]
    hf_filename = model_cfg["hf_filename"]
    print(f"[DL] Загрузка '{model_key}' из {repo_id}/{hf_filename} ...")

    if not _download_via_hf_cli(repo_id, hf_filename, target_path):
        print("     hf CLI недоступен или вернул ошибку, переход на HTTPS...")
        _download_via_http(repo_id, hf_filename, target_path)

    print(f"[OK] Сохранено: {target_path.name} ({target_path.stat().st_size / 1e6:.2f} МБ)")
    return target_path


def verify_model_cpu(
    model_key: str,
    model_cfg: dict[str, Any],
    model_path: Path,
    n_runs: int = 10,
) -> dict[str, Any]:
    """Проверяет инференс модели на CPUExecutionProvider и замеряет латентность."""
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]

    crop_size = int(model_cfg["preprocess"]["crop_size"])
    rng = np.random.default_rng(seed=42)
    dummy = rng.standard_normal((1, 3, crop_size, crop_size), dtype=np.float32)

    # Прогрев сессии
    out = session.run([output_meta.name], {input_meta.name: dummy})[0]
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Модель '{model_key}' вернула NaN/Inf на тестовом входе.")

    t0 = time.perf_counter()
    for _ in range(n_runs):
        out = session.run([output_meta.name], {input_meta.name: dummy})[0]
    elapsed_ms = (time.perf_counter() - t0) / n_runs * 1000.0

    pooling = model_cfg["pooling"]
    if pooling == "cls":
        vec = out[:, 0, :]
    elif pooling == "flat":
        vec = out.reshape(out.shape[0], -1)
    else:
        raise ValueError(f"Неизвестный тип пулинга: {pooling}")

    expected_dim = int(model_cfg["embedding_dim"])
    if vec.shape != (1, expected_dim):
        raise ValueError(
            f"Несоответствие размерности эмбеддинга для '{model_key}': "
            f"получено {vec.shape}, ожидалось (1, {expected_dim})."
        )

    norm = float(np.linalg.norm(vec, axis=1)[0])
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError(f"Некорректная L2-норма эмбеддинга для '{model_key}': {norm}")

    stats = {
        "model_key": model_key,
        "display_name": model_cfg["display_name"],
        "file_size_mb": round(model_path.stat().st_size / 1e6, 2),
        "input_name": input_meta.name,
        "output_name": output_meta.name,
        "raw_output_shape": list(out.shape),
        "embedding_dim": expected_dim,
        "avg_cpu_latency_ms": round(elapsed_ms, 2),
    }
    print(
        f"[VERIFY] {model_key}: size={stats['file_size_mb']} MB | "
        f"dim={expected_dim} | CPU={stats['avg_cpu_latency_ms']} ms/img"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка и проверка ONNX-моделей.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Ключи моделей из models_config.json (по умолчанию — все).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Перезагрузить файлы моделей даже если они уже существуют.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Число прогонов для оценки средней латентности на CPU.",
    )
    args = parser.parse_args()

    cfg = load_models_config()
    selected = args.models or list(cfg["models"].keys())

    report = {}
    for key in selected:
        if key not in cfg["models"]:
            raise KeyError(f"Неизвестный ключ модели: {key}")
        m_cfg = cfg["models"][key]
        path = ensure_model(key, m_cfg, force=args.force)
        report[key] = verify_model_cpu(key, m_cfg, path, n_runs=args.runs)

    print("\nСводка проверки ONNX-моделей:")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
