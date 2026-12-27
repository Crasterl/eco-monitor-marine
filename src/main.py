# -*- coding: utf-8 -*-
"""
Точка входа: загрузка модели, патча, инференс и сохранение картинок.
"""
import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import (  # noqa: E402
    DEFAULT_MODEL_PATH, DEFAULT_MADOS_ROOT, DEFAULT_SCENE, DEFAULT_IDX,
    NUM_INPUT_CHANNELS, NUM_CLASSES, CLASS_NAMES
)
from model_loader import load_marinext  # noqa: E402
from patch_loader import load_patch, patch_to_rgb  # noqa: E402
from predictor import predict, save_visualizations, class_histogram  # noqa: E402


def parse_args():
    """Разбирает аргументы командной строки."""
    p = argparse.ArgumentParser(description="MariNeXt inference on MADOS patch")
    p.add_argument("--model", default=DEFAULT_MODEL_PATH, help="путь к .pth")
    p.add_argument("--mados", default=DEFAULT_MADOS_ROOT, help="корень MADOS")
    p.add_argument("--scene", default=DEFAULT_SCENE, help="имя сцены")
    p.add_argument("--idx", default=DEFAULT_IDX, help="номер патча")
    p.add_argument("--out", default=".", help="папка для результатов")
    return p.parse_args()


def main():
    """Загружает модель и патч, делает инференс и сохраняет визуализации."""
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("1. Загружаем модель...")
    model, device = load_marinext(
        args.model, NUM_INPUT_CHANNELS, NUM_CLASSES
    )
    print(f"   Устройство: {device}")

    print(f"2. Загружаем патч {args.scene}_{args.idx}...")
    patch = load_patch(args.mados, args.scene, args.idx)
    print(f"   Форма входа: {patch.shape}")

    print("3. Инференс...")
    mask = predict(model, patch, device)
    print(f"   Форма маски: {mask.shape}")

    print("4. Классы в предсказании:")
    class_histogram(mask, CLASS_NAMES)

    print("5. Сохраняем визуализации...")
    rgb = patch_to_rgb(patch)
    save_visualizations(patch, mask, rgb, out_dir=args.out)
    print(f"   Готово: {args.out}/real_rgb.png, real_mask.png, real_overlay.png")


if __name__ == "__main__":
    main()