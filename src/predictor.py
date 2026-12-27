# -*- coding: utf-8 -*-
"""Инференс и визуализация."""
import numpy as np
import torch
from PIL import Image

from config import PALETTE


def predict(model, patch, device):
    """Прогоняет патч через модель и возвращает карту классов."""
    x = torch.from_numpy(patch).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
    return logits.argmax(1).squeeze().cpu().numpy()


def save_visualizations(patch, mask, rgb, out_dir=".", target_size=(512, 512)):
    """Сохраняет RGB-снимок, цветную маску и overlay в out_dir."""
    palette = np.array(PALETTE, dtype=np.uint8)
    rgb_img = Image.fromarray((rgb * 255).astype(np.uint8)).resize(
        target_size, Image.BICUBIC)
    rgb_img.save(f"{out_dir}/real_rgb.png")
    mask_img = Image.fromarray(palette[mask]).resize(
        target_size, Image.NEAREST)
    mask_img.save(f"{out_dir}/real_mask.png")
    overlay = Image.blend(rgb_img, mask_img, alpha=0.5)
    overlay.save(f"{out_dir}/real_overlay.png")


def class_histogram(mask, class_names):
    """Печатает и возвращает распределение пикселей по классам."""
    u, c = np.unique(mask, return_counts=True)
    hist = {int(uu): int(cc) for uu, cc in zip(u, c)}
    for k, v in hist.items():
        print(f"  {k:2d} ({class_names.get(k, '?')}): {v} px")
    return hist