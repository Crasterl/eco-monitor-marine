# -*- coding: utf-8 -*-
"""Сборка 11-канального патча Sentinel-2."""
import os
from glob import glob
import numpy as np
import torch
import rasterio
from torch.nn.functional import interpolate

BANDS_MEAN = np.array([
    0.0582676, 0.05223386, 0.04381474, 0.0357083, 0.03412902, 0.03680401,
    0.03999107, 0.03566642, 0.03965081, 0.0267993, 0.01978944
], dtype=np.float32)

BANDS_STD = np.array([
    0.03240627, 0.03432253, 0.0354812, 0.0375769, 0.03785412, 0.04992323,
    0.05884482, 0.05545856, 0.06423746, 0.04211187, 0.03019115
], dtype=np.float32)


def get_band(path):
    """Извлекает длину волны из имени файла (число перед _idx.tif)."""
    return int(path.split("_")[-2])


def load_patch(mados_root, scene, idx, target_size=240):
    """
    Загружает 11 каналов для указанного патча и возвращает нормализованный массив.

    :param mados_root: корневая папка набора MADOS (внутри лежат Scene_*)
    :param scene: имя сцены, например 'Scene_132'
    :param idx: номер патча, например '1'
    :param target_size: размер, к которому приводится каждый канал
    :return: np.ndarray формы (11, target_size, target_size) — нормализованный патч
    """
    tile = os.path.join(mados_root, scene)
    all_bands = glob(os.path.join(tile, "*", f"*L2R_rhorc_*_{idx}.tif"))
    all_bands = sorted(all_bands, key=get_band)
    if len(all_bands) != 11:
        raise ValueError(f"Ожидалось 11 каналов, найдено {len(all_bands)}")
    channels = []
    for path in all_bands:
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
        if arr.shape != (target_size, target_size):
            t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
            t = interpolate(t, size=(target_size, target_size),
                            mode="bilinear", align_corners=False)
            arr = t.squeeze().numpy()
        channels.append(arr)
    patch = np.stack(channels, axis=0)
    patch = (patch - BANDS_MEAN.reshape(-1, 1, 1)) / BANDS_STD.reshape(-1, 1, 1)
    return patch


def patch_to_rgb(patch):
    """
    Строит цветной RGB-композит из нормализованного патча.
    Используются каналы B4 (665 нм), B3 (560 нм), B2 (492 нм).
    """
    rgb = np.stack([patch[3], patch[2], patch[1]], axis=-1)
    for c in range(3):
        p2, p98 = np.percentile(rgb[..., c], (2, 98))
        rgb[..., c] = np.clip((rgb[..., c] - p2) / (p98 - p2 + 1e-6), 0, 1)
    return rgb