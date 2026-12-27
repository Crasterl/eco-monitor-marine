# -*- coding: utf-8 -*-
"""Загрузка модели MariNeXt."""
import sys
import torch

# Добавляем пути к репозиторию MADOS
sys.path.append("/content/mados/marinext")
sys.path.append("/content/mados/utils")

from marinext_wrapper import MariNext  # noqa: E402


def load_marinext(model_path, num_channels=11, num_classes=15, device=None):
    """
    Создаёт модель MariNeXt и загружает в неё предобученные веса.

    :param model_path: путь к .pth с весами
    :param num_channels: число входных каналов (11 для Sentinel-2)
    :param num_classes: число классов сегментации (15)
    :param device: torch.device; если None — выбирается автоматически
    :return: (model, device)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MariNext(num_channels, num_classes)

    ckpt = torch.load(model_path, map_location=device)
    ckpt = {
        k.replace("decoder", "decode_head"): v
        for k, v in ckpt.items()
        if ("proj1" not in k) and ("proj2" not in k)
    }

    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model, device