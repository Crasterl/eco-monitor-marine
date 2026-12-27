# -*- coding: utf-8 -*-
"""
Конфигурация проекта Eco-Monitor.

Здесь собраны все константы:
- пути по умолчанию к весам и датасету MADOS;
- параметры модели (число каналов и классов);
- словарь названий классов и палитра для визуализации маски.
"""

# Пути по умолчанию
DEFAULT_MODEL_PATH = "/content/mados/marinext/trained_models/1/marinext_1.pth"
DEFAULT_MADOS_ROOT = "/content/MADOS/MADOS"
DEFAULT_SCENE = "Scene_132"
DEFAULT_IDX = "1"

# Параметры модели MariNeXt
NUM_INPUT_CHANNELS = 11 
NUM_CLASSES = 15

# Названия классов MADOS
CLASS_NAMES = {
    0: "Non-annotated",           # неразмеченные пиксели
    1: "Marine Debris",           # морской мусор
    2: "Dense Sargassum",         # плотные саргассовые водоросли
    3: "Sparse Floating Algae",   # разреженные плавающие водоросли
    4: "Natural Organic Material",# природный органический материал
    5: "Ship",                    # корабль
    6: "Oil Spill",               # нефтяное пятно
    7: "Marine Water",            # морская вода
    8: "Sediment-Laden Water",    # вода с наносами
    9: "Foam",                    # пена
    10: "Turbid Water",           # мутная вода
    11: "Shallow Water",          # мелководье
    12: "Waves & Wakes",          # волны и кильватерный след
    13: "Oil Platform",           # нефтяная платформа
    14: "Jellyfish",              # медуза
    15: "Sea snot",               # морская слизь
}

# Палитра RGB для визуализации маски
PALETTE = [
    (40, 40, 40),     # 0 Non-annotated — тёмно-серый
    (255, 0, 0),      # 1 Marine Debris — красный
    (0, 100, 0),      # 2 Dense Sargassum — тёмно-зелёный
    (0, 160, 0),      # 3 Sparse Floating Algae — зелёный
    (120, 120, 0),    # 4 Natural Organic Material — оливковый
    (0, 0, 200),      # 5 Ship — синий
    (255, 140, 0),    # 6 Oil Spill — оранжевый
    (0, 120, 140),    # 7 Marine Water — бирюзовый
    (100, 0, 100),    # 8 Sediment-Laden Water — фиолетовый
    (200, 200, 0),    # 9 Foam — жёлтый
    (0, 100, 100),    # 10 Turbid Water — тёмно-бирюзовый
    (100, 0, 0),      # 11 Shallow Water — тёмно-красный
    (180, 0, 180),    # 12 Waves & Wakes — розовый
    (0, 0, 120),      # 13 Oil Platform — тёмно-синий
    (120, 120, 120),  # 14 Jellyfish — серый
    (200, 200, 200),  # 15 Sea snot — светло-серый
]