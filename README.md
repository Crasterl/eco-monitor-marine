# Eco-Monitor: обнаружение загрязнения моря по снимкам Sentinel-2

## О проекте
Прототип модуля экологического мониторинга: по 11-канальному снимку Sentinel-2 определяет попиксельную карту классов (морской мусор, нефтяные пятна, корабли, вода, водоросли и т.д.). Используется предобученная модель MariNeXt (MADOS).

## Проблема
Традиционный мониторинг акваторий трудоёмок и медленен. Нужен автоматический инструмент, который по спутниковым данным выделяет загрязнения и объекты.

## Решение
- Вход: 11 каналов Sentinel-2 (10 м / 20 м / 60 м), патч 240x240.
- Модель: MariNeXt (предобученные веса marinext_1.pth), 15 классов.
- Выход: попиксельная маска классов + цветная визуализация и overlay.

## Структура проекта
- src/config.py — пути, палитра, названия классов
- src/model_loader.py — загрузка MariNeXt и весов
- src/patch_loader.py — сборка 11 каналов из MADOS
- src/predictor.py — инференс и визуализация
- src/main.py — точка входа
- docs/images/ — real_rgb.png, real_mask.png, real_overlay.png
- notebooks/ — блокнот с установкой окружения и запуском

## Запуск
```bash
cd /content/eco-monitor-marine && conda run -n mados python -u src/main.py --scene Scene_132 --idx 1 --out docs/images
```

## Классы MADOS (15)
| № | Класс | Цвет на маске |
|---|---|---|
| 0 | Non-annotated | тёмно-серый |
| 1 | Marine Debris | красный |
| 2 | Dense Sargassum | тёмно-зелёный |
| 3 | Sparse Floating Algae | зелёный |
| 4 | Natural Organic Material | оливковый |
| 5 | Ship | синий |
| 6 | Oil Spill | оранжевый |
| 7 | Marine Water | бирюзовый |
| 8 | Sediment-Laden Water | фиолетовый |
| 9 | Foam | жёлтый |
| 10 | Turbid Water | тёмно-бирюзовый |
| 11 | Shallow Water | тёмно-красный |
| 12 | Waves & Wakes | розовый |
| 13 | Oil Platform | тёмно-синий |
| 14 | Jellyfish | серый |
| 15 | Sea snot | светло-серый |

## Ограничения
- Модель принимает только 11-канальные снимки Sentinel-2 (обычные RGB-фото не подходят).
- MADOS использует разреженную разметку (sparse annotations).
- Из-за дисбаланса классов в MADOS модель склонна к ложным срабатываниям по классу Oil Spill (нуждается в доработке).

## Ссылки
- MADOS / MariNeXt: https://github.com/gkakogeorgiou/mados
- Датасет MADOS: https://doi.org/10.5281/zenodo.10664073

## Данные и веса
- Датасет MADOS: скачать с https://doi.org/10.5281/zenodo.10664073 и распаковать так, чтобы путь был /content/MADOS/MADOS/Scene_*.
- Веса MariNeXt: взять из репозитория https://github.com/gkakogeorgiou/mados (Readme, раздел Evaluate MariNeXt, папка MariNeXt на Google Drive). Положить в /content/mados/marinext/trained_models/1/marinext_1.pth.
- Окружение: Miniconda + Python 3.8.12 + GDAL 3.3.2 + PyTorch 1.11 + mmcv (шаги установки — в notebooks/).
