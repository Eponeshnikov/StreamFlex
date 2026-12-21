# Хранение данных StreamFlex

[Карта CIR Lab](CIR_LAB.html) · [Как читать результаты](../pages/cir_comparison/README.md)

```text
datasets/                          JSON, MAT    Измерения и входы съёмки
sionna-scenes/acquisitions/        XML, меши    Геометрия расчёта и визуализации
output_data/plugins/positions/     JSON, планы  Сценарий и временная шкала
    ↓
CIR Generator ──→ .cache/cir_generator/         Канал для повторных расчётов
    │         └─→ output_data/rays/             Пути, объекты, выбранные XYZ
    ↓
Optimal Receiver → Results Saver
    ├─ output_data/plugins/resultsaver/          Parquet с отсчётами ИХ
    │    └─ .cir_index/                         Точки, оси, ссылки на отсчёты
    └─ Peak Processing → output_data/peak_windows/
        └─ Dataset Preparation → output_data/peak_datasets/ → Keygen
```

Для конкретной серии откройте **CIR Lab → Карта данных**. Вкладка сопоставляет файлы по идентификатору съёмки и ссылкам на предыдущий этап.

Ядро задаёт интерфейсы чтения и записи файлов. Рабочие конфиги и файлы данных хранятся локально. Каталоги приложения создаются при установке данных или при первом сохранении результатов.

- `pages/local/configs/` содержит настройки экземпляра.
- `datasets/` и `sionna-scenes/` содержат входные данные и сцены.
- `output_data/` содержит результаты, модели и данные стадий конвейера.
- `snapshots/` содержит сохранённые сеансы.

Управление данными и перенос между машинами входят в Pages. [Схема хранения приложения](../pages/DATA_LAYOUT.md) · [Backup & Restore](../pages/backup/README.md).
