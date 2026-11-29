# Воспроизведение

## Как сопоставить модель с именем файла

В скриптах сохранены имена моделей из обучающих запусков. Они позволяют найти нужный чекпоинт или прогноз на диске.

| Роль в решении | Имя в файлах | Как читать |
| --- | --- | --- |
| Ранкер с подробной статистикой популярности | `w5_e10_base_s951` | В тексте команд сокращён до W5. Это идентификатор запуска. Модель ширины 128 училась 10 эпох по кликам. |
| Ранкер со счётчиком показов | `kd_light6_s268` | В командах обозначен как light. Это второй учитель ширины 128, с шестью эпохами обучения. |
| Две копии широкого ранкера | `kd_full192_pair_s126`, `kd_full192_pair_s127` | Одна архитектура ширины 192, одни и те же два учителя. Последнее число указывает случайную инициализацию. |

## Итоговый порядок на CPU

Для просмотра алгоритма достаточно Python 3.12 и демонстрации на двух лентах. Данные конкурса для этого примера не нужны.

```bash
python -m pip install -r requirements.txt
python demo.py
```

Чтобы получить файл финального сабмита, поместите шесть сохранённых прогнозов в один каталог.

| Файл | Содержимое |
| --- | --- |
| `residual_trajectory_slate.parquet` | Опорный порядок после поправок, колонки `feed_id, item_id, score` |
| `test_kd_light6_s268.parquet` | Прогнозы light, колонки `feed_id, item_id, trainonly, adapted` |
| `test_kd_full192_pair_s126.parquet` | Та же схема для первого студента |
| `test_kd_full192_pair_s127.parquet` | Та же схема для второго студента |
| `nn_w5_e10_base_s951_trainonly_test.npy` | Оценки W5 в исходном flat-порядке кандидатов |
| `nn_w5_e10_base_s951_n2cpv3s3_test.npy` | Оценки W5 после адаптации в том же порядке |

```bash
python build_submission.py --inputs artifacts --output .work/distilled_two_students.parquet --verify-inputs
```

Ключ строки — пара `feed_id, item_id`. Таблицы сопоставляются по ключу. У двух файлов NPY нет собственных ключей, поэтому экспорт первого студента должен сохранять исходный порядок кандидатов W5. Для исторических файлов этот контракт дополнительно проверяется по хешам. Для нового обучения с другой инициализацией опустите `--verify-inputs`. Итоговые поля — `feed_id, item_id, score`. Чем выше `score`, тем выше объявление. При равных вещественных оценках первым идёт меньший `item_id`.

При повторной сборке из сохранённых прогнозов совпали все байты принятого parquet. Результат содержит 2 904 806 объявлений в 28 595 лентах. [Хеши входов](../results/input_sha256.json) · [Хеш результата и версии библиотек](../results/reproduction.json).

## EDA

Распакуйте официальный архив и укажите через `AVITO_DATA` каталог `competition`, внутри которого находятся `train`, `val`, `test`. В Linux или Colab для запуска используйте следующие команды из корня проекта. В PowerShell переменная задаётся как `$env:AVITO_DATA = 'D:/datasets/competition'`.

```bash
python -m pip install -r requirements-analysis.txt
export AVITO_DATA=/path/to/competition
jupyter lab notebooks/eda.ipynb
```

## Обучение W5 и студентов

Вычислительные сценарии рассчитаны на Linux и одну CUDA GPU. Для штатных путей Colab смонтируйте Drive в `/content/drive` и положите архив в `MyDrive/avito_ml_2026/archives/competition.zip`. Первая команда ниже переносит и распаковывает его в чистый локальный каталог, сохраняя маркер для повторных запусков. W5 использует локальный кеш в `/content/avito_ml_2026` и записывает модели в `MyDrive/avito_ml_2026/runs`.

```bash
python training/recover_distillation.py --stage-only
python training/reproduce.py preflight
python training/reproduce.py setup
python training/reproduce.py prepare
python training/reproduce.py single
```

Шаг `setup` создаёт зафиксированное окружение; `prepare` строит плоское представление лент и признаки; `single` обучает и адаптирует W5. Исходный загрузчик этой стадии требует 55 GiB свободной видеопамяти. Для широких студентов используется другой загрузчик: статистики кандидатов хранятся в RAM и переносятся на GPU для текущего батча. Так оба поздних обучения прошли на L4. [Загрузка батчей](../training/host_split.py).

```bash
python training/recover_distillation.py
python training/recover_distillation.py --second-seed
```

Первый вызов проверяет W5, обучает light, рассчитывает мягкие цели и обучает студента 126. Второй использует те же цели для студента 127. Для каждого ранкера сохраняются train-only и адаптированные прогнозы. Для adaptation используются пять групповых фолдов по пользователям и три seed. На validation сравниваются OOF-прогнозы, на test усредняются прогнозы адаптированных моделей.

По умолчанию эти две команды проверяют SHA-256 исходного W5 и его train-only validation NDCG. Для своего заново обученного W5 передайте обеим командам `--parent-sha256 <хеш вашего pt> --reference-ndcg <его полный validation NDCG до адаптации>`. Для независимого запуска используйте отдельный каталог проекта Drive или чистую рабочую среду с пустым каталогом результатов. Один и тот же каталог позволяет продолжить прерванное обучение.

## Как получить опорное ранжирование

1. Сохранённый CatBoost на полных лентах и его отчёт нужны для расчёта признака прежнего дерева. Сценарий `training/frozen_tree.py score` загружает `model.cbm` и записывает `tree_val.npy`, `tree_test.npy`. Соберите пакет командой `python history/materialize.py unified_signals --output .work/unified`. Для этой стадии укажите `PYTHONPATH=.work/unified:history/runners/catboost_diagnostic`. Используются CUDA-совместимый PyTorch, CatBoost 1.2.8 и зависимости из `history/requirements.txt`. [Модель дерева](../history/runners/catboost_diagnostic) · [Сценарий инференса](../training/frozen_tree.py).
2. Сохраните эти два массива под именами `frozen_full80_val.npy`, `frozen_full80_test.npy` рядом с прогнозами W5 в `runs/baseline_opus_aeb69b77/compact/runs/predictions`. Команда `python training/residual_tree.py --task CPU` обучает остаточную поправку и пишет в `runs/residual_catboost_v1` два входа следующей стадии: `residual_catboost.parquet` и `avito_validation_scores.parquet`. В командах ниже предполагается, что они лежат в `artifacts`.
3. В одном каталоге сигналов обучите модель следующего действия, затем ранкер на полных лентах. Второй использует чекпоинт первого.

```bash
python training/trajectory.py --raw /content/avito_ml_2026/competition --out .work/trajectory --sequences 360000 --epochs 3
python training/trajectory_slates.py --raw /content/avito_ml_2026/competition --out .work/trajectory --feeds 550000 --epochs 4
python analysis/trajectory_rerank.py --supervised --audit artifacts/avito_validation_scores.parquet --signals .work/trajectory --incumbent artifacts/residual_catboost.parquet --out .work/correction
```

Для последней команды валидационная таблица содержит ключи кандидатов, `user_id`, `timestamp`, `target`, train-only оценку `base_score` и OOF-оценку `residual_score`. Выход успешной исторической проверки — `residual_trajectory_slate.parquet`. С ним и пятью остальными входами можно вернуться к CPU-сборке в начале инструкции.

Исходный parquet конкурса, индивидуальные прогнозы, веса и промежуточные кеши в репозиторий не входят. Исторические сценарии диагностики могут дополнительно читать архивные прогнозы для конкретного сравнения. Агрегированные результаты доступны без доступа к этим файлам. [Отчёты по дистилляции](../analysis/distillation_results_20261126) · [Оценка финала](../analysis/distillation_results_20261128).
