# Воспроизведение сабмитов 5 декабря

Последний завершённый вариант в пределах 20% train получил **0,38703528** на всех 14 423 лентах и **0,38869536** на поздних 4 811. Нейросеть предсказывает факторы графа взаимодействий по эмбеддингу и категории объявления. В ансамбль четырёх LambdaMART ниже добавлено 12,5% разности стандартизованных прогнозов с нейросетевыми и исходными графовыми признаками. Изменения составили +0,000017 и −0,000031 соответственно. Оба парных 95%-х интервала включают ноль. После подготовки графа и ансамбля последний этап в окружении FDX воспроизводится командой `python -m experiments.target_040.dec04_signal.neural_cold`. [Сабмит](/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_signal_cache/collaborative/neural-cold/submission.parquet) · [Результаты и SHA-256](/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_signal_cache/collaborative/neural-cold/results.json) · [Подготовка графа](../dec04_signal/README.md)

При повторе с четырьмя новыми seed LambdaMART получил 0,38678439 на всей валидации и 0,38893566 на поздней волне. Среднее восьми моделей дало 0,38689225 и 0,38888628. Прирост первой четвёрки на всей валидации при повторе не подтвердился. [Парное сравнение](../dec05_teacher_gate/artifacts/native-trees/bagged-buyers/replication/results.json)

Четыре LambdaMART с разными seed, обученные на одних и тех же 42 429 ранних train-лентах, дали **0,3870187512** по всей локальной валидации и **0,3887264151** на поздней волне. Обе оценки получены на общей панели до 20% train. Это контрольный вариант эксперимента с выборками покупателей. Его сохранили после сравнения на val. Прирост к предыдущей модели составляет +0,000210 и +0,000048, оба 95%-х интервала включают ноль. SHA-256 `a3a3cde4aa2928905dba190f6cad99605be281f1d8901dbdd959326bd0dc049a`. [Сабмит](../dec05_teacher_gate/artifacts/native-trees/bagged-buyers/all-seeds/submission.parquet) · [Независимая пересборка и интервалы](../dec05_teacher_gate/artifacts/native-trees/bagged-buyers/all-seeds/results.json)

На общей 20%-й панели перенос оценки категорий из истории глубже восьми событий дал **0,3868091623** по всей локальной валидации и **0,3886788410** на поздней волне. Изменились первые места 54 из 28 595 тестовых лент. Прибавка к исходному ансамблю на всей валидации равна +0,0000253 с 95%-м интервалом от −0,0000705 до +0,0001319. SHA-256 файла `55bc38d49ec5db13ec894a1d19e9b2557e27aaa837c32fd253793500861e9d66`. [Сабмит](../dec05_student_stale_category/artifacts/stale-category-stochastic.parquet) · [Рецепт и измерения](../dec05_student_stale_category/README.md)

С ранее обученным на всём train FDX та же проверка дала **0,396631** на всём val и **0,397379** на поздней волне. Изменения к прежней архивной основе составили +0,000105 и −0,000014. Публичный скор итоговой смеси с присланными рангами пока неизвестен. [Архивная основа](../dec05_student_views/artifacts/stochastic-archive/verified/submission.parquet) · [Сабмит 80/10/10 с E155 и E125b](../dec05_student_views/artifacts/stochastic-archive/external/submission-leader80-e15510-e125b10.parquet) · [Проверка голосования по рангам](../dec05_student_views/artifacts/stochastic-archive/external/comparison.json)

У студента на 427 302 лентах усреднили восемь прогнозов с dropout и перенесли разность с обычным прогнозом в ансамбль на общей панели из 630 241 ленты. Получилось **0,386784** на всех 14 423 и **0,388660** на поздних 4 811. У исходного ансамбля 0,386716 и 0,388817. Оба 95%-х интервала разностей включают ноль. [Сабмит](../dec05_student_views/artifacts/stochastic-bounded/verified/submission.parquet) · [Проверка метрик и хеша](../dec05_student_views/artifacts/stochastic-bounded/verified/results.json)

Поправка LambdaMART к четырём FDX подняла результат ансамбля в пределах 630 241 train-лент до **0,386716** на всех 14 423 лентах и **0,388817** на поздних 4 811. Доля поправки зафиксирована на 12,5%. Пересборка в окружении FDX командой `python -m experiments.target_040.dec05_teacher_gate.release_tree` воспроизвела обе метрики и SHA-256. [Проверенный сабмит](../dec05_teacher_gate/artifacts/native-trees/verified/submission.parquet) · [Рецепт и интервалы](../dec05_teacher_gate/README.md) · [Проверка](../dec05_teacher_gate/artifacts/native-trees/verified/receipt.json)

У исходной смеси с долей студента 12,5% получилось **0,386596** по всем лентам и **0,388255** на поздней волне. Для неё сохранены входы совместных просмотров и частот, выбранные на ранних 2 052 лентах. Из корня проекта выполнить `bash experiments/target_040/dec05_student_views/release.sh`. Команда пересобрала файл из прогнозов трёх родителей, воспроизвела обе метрики и SHA-256. [Проверенный сабмит](../dec05_student_views/artifacts/verified/submission.parquet) · [Четыре варианта и интервалы](../dec05_student_views/README.md)

Ограниченный вариант с поправкой по расхождениям четырёх учителей получил 0,386400 по всем лентам и 0,388331 на поздней волне. После подготовки смеси 50/50 и обучения постоянных весов учителей его воспроизводит команда `python -m experiments.target_040.dec05_teacher_gate.offset_pool` в окружении FDX. [Сабмит](../dec05_teacher_gate/artifacts/offset-pool/submission.parquet) · [Метрики и состав обучающей выборки](../dec05_teacher_gate/README.md)

Позднее собрана ограниченная смесь с равными долями парного метаранкера и модели с признаками траектории. Она получила 0,386280 на всех 14 423 лентах и 0,388273 на поздних 4 811. Интервалы разностей с предыдущим файлом включают ноль. После подготовки двух родителей смесь воспроизводит команда `python -m experiments.target_040.dec05_pair_pool.combine_trajectory` в окружении FDX из корня проекта. [Сабмит](../dec05_pair_pool/artifacts/trajectory-equal/submission.parquet) · [Родители и измерения](../dec05_pair_pool/README.md)

| Файл | Все 14 423 ленты, buyer-OOF | Поздние 4 811 лент | Состав |
|---|---:|---:|---|
| [submission-strict20-uniform.parquet](../dec04_native/cohort-results/strict_gradient-submission.parquet) | **0,38595891** | **0,38779655** | Обучение в общей 20%-й панели, последний FDX на равномерной выборке |
| [submission-strict20.parquet](../dec04_native/density-results/strict_gradient-submission.parquet) | 0,38577622 | 0,38774155 | Та же основа, последний FDX на лентах, отобранных по сходству с test |
| [submission-historical.parquet](../dec05_joint/gradient-artifacts/historical-submission.parquet) | **0,39644765** | **0,39744814** | Архивный полный FDX, имитация внешних моделей и E125 |
| [submission-leader80-e15510-e125b10.parquet](../dec05_joint/gradient-artifacts/external/submission-leader80-e15510-e125b10.parquet) | — | — | Ранги предыдущего файла и двух присланных моделей с весами 80/10/10 |

У всех четырёх файлов Public пока неизвестен. Вес, вариант и эпоха выбраны на 2 069 ранних лентах. Для обучаемых по меткам покупателей используются прогнозы вне их фолда. Поздняя колонка использует хронологическую проверку. Срезы неоднократно использовались в проекте.

## Пересборка из сохранённых прогнозов

Из корня этой рабочей копии выполнить одну команду. Она пересчитывает ранние выборы и официальный NDCG, собирает все четыре Parquet и сверяет их SHA-256 с архивными. В файлах 2 904 806 уникальных пар `feed_id, item_id` в порядке шаблона, 28 595 лент и конечные значения `score` типа Float32.

```bash
experiments/target_040/dec05_release/run.sh --cohort --external
```

Файлы и `receipt.json` появятся в `/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_release`. Без флагов команда собирает `submission-strict20.parquet` и `submission-historical.parquet`. Флаг `--cohort` добавляет вариант с равномерным отбором, `--external` добавляет 80/10/10. Каталог можно задать через `--output`, два внешних файла через `--e155` и `--e125b`. Временные массивы остаются на томе с данными. [Проверенные метрики и полные SHA-256](receipt.json)

Для повтора нужны локальное окружение и `paths.toml` из `.cache/target040/fdx16p20`, распакованные reference и flat, `baseline.zip`, исходные шаблон и val, сохранённые массивы `dec04_stack` и прогнозы моделей в каталогах `dec04_adaptation`, `dec04_native`, `dec05_competitors` и `dec05_gradient`. Полный перечень сравниваемых родителей хранится в используемых кодом реестрах. Источники моделей и раскрытие фолдов приведены в соответствующих рецептах. [Реестр исторического ансамбля](../dec04_ensemble/mixer.py) · [Реестр обученных компонентов и официальный оценщик](../dec05_history_choice/evaluate.py)

Чтобы повторить дообучение ограниченных E125 и native FDX, нужны исходная E125, панели, готовые признаки и CUDA. В этой рабочей копии соответствующие этапы запускаются из корня проекта следующими командами. Скрипты используют сохранённые готовые этапы.

```bash
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
p=.cache/target040/fdx16p20/locked-env/bin/python
"$p" -m experiments.target_040.dec05_gradient.select
"$p" -m experiments.target_040.dec05_gradient.native_inputs
"$p" -m experiments.target_040.dec05_joint.gradient
experiments/target_040/dec04_native/run.sh --covis --panel panel-density160 exam-adapted
experiments/target_040/dec04_native/run.sh --covis --panel panel-density160 exam-uniform
experiments/target_040/dec05_release/run.sh --cohort --external
```

## Из чего получается скор

1. **Ограниченный train.** Общая панель содержит 630 241 из 3 151 208 лент. Исходная калибровка использует вторую эпоху E125, прогнозы native и content, признаки объявлений, совместные появления и модель кликов. К её скору добавляются 15% логита E125, дообученного ещё на 24 576 равномерно отобранных лентах из той же панели. После стандартизации внутри каждой ленты эта смесь даёт 0,38550040 на всей валидации. [Калибровка](../dec05_competitors/README.md) · [Отбор лент и измерения E125](../dec05_joint/README.md)
2. **Последние 15% ограниченного ансамбля.** К одной и той же смеси из п. 1 по отдельности добавляются 15% FDX ширины 192 с 28 входами, обученного на 160 000 лентах. Для отбора по сходству с test ранний срез выбрал эпоху 2, для равномерного отбора эпоху 4. Для двух вариантов разница «равномерный минус отобранный» составляет +0,000183 по всей валидации с парным 95%-м интервалом по покупателям от −0,000534 до +0,000898. На поздней волне разница +0,000055 с интервалом от −0,001196 до +0,001248. На test меняется первое место в 2 669 лентах. [Два обучения FDX](../dec04_native/README.md) · [Прямое пофидовое сравнение](../dec04_native/cohort-results/paired-to-previous.json)
3. **Архивный полный FDX.** Начальная смесь складывает нормальные квантили рангов трёх прогнозов. 40% даёт обученная по кликам поправка к архивным ранкерам, 30% — адаптированный FDX, 30% — имитация E155/E125b. Для имитации использованы внешние прогнозы на 22 791 тестовой ленте без меток действий. На 5 730 отдельных лентах оценивается ошибка имитации. Получается 0,39621425 на всех / 0,39680791 на поздних. После стандартизации внутри ленты 7,5% получает E125, для которого 24 576 train-лент отобраны по сходству градиентов. Архив включает полный FDX и трансдуктивное обучение на test. Объём train исходных внешних моделей неизвестен. [Имитация внешних рангов](../dec04_stack/README.md) · [Полные измерения после E125](../dec05_joint/gradient-artifacts/results.json)
4. **Внешние ранги.** Берутся средние ранги внутри каждой ленты с весами 80% у архивного файла из п. 3 и по 10% у настоящих E155 и E125b. При равенстве голосов учитываются ранг архивного файла и меньший item_id. В 2 744 тестовых лентах меняется первое место. Для двух внешних файлов доступны только прогнозы test, поэтому локальный NDCG конечной смеси неизвестен. [Хэши родителей и сверка по двум способам расчёта](../dec05_joint/gradient-artifacts/external/comparison.json)

## Обучение FDX заново на всём train

Следующая команда обучает два FDX-учителя и студента с дистилляцией и псевдолентами, заново обучает LambdaMART на 109 признаках с выходами FDX, собирает прежний полный ансамбль 80/10/10. Он использует сохранённые остальные модели и два присланных файла. Для отдельного запуска укажите новые каталоги на диске с данными. Повтор с теми же путями продолжает сохранённое обучение.

```bash
run=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/full-fdx-rerun
FDX_STUDENT_DIR="$run/student" \
FDX_TRANSFER_DIR="$run/transfer" \
FDX_RELEASE_DIR="$run/release" \
  experiments/target_040/fdx_transfer/run_full_best.sh
```

В готовом окружении нужны CUDA, подготовленные исходные эмбеддинги, 28 входных колонок, вероятности случайного порядка, прежние компоненты ансамбля и архив его 20%-й проверки. Обучение использует 3 151 208 лент / 246 745 836 кандидатов, ширину 192, до 256 событий истории. Каждая из трёх моделей проходит 10 эпох и 400 340 шагов. В предыдущем полном прогоне сумма времени обучения трёх моделей составила около 37 часов. Результаты команды — `$run/release/submission.parquet` и `metrics.json`. [Подготовка входов](../fdx_pilot/README.md) · [Полный рецепт](../fdx_transfer/README.md) · [Параметры, время и SHA предыдущего обучения](../fdx_transfer/result-full/metrics.json)

Именно предыдущий полный ансамбль получил **0,3856114276 Public**. Из его сохранённых прогнозов заново собран тот же SHA-256 `5fd8ba57b5b5aa8f16b78464654adc31b881e4130b3549748abc5590325ac1fe`. При подготовке этой инструкции повторялась только упаковка прежнего обучения. Результат полного переобучения всех экспериментальных компонентов из пп. 1–3 пока не измерялся. [Скриншот и сопоставление с выданным файлом](../fdx_transfer/result-full/public-ods.json)

## Архивный сабмит с усреднением по dropout

Для исходных полноразмерных весов используются прежний FDX и графовые компоненты. Основа воспроизводится из сохранённых моделей и прогнозов. При одинаковом числе потоков Polars повторная проверка также воспроизводит байты Parquet. В окружении FDX из корня проекта выполнить

```bash
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1
p=.cache/target040/fdx16p20/locked-env/bin/python
"$p" -m experiments.target_040.dec05_student_views.stochastic --archive
"$p" -m experiments.target_040.dec05_student_views.stochastic --archive --verify
d=experiments/target_040/dec05_student_views/artifacts/stochastic-archive
"$p" -m experiments.target_040.fdx_transfer.external_mix \
  --leader "$d/verified/submission.parquet" --e155 "$E155" --e125b "$E125B" \
  --weights 80 10 10 --output "$d/external"
```

Переменные `E155` и `E125B` задают пути к двум присланным Parquet. Для варианта только на 20% использовать первые две команды Python без `--archive`. [Рецепт исходного обучения FDX на всём train](../fdx_transfer/run_full_best.sh) · [Метрики и все 2 904 806 тестовых ключей архивной основы](../dec05_student_views/artifacts/stochastic-archive/verified/results.json) · [Проверка внешнего ансамбля](../dec05_student_views/artifacts/stochastic-archive/external/comparison.json)
