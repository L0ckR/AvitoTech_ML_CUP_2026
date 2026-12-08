# Отбор истории обучаемой функцией внимания

У исходного Transformer косинус товарных векторов выбирает 16 из 256 событий. Затем обученная проекция и тип события меняют веса внутри этой шестнадцатки. По мотивам Kuaishou TWIN проверяем одну замену — используем итоговый логит внимания уже при отборе событий. Число параметров, состав значений и число извлекаемых событий совпадают у двух моделей. [Статья TWIN](https://arxiv.org/abs/2302.02352) · [Исходный блок с лицензией MIT](https://github.com/hivaze/avito-personal-ranking-2026/blob/aeb69b77d3c23fc5ce05d126a0899a65fe4e7027/avito_ranker/model/blocks.py)

Сначала сравниваем два обучения на одинаковых ранних случайных лентах, с одинаковыми начальными весами, батчами, dropout и количеством шагов. Проверка использует полную NDCG на 2 069 и 4 811 более поздних лентах. В расширенном опыте обе ветки учатся на одинаковых официальных train-шардах, со вспомогательной целью по позиции и исключением известных покупателей val/test. Для измерения используются все кандидаты. Выходы отдельных ранкеров сохраняются с ключами, что позволяет сравнить варианты по каждой ленте. Контрольные точки и прогнозы сохраняются в кэше проекта. Для масштаба приводим подтверждённый Public SWA512 0,3805165794.

В четырёх эпохах каждая модель видела 7 533 ленты и 726 714 кандидатов за эпоху. Ранняя полная NDCG составила 0,359683 у согласованного отбора и 0,359820 у контроля. На позднем срезе получено 0,366500 против 0,366124. Поздний 95% интервал разности — от −0,000267 до +0,001018. [Парный результат и конфигурация](randomized-4.json)

Для повторения склонируйте MIT-репозиторий в `.cache/target040/reference` на ревизии `aeb69b77d3c23fc5ce05d126a0899a65fe4e7027` и распакуйте официальный архив в `.cache/target040/raw`. Из корня проекта в Linux с PyTorch 2.8, NumPy, SciPy, Polars, fsspec и PyArrow выполните

```bash
export PYTHONPATH=".cache/target040/reference"
python -m experiments.target_039.large_signal_search.retrieved_history_ranker.muon --prepare
python -m experiments.target_040.aligned_history.train --raw .cache/target040/raw/competition --output .cache/target040/aligned-val-r01 --source val --epochs 4 --stop 4 --evaluate 4
python -m experiments.target_040.aligned_history.compare --raw .cache/target040/raw/competition --folder .cache/target040/aligned-val-r01 --milestone 4 --output experiments/target_040/aligned_history/randomized-4.json
```
