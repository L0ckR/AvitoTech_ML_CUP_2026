# Независимый пересчёт парного пилота

`replay.py` собирает хронологический суффикс из исходных размеченных показов, восстанавливает ранги двух новых сидов и считает NDCG, парные доверительные интервалы и sign-flip p-value. Сверяет все 12 сравнений и значения по каждой из 2 396 лент с отчётом Kaggle. Проверяет четыре последовательности обучения, счётчики обновлений, исходные production-чекпойнты и SHA выходных артефактов. Внутри фиксированного гейта по длине ленты оба ансамбля получают тот же NDCG из исходного SID на всех 641 подходящих лентах.

Команда из корня проекта на скачанных результатах.

```bash
PYTHONPATH=/tmp/avito-neural-deps OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=4 \
  /home/lockr/projects/rsna-knee-clean-baseline/.venv/bin/python \
  experiments/target_039/randomized_refit/replay.py \
  --download /tmp/avito-fulltrain/target-039-results/randomized-refit-039 \
  --output /tmp/avito-fulltrain/randomized-refit-039-replay
```

Для проверки реализации использованы четыре архивных прогноза из прежнего objective-пилота. Независимый пересчёт совпал с реализацией из отправленного бандла по всем 12 сравнениям. Архивные числа в fixture не измеряют новый эксперимент. [Отчёт fixture](replay-fixture.json)
