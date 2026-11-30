# Результаты итогового эксперимента

Основная оценка выполнена студентом 30 ноября 2026 года в Google Colab на Tesla T4 с bitsandbytes NF4 и вычислениями FP16. Локальный прогон выполнен 27 ноября на CPU с динамическим int8. В обоих профилях использованы те же 180 валидационных и 200 отложенных обращений, одна ревизия Qwen и один промпт. Порог 0,55 выбран независимо для каждого профиля по validation.

| Система | Macro-F1 категории на T4 | Macro-F1 категории на CPU | Критичность распознана на T4 из 42 | Критичных эскалировано на T4 из 42 |
| --- | ---: | ---: | ---: | ---: |
| Majority | 0,0330 | 0,0330 | 0 | 0 |
| TF-IDF + Logistic Regression | 0,5912 | 0,5912 | 17 | 17 |
| Продукционные правила | 0,6745 | 0,6745 | 5 | 22 |
| Qwen | 0,6186 | 0,1385 | 15 | 17 |
| Гибрид | 0,7633 | 0,5377 | 10 | 13 |

На T4 парные скорректированные 97,5% интервалы для разности Macro-F1 категории гибрида составили [0,0087; 0,1934] относительно правил и [0,0557; 0,2383] относительно Qwen. TF-IDF сохранил лучший Macro-F1 приоритета 0,5568. Эскалация охватила 16,5% всех обращений у гибрида и 49,5% у правил. Измеренные различия относятся к двум полным профилям, в которых менялись вычислительное устройство, режим квантования и версии среды.

## Google Colab на Tesla T4

- Сводка качества, критичность, эскалации, время и интервалы. [Классификация](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/comparison.csv), [операционные показатели](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/operations.csv), [парные разности](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/paired_comparisons.csv), [bootstrap](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/bootstrap_intervals.csv).
- Настройка порога, предсказания по ID, матрицы ошибок и случаи расхождений. [Порог](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/threshold_validation.csv), [прогнозы](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/predictions/), [графики](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/figures/), [40 случаев](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/error_cases.csv), [190 расхождений](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/disagreements.csv).
- Фиксация данных и конфигурации перед тестом, идентификаторы прогонов и файловый журнал. [Протокол](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/test_freeze.json), [идентификаторы запусков](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/test_runs.json), [MLflow](../experiments/cuda_nf4_fp16-c80fff21a5f5/mlruns/).
- Дополнительный расчёт по сохранённой validation. Минимум взвешенных потерь 1,732 условной единицы на заявку, выбранный порог 0,55. [Таблица](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/cost_extension/validation_cost_sweep.csv), [веса и хеши](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/cost_extension/summary.json), [скрипт](../scripts/evaluate_cost_extension.py).

Импортирован исходный ZIP с SHA‑256 `85889c803b722b4b98209dcf72e90c85eb82f27a88a5f30af385700374264fab`. Файлы журнала ссылаются на исходную папку Google Диска в Colab. В локальной копии артефакты каждого прогона доступны внутри `mlruns/<experiment_id>/<run_id>/artifacts/`.

## Локальный CPU int8

Итоговый локальный прогон выполнен на зафиксированном test из 200 обращений в профиле `cpu_dynamic_int8`. Для каждой конфигурации журнал содержит прогнозы на одинаковых идентификаторах и метрики с отдельными срезами. Данные и окружение зафиксированы до начала оценки. Каталог прогонов расположен в [experiments/local_cpu_int8](../experiments/local_cpu_int8/).

- Настройка на validation, выбранный порог 0,55 и его run ID. [Таблица порогов](../experiments/local_cpu_int8/results/threshold_validation.csv), [график](../experiments/local_cpu_int8/results/figures/hybrid_threshold_validation.png), [выбор](../experiments/local_cpu_int8/results/validation_selection.json).
- Дополнительный подбор по стоимости на тех же 180 валидационных обращениях. Минимум составил 1,982 условной единицы на обращение на сетке от 0,00 до 0,55. Правило разрешения ничьих выбрало 0,55. [Таблица](../experiments/local_cpu_int8/results/cost_extension/validation_cost_sweep.csv), [веса и хеши](../experiments/local_cpu_int8/results/cost_extension/summary.json), [скрипт](../scripts/evaluate_cost_extension.py).
- Итоговые метрики качества, отказы, эскалации, критичность и задержки. [Классификация](../experiments/local_cpu_int8/results/comparison.csv), [операционные показатели](../experiments/local_cpu_int8/results/operations.csv), [графики и матрицы](../experiments/local_cpu_int8/results/figures/).
- Интервалы метрик и сравнения гибрида с правилами и Qwen. [Bootstrap](../experiments/local_cpu_int8/results/bootstrap_intervals.csv), [парные разности](../experiments/local_cpu_int8/results/paired_comparisons.csv).
- Индивидуальные предсказания, ошибки и несовпадающие решения. [Предсказания](../experiments/local_cpu_int8/results/predictions/), [40 ошибок](../experiments/local_cpu_int8/results/error_cases.csv), [198 расхождений](../experiments/local_cpu_int8/results/disagreements.csv).
- Происхождение результатов. [Фиксация протокола](../experiments/local_cpu_int8/results/test_freeze.json), [идентификаторы запусков](../experiments/local_cpu_int8/results/test_runs.json), [MLflow FileStore](../experiments/local_cpu_int8/mlruns/).

В FileStore сохранены локальные абсолютные URI. После переноса проекта на другой компьютер таблицы, прогнозы и исходные файлы артефактов остаются доступны по относительным путям выше и внутри `mlruns/<experiment_id>/<run_id>/artifacts/`. Новый запуск в Colab создаёт собственный журнал с путями на Диске.
