# Результаты итогового эксперимента

## Дополнительная проверка политики эскалации

Дополнительный запуск Colab на Tesla T4 подтверждён таблицами экспорта `cuda_nf4_fp16-3662627f82d5` и контрольными суммами файлов параметров MLflow. [Экспорт запуска](../docs/T4_FOLLOWUP_STATUS.md), [сверка журнала](../experiments/followup_t4/MLFLOW_VERIFICATION.md).

Повторный расчёт использовал сохранённые выводы правил и Qwen с 180 обращений исходной T4 validation. Исправленная политика с обязательным сохранением флага правил выбрала порог 0,55 при базовых условных весах. Она передаёт 77 из 180 заявок против 35 у исходной политики на таком же пороге. Четыре из 17 эталонно критичных заявок остаются без эскалации в обоих вариантах. При увеличении штрафа до 36 выбран 0,80, где без эскалации остаётся одна из 17. Это результаты development validation. [Валидационное сравнение](../experiments/followup_t4_validation_replay/threshold_validation.csv), [чувствительность](../experiments/followup_t4_validation_replay/cost_sensitivity.csv), [скрипт пересчёта](../scripts/replay_followup_validation.py).

Исторический validation содержал 17 критичных из 180, из которых гибрид распознал 12. В исходном test распознано 10 из 42. Среди эталонно критичных доля полного вывода правил снизилась с 17 из 17 до 24 из 42. Таблица включает русский и английский срезы. Подробный качественный аудит T4 охватывает 40 критичных и 20 некритичных выбранных случаев. [Сравнение частей](../experiments/followup_t4_validation_replay/historical_split_comparison.csv), [разбор](../docs/ERROR_ANALYSIS.md), [данные разбора](t4_reviewed_error_cases.csv).

В новом CPU int8-прогоне development validation повторена с действующей моделью и закреплёнными входами. При штрафах 6, 12, 24 и 36 выбрана политика `preserve_rules` с порогом 0,55. При базовом штрафе 12 её стоимость составила 2,3094 условной единицы на заявку. На таком же пороге исходная политика даёт 1,9817, снимая 59 сигналов правил. Все 59 относятся к некритичным обращениям. До оператора дошли 77 из 180 с сохранением флага и 18 из 180 по исходной политике. В обоих случаях 4 критичных из 17 остались без эскалации. [Сравнение порогов](../experiments/followup_local_cpu_int8/results/threshold_validation.csv), [чувствительность](../experiments/followup_local_cpu_int8/results/cost_sensitivity.csv), [фиксация](../experiments/followup_local_cpu_int8/results/test_freeze.json).

### Дополнительный test на CPU int8

25 декабря 2026 года выполнен полный прогон на новом наборе из 100 русскоязычных синтетических обращений в 20 семействах. Python 3.12.14, PyTorch 2.11.0+cpu, динамический int8, шесть потоков. Метки Codex подтверждены студентом. Обе политики гибрида оценены при пороге 0,55. [Манифест](../data/followup/manifest.json), [профиль и фиксация test](../experiments/followup_local_cpu_int8/results/test_freeze.json).

| Система | Macro-F1 категории | Macro-F1 приоритета | Распознано критичных из 20 | Эскалировано критичных из 20 | Критичных без эскалации из 20 | Эскалировано некритичных из 80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | 0,0435 | 0,1241 | 0 | 0 | 20 | 0 |
| TF-IDF + LogReg | 0,6172 | 0,6791 | 9 | 9 | 11 | 0 |
| Правила | 0,4350 | 0,2736 | 0 | 14 | 6 | 54 |
| Qwen | 0,1433 | 0,1326 | 0 | 1 | 19 | 6 |
| Исходный гибрид | 0,2785 | 0,2381 | 0 | 1 | 19 | 2 |
| Исправленный гибрид | 0,2785 | 0,2381 | 0 | 14 | 6 | 54 |

Гибриды выдали одинаковые категории и приоритеты по всем 100 обращениям. Исправление сохранило все 68 флагов правил. Исходная политика передала оператору 3 заявки, исправленная 68. Среди 65 дополнительных эскалаций 13 критичных и 52 некритичных. Полнота эскалации критичных выросла на 65 п. п. со скорректированным 97,5% интервалом [44,4; 85,7] п. п. на этой выборке. Разность Macro-F1 категории исправленного гибрида относительно правил составила −0,1565 со скорректированным 98,33% интервалом [−0,2536; −0,0331]. Вызовы Qwen в каждой политике охватили 68 из 100 обращений. [Проверка флагов по 100 ID из сохранённых CPU-прогнозов](followup_cpu_rule_escalation_audit.csv), [классификация](../experiments/followup_local_cpu_int8/results/comparison.csv), [маршрутизация](../experiments/followup_local_cpu_int8/results/operations.csv), [парные интервалы](../experiments/followup_local_cpu_int8/results/paired_comparisons.csv), [прогнозы по ID](../experiments/followup_local_cpu_int8/results/predictions/), [реестр](../experiments/followup_local_cpu_int8/results/test_runs.json), [MLflow](../experiments/followup_local_cpu_int8/mlruns/).

### Дополнительный test в Colab (CUDA/NF4)

Экспорт от 25 декабря 2026 года содержит метрики на 100 обращениях, включая 20 критичных. Устройство Tesla T4, PyTorch `2.14.1+cu130`, bitsandbytes `0.50.2` и пороги обеих политик подтверждены параметрами MLflow. На validation при базовом весе пропуска 12 выбран порог 0,55 со стоимостью 1,9650 на заявку у исправленной политики. При 0,75 стоимость равна 2,2667, при 0,80 — 2,2278. При весе 36 выбран 0,80. Для обеих политик при базовом пороге на validation четыре критичных из 17 остались без эскалации. [Подбор порога](../experiments/followup_t4/results/threshold_validation.csv), [чувствительность](../experiments/followup_t4/results/cost_sensitivity.csv), [сверка MLflow](../experiments/followup_t4/MLFLOW_VERIFICATION.md).

| Система | Macro-F1 категории | Macro-F1 приоритета | Распознано критичных из 20 | Критичных без эскалации из 20 | Эскалировано некритичных из 80 | Все эскалации из 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | 0,0435 | 0,1241 | 0 | 20 | 0 | 0 |
| TF-IDF + LogReg | 0,6172 | 0,6791 | 9 | 11 | 0 | 9 |
| Правила | 0,4350 | 0,2736 | 0 | 6 | 54 | 68 |
| Qwen | 0,4280 | 0,4156 | 6 | 14 | 22 | 28 |
| Исходный гибрид | 0,5017 | 0,3961 | 3 | 17 | 16 | 19 |
| Исправленный гибрид | 0,5017 | 0,3961 | 3 | 6 | 54 | 68 |

Полнота эскалации критичных выросла с 15% до 70% у исправленного гибрида. Парная разность составила +55 п. п. со скорректированным 97,5% ДИ от +30,0 до +81,3 п. п. Recall классификации критичных составил 15% у обоих гибридов с 95% ДИ от 0 до 36,8%. Macro-F1 категории у исправленного гибрида на 0,0667 выше правил и на 0,0736 выше Qwen. Оба скорректированных 98,33% ДИ включают ноль ([−0,0566; 0,1815] и [−0,0043; 0,1502]). TF-IDF получил лучший Macro-F1 категории и приоритета среди сравниваемых систем. [Классификация](../experiments/followup_t4/results/comparison.csv), [маршрутизация](../experiments/followup_t4/results/operations.csv), [интервалы](../experiments/followup_t4/results/bootstrap_intervals.csv), [парные разности](../experiments/followup_t4/results/paired_comparisons.csv).

По всем 100 ID исправленный гибрид сохранил каждую из 68 эскалаций правил. Аудит собран из таблицы расхождений и полного числа флагов в операционной сводке. Полные исходные прогнозы и JSON фиксации хранятся на Google Диске вместе с журналом MLflow. [Аудит по ID](followup_t4_rule_escalation_audit.csv), [состав экспорта](../experiments/followup_t4/README.md).

## Исходное сравнение CPU и T4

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
