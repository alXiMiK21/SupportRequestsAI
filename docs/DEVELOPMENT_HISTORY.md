# История разработки проекта

История версий проекта состоит из двух основных коммитов. `3968888` от 30 ноября 2026 года фиксирует исходную курсовую работу, `803c3d7` от 25 декабря 2026 года — правки после рецензии. Между коммитами прошло 24 дня 2 часа 36 минут. Архивы и журналы экспериментов дополняют эту историю. Время в таблице московское.

| Дата | Изменение | Подтверждение |
| --- | --- | --- |
| 27.11.2026, 11:21 | Рабочая копия задания появилась в локальной истории VS Code. | Снимок `docs/CODEX_TASK.md` из VS Code Local History с отметкой 11:21:47.676. SHA-256 `903248796311ed72a9ac39f5cc5cb633d48ddcfc31e6321980e267150a1ead22` совпадает с текущим файлом. [Задание](CODEX_TASK.md). |
| 27.11.2026, 11:40–11:50 | Составлены две партии разработки и отложенные 100 текстов. Добавлены поля происхождения, выполнены подготовка и проверка разбиений. | Архивные записи вызовов Codex, сверка всех 500 записей и опубликованные SHA-256. [Происхождение партии](RU_GENERATION_PROVENANCE.md), [манифест подготовки](../data/eval/preparation_manifest.json). |
| 27.11.2026, 12:37–12:47 | Выполнена исходная оценка CPU int8 на 180 заявках validation и 200 заявках test после фиксации разметки. | Валидационный run `eb89b6a9190447ad9eb7c91b98decff4` в 12:37:02 и test-run гибрида `e22719d499134f93981cc23567c895b8` в 12:46:58. Время взято из MLflow. [Выбор порога](../experiments/local_cpu_int8/results/validation_selection.json), [зафиксированные параметры](../experiments/local_cpu_int8/results/test_freeze.json), [журнал](../experiments/local_cpu_int8/mlruns/). |
| 30.11.2026, 21:23–21:27 | Студент выполнил исходный ноутбук в Colab на Tesla T4. Сохранены предсказания, метрики, настройка порога и файловый журнал. | Валидационный run `0bbf1d4c23c0430397a0493ec5836d23` в 21:23:33 и test-run гибрида `85469576b9e04ede99f592d145ec48c7` в 21:26:36. Сверен исходный скачанный архив Colab. [Выбор порога](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/validation_selection.json), [журнал](../experiments/cuda_nf4_fp16-c80fff21a5f5/mlruns/), [происхождение импорта](../results/README.md#google-colab-на-tesla-t4). |
| 30.11.2026, 23:16:16 | Опубликован исходный снимок курсовой работы `3968888` со старыми версиями ноутбука, исходной выборкой и двумя профилями оценки. | В Git сохранены коммит и дерево `39caac38af1abe4744a9891fabf304299b9d67ed`. В reflog обновление `origin/master` в 23:17:54. [Коммит GitHub](https://github.com/alXiMiK21/SupportRequestsAI/commit/3968888edaf6277b5383dc3383622bd3b2a92099). |
| 24.12.2026 | Подготовлены 100 новых обращений, сделан подробный разбор 60 обращений исходного T4 и пересчёт политики на сохранённых T4-ответах validation. | Дата генерации указана в манифесте нового набора. Сводка пересчёта хранит исходный run ID, хеш кэша T4 и признак `fresh_test_evaluated: false`. [Подготовка набора](../data/followup/preparation_manifest.json), [разбор ошибок](ERROR_ANALYSIS.md), [сводка пересчёта](../experiments/followup_t4_validation_replay/summary.json). |
| 25.12.2026, 00:17–00:34 | После подтверждения меток выполнен новый тест CPU int8 на 100 обращениях с двумя политиками эскалации. | Валидационный run `013fa95c6c56442fae6f9969eeb7b16d` в 00:17:46 и test-run исправленного гибрида `3c1b148ae1944848a92802d2f97e03f0` в 00:29:29. Реестр всего test сохранён после окончания шести запусков. [Манифест](../data/followup/manifest.json), [фиксация](../experiments/followup_local_cpu_int8/results/test_freeze.json), [реестр](../experiments/followup_local_cpu_int8/results/test_runs.json), [журнал](../experiments/followup_local_cpu_int8/mlruns/). |
| 25.12.2026, 01:52:59 | Опубликован снимок правок `803c3d7` с новой политикой, обновлённым ноутбуком, зафиксированным дополнительным набором и результатами CPU. | Дерево `103f6042ae608744541a582969d88ffec01156f6`. В reflog обновление `origin/master` в 01:53:26. [Коммит GitHub](https://github.com/alXiMiK21/SupportRequestsAI/commit/803c3d7f0a5e29e7dda546014f28f7b1268991f8). |
| 25.12.2026, 01:58–02:01 | Сохранён экспорт дополнительного прогона Colab на Tesla T4 на 100 обращениях. | Времена взяты из метаданных Google Диска. Восемь CSV сверены по SHA-256. Устройство, выборки и порог подтверждены сверкой файлов параметров MLflow. [Экспорт](../experiments/followup_t4/README.md), [сверка MLflow](../experiments/followup_t4/MLFLOW_VERIFICATION.md). |

## Архивы

| Артефакт | SHA-256 | Что сверено |
| --- | --- | --- |
| `Кузьмин_КТсо4-5_материалы_проекта.zip` | `53d2d7b1829b65d24f1e7a1da5ae464570385335fd72e3a6c00468b9e5fa6fc6` | Ноутбук и исходные RU-данные совпадают с коммитом `3968888`. Архив сохранён в [снимке ноябрьской версии](https://github.com/alXiMiK21/SupportRequestsAI/tree/3968888edaf6277b5383dc3383622bd3b2a92099). |
| `Кузьмин_КТсо4-5_материалы_проекта_после_правок.zip` | `0404774a5e8e642766a6621cbaa7a125cf116e96c6c5b0fc47edc237cc372f83` | Ноутбук, манифест дополнительного теста и реестр CPU совпадают с коммитом `803c3d7`. Архив сохранён в [снимке декабрьских правок](https://github.com/alXiMiK21/SupportRequestsAI/tree/803c3d7f0a5e29e7dda546014f28f7b1268991f8). |
| Скачанный архив Colab `cuda_nf4_fp16-c80fff21a5f5-20261130T184207Z-1-001.zip` | `85889c803b722b4b98209dcf72e90c85eb82f27a88a5f30af385700374264fab` | ZIP читается. Из исходного архива сверены выбор порога, фиксация test, реестр запусков и прогнозы гибрида. Все четыре файла совпадают с [импортом T4](../experiments/cuda_nf4_fp16-c80fff21a5f5/results/). |

Контрольная сумма связывает файл с проверенной копией. Для дат запусков использованы внутренние записи MLflow, для дат снимков Git — коммиты и reflog. Метаданные файловой системы и ZIP служат ориентирами поиска.

## Критерий A5

Для проверки A5 представлены два опубликованных коммита и датированные артефакты из таблицы. Локальный `git rev-list --all --count` вернул `2`, на GitHub в ветке `master` опубликованы те же два коммита. [Критерии и подтверждения](REQUIREMENTS_TRACEABILITY.md), [история GitHub](https://github.com/alXiMiK21/SupportRequestsAI/commits/master/).

## Команды проверки

Из корня проекта доступны следующие операции чтения.

```bash
git log --all --format='%H %T %aI %cI %s'
git reflog --all --date=iso-strict
git fsck --full --no-reflogs --no-progress
git diff --stat 3968888 803c3d7
sha256sum ./*.zip
git show 3968888:notebooks/main_experiment.ipynb | sha256sum
git show 803c3d7:notebooks/main_experiment.ipynb | sha256sum
git show 803c3d7:experiments/followup_local_cpu_int8/results/test_runs.json | sha256sum
```
