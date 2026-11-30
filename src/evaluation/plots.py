"""Render experiment reports from measured metrics and confusion matrices."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


SYSTEM_NAMES = {
    "majority": "Majority",
    "tfidf_logreg": "TF-IDF + LR",
    "rules": "Правила",
    "small_llm": "Малая LLM",
    "hybrid": "Гибрид",
    "tfidf_logreg_en_train": "TF-IDF + LR, EN train",
}
TARGET_NAMES = {"category": "Категория", "priority": "Приоритет", "responsible_team": "Группа поддержки"}
QUALITY = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "macro_precision": "Macro-Precision",
           "macro_recall": "Macro-Recall", "weighted_f1": "Weighted-F1"}
OPERATIONS = {"critical_recall": "Recall критичных", "escalation_rate": "Доля эскалаций",
              "abstention_rate": "Доля отказов", "llm_call_rate": "Доля вызовов LLM"}


def _store(figure, path: Path, pyplot) -> Path:
    figure.savefig(path, dpi=160, bbox_inches="tight")
    pyplot.close(figure)
    return path


def _bars(axis, names: list[str], metrics: Mapping, reports: Sequence[Mapping]):
    locations = np.arange(len(names))
    width = 0.82 / len(metrics)
    for index, (metric, label) in enumerate(metrics.items()):
        values = [report[metric] for report in reports]
        axis.bar(locations + width * (index - (len(metrics) - 1) / 2), values, width, label=label)
    axis.set_xticks(locations, names, rotation=15, ha="right")
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)


def _score_figures(output: Path, pooled: Mapping, pyplot) -> list[Path]:
    names = [SYSTEM_NAMES.get(system, system) for system in pooled]
    figures = []
    for target, name in TARGET_NAMES.items():
        fig, axis = pyplot.subplots(figsize=(9, 4.4), layout="constrained")
        _bars(axis, names, QUALITY, [report["tasks"][target] for report in pooled.values()])
        axis.set_title(f"Метрики классификации. {name}")
        axis.set_ylim(0, 1.04)
        axis.legend(ncols=3, fontsize=8)
        figures.append(_store(fig, output / f"quality_{target}.png", pyplot))

    reports = [report["operations"] for report in pooled.values()]
    fig, (axis, latency) = pyplot.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
    _bars(axis, names, OPERATIONS, reports)
    axis.set_title("Критичность и работа маршрутизации")
    axis.set_ylim(0, 1.04)
    axis.legend(ncols=2, fontsize=8)
    latency_stats = {"latency_s_mean": "Среднее", "latency_s_median": "Медиана", "latency_s_p95": "P95"}
    _bars(latency, names, latency_stats, reports)
    latency.set_title("Время на обращение")
    latency.set_ylabel("секунды")
    latency.legend(ncols=3, fontsize=8)
    figures.append(_store(fig, output / "operations.png", pyplot))
    return figures


def _confusion_figures(output: Path, pooled: Mapping, pyplot) -> list[Path]:
    figures = []
    for system, report in pooled.items():
        fig, axes = pyplot.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
        fig.suptitle(f"Матрицы ошибок. {SYSTEM_NAMES.get(system, system)}")
        matrices = report["confusion_matrices"]
        for (target, matrix), axis in zip(matrices.items(), axes, strict=True):
            counts = np.asarray(matrix["counts"], dtype=int)
            colors = np.asarray(matrix["row_normalized"], dtype=float)
            axis.imshow(colors, cmap="Blues", vmin=0, vmax=1)
            for (row, column), value in np.ndenumerate(counts):
                axis.text(column, row, str(value), ha="center", va="center",
                          color="white" if colors[row, column] > 0.58 else "#10223d", fontsize=8)
            axis.set_xticks(range(len(matrix["prediction_labels"])), matrix["prediction_labels"], rotation=35, ha="right")
            axis.set_yticks(range(len(matrix["true_labels"])), matrix["true_labels"])
            axis.tick_params(labelsize=8)
            axis.set_xlabel("Прогноз")
            axis.set_ylabel("Эталон")
            axis.set_title(TARGET_NAMES[target])
        figures.append(_store(fig, output / f"confusion_{system}.png", pyplot))
    return figures


def _threshold_figure(output: Path, rows: Sequence[Mapping], pyplot) -> Path:
    points = sorted((row for row in rows if row.get("threshold") is not None), key=lambda row: row["threshold"])
    thresholds = [float(row["threshold"]) for row in points]
    metrics = {
        "category_macro_f1": "Macro-F1 категории",
        "critical_recall": "Recall критичных",
        "critical_without_escalation_count": "Критичные без эскалации",
        "llm_call_rate": "Доля вызовов LLM",
    }
    fig, axes = pyplot.subplots(2, 2, figsize=(10, 7), layout="constrained")
    fig.suptitle("Подбор порога гибрида. Валидационная выборка")
    for axis, (key, name) in zip(axes.ravel(), metrics.items(), strict=True):
        axis.plot(thresholds, [float(row[key]) for row in points], marker=".", linewidth=1.5)
        for row in points:
            if row.get("selected"):
                axis.axvline(float(row["threshold"]), linestyle="--", linewidth=1.25, color="#9c4728")
        axis.set_xlabel("Порог переключения")
        axis.set_title(name)
        axis.grid(alpha=0.25)
        if key != "critical_without_escalation_count":
            axis.set_ylim(-0.03, 1.03)
    return _store(fig, output / "hybrid_threshold_validation.png", pyplot)


def save_evaluation_plots(output_dir: Path, system_reports: Mapping,
                          threshold_rows: Sequence[Mapping] | None = None) -> list[Path]:
    """Save pooled comparison, confusion and validation-threshold figures as PNG files."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pooled = {name: slices["pooled"] for name, slices in system_reports.items()}
    figures = _score_figures(output, pooled, pyplot) + _confusion_figures(output, pooled, pyplot) if pooled else []
    if threshold_rows:
        figures.append(_threshold_figure(output, threshold_rows, pyplot))
    return figures
