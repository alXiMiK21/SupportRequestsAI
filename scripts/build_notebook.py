"""Build the standalone Colab notebook for the follow-up experiment."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from textwrap import dedent, wrap
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("data/eval/manifest.json")
DATA_FILES = tuple(Path(f"data/processed/{split}.csv") for split in ("train", "validation"))
FOLLOWUP_MANIFEST = Path("data/followup/manifest.json")
FOLLOWUP_TEST = Path("data/followup/test.csv")


def package(root: Path) -> bytes:
    """Package sealed development data and include a fresh test only after review."""
    manifest_bytes = (root / MANIFEST).read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["state"] != "test_data_sealed" or manifest["manual_review"]["status"] != "confirmed":
        raise ValueError("The original dataset manifest must be sealed")

    files = {MANIFEST: manifest_bytes, Path("requirements.txt"): (root / "requirements.txt").read_bytes()}
    license_path = Path("data/LICENSE-IT-TICKET-TRIAGE.txt")
    files[license_path] = (root / license_path).read_bytes()
    for relative in DATA_FILES:
        payload = (root / relative).read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest["file_sha256"][relative.as_posix()]:
            raise ValueError(f"Dataset differs from its sealed SHA-256: {relative}")
        files[relative] = payload

    followup_paths = (FOLLOWUP_MANIFEST, FOLLOWUP_TEST)
    available = [relative for relative in followup_paths if (root / relative).is_file()]
    if available and len(available) != len(followup_paths):
        raise ValueError("The reviewed follow-up test requires both a manifest and a CSV")
    if available:
        followup_manifest_bytes = (root / FOLLOWUP_MANIFEST).read_bytes()
        followup_manifest = json.loads(followup_manifest_bytes)
        if (followup_manifest.get("state") != "followup_test_sealed"
                or followup_manifest.get("manual_review", {}).get("status") != "confirmed"):
            raise ValueError("The follow-up test needs confirmed manual review and a seal")
        followup_test_bytes = (root / FOLLOWUP_TEST).read_bytes()
        files.update({FOLLOWUP_MANIFEST: followup_manifest_bytes, FOLLOWUP_TEST: followup_test_bytes})
        for relative in (*DATA_FILES, FOLLOWUP_TEST):
            if hashlib.sha256(files[relative]).hexdigest() != followup_manifest["file_sha256"][relative.as_posix()]:
                raise ValueError(f"Data differ from the sealed follow-up SHA-256: {relative}")

    for directory, pattern in (("src", "*.py"), ("configs", "*.yaml")):
        for path in (root / directory).rglob(pattern):
            relative = path.relative_to(root)
            if path.is_file() and not path.is_symlink() and not any(part.startswith(".") for part in relative.parts):
                files[relative] = path.read_bytes()

    required = {Path(f"configs/{name}.yaml") for name in ("data", "models", "rules", "experiment", "followup")}
    required.update(Path(f"src/evaluation/{name}.py") for name in ("run", "environment", "followup"))
    missing = sorted(required.difference(files))
    if missing:
        raise FileNotFoundError(f"Missing notebook inputs: {', '.join(path.as_posix() for path in missing)}")

    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path, payload in sorted(files.items()):
            entry = ZipInfo(path.as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, payload, compress_type=ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


def cell(identifier: str, content: str, *, kind: str = "code", metadata: dict | None = None) -> dict:
    result = {
        "cell_type": kind,
        "id": identifier,
        "metadata": metadata or {},
        "source": dedent(content).strip().splitlines(keepends=True),
    }
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook(archive: bytes) -> dict:
    digest = hashlib.sha256(archive).hexdigest()
    test_members = {FOLLOWUP_MANIFEST.as_posix(), FOLLOWUP_TEST.as_posix()}
    with ZipFile(io.BytesIO(archive)) as bundle:
        validation_files = {
            member: hashlib.sha256(bundle.read(member)).hexdigest()
            for member in sorted(set(bundle.namelist()) - test_members)
        }
    validation_digest = hashlib.sha256(json.dumps(validation_files, sort_keys=True).encode("ascii")).hexdigest()
    embedded = "\n".join(wrap(base64.b64encode(archive).decode("ascii"), width=96))
    install_payload = (
        '# @title Распаковка зафиксированного проекта { display-mode: "form" }\n'
        f'ARCHIVE_SHA256 = "{digest}"\nVALIDATION_BUNDLE_SHA256 = "{validation_digest}"\n'
        f'PAYLOAD = """\n{embedded}\n"""\n'
    )
    install_payload += dedent('''
        import base64
        import hashlib
        import io
        import tempfile
        from pathlib import Path, PurePosixPath
        from zipfile import ZipFile

        packed = base64.b64decode("".join(PAYLOAD.split()), validate=True)
        if hashlib.sha256(packed).hexdigest() != ARCHIVE_SHA256:
            raise RuntimeError("Архив проекта не совпадает с зафиксированным SHA-256.")

        ROOT = Path(tempfile.mkdtemp(prefix="supportrequestsai-", dir="/content"))
        with ZipFile(io.BytesIO(packed)) as archive:
            members = archive.infolist()
            if len({member.filename for member in members}) != len(members):
                raise ValueError("В архиве повторяются пути.")
            for member in members:
                relative = PurePosixPath(member.filename)
                if relative.is_absolute() or ".." in relative.parts or "\\\\" in member.filename or member.is_dir():
                    raise ValueError(f"Недопустимый путь в архиве: {member.filename}")
                target = ROOT.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
        del PAYLOAD, packed
        print(f"Рабочий каталог: {ROOT}")
        print(f"Архив SHA-256: {ARCHIVE_SHA256}")
    ''')

    cells = [
        cell("overview", """
            # ИИС. Триаж обращений в ИТ-поддержку

            Вариант № 5. Дополнительный эксперимент проверяет сохранение эскалаций правил в гибридной маршрутизации. Политики и порог сравниваются по стоимости и безопасности на validation. Итоговое сравнение систем запускается при наличии новой отложенной выборки с подтверждённой ручной разметкой и зафиксированными хешами.

            Откройте ноутбук в Google Colab и выполните **Среда выполнения → Выполнить все**. Для CUDA-профиля выберите GPU T4. Требуются PyTorch `2.14.1+cu130` и CUDA `13.0`, как в исходном прогоне. Фактические версии и устройство показаны в ноутбуке и записываются с экспериментом. Если запускаете на CPU, используется отдельный профиль с динамическим int8 при поддержке FBGEMM или с FP32. На CPU расчёт может занять существенно больше времени.

            Подтвердите доступ к Google Диску по стандартному запросу Colab. Код, контрольные суммы, train и validation встроены в ноутбук. Новая проверенная выборка test входит в архив после её утверждения и пересборки. Веса Qwen2.5-1.5B-Instruct загружаются с Hugging Face по закреплённой ревизии. Запуск использует публичные данные без API-ключей. Таблицы и MLflow сохраняются в `Мой диск/SupportRequestsAI/followup/<профиль>-<SHA входов validation и среды>/`.

            Английские данные основаны на синтетическом наборе [IT Ticket Triage](https://huggingface.co/datasets/shreyabatra6/it-ticket-triage) автора Shreya Batra, Apache-2.0. Для проекта изменены набор категорий, разбиение и представление текста. Копия лицензии включена в архив.
        """, kind="markdown"),
        cell("mount-drive", """
            from pathlib import Path
            from google.colab import drive

            drive.mount("/content/drive")
            DRIVE_ROOT = Path("/content/drive/MyDrive/SupportRequestsAI")
            DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
        """),
        cell("unpack-project", install_payload, metadata={"cellView": "form"}),
        cell("dependencies", """
            import json
            import subprocess
            import sys

            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-r", str(ROOT / "requirements.txt")],
                check=True,
            )

            runtime_command = "\\n".join([
                "import json, torch, yaml",
                "from pathlib import Path",
                "from src.evaluation.environment import verify_followup_runtime",
                "from src.llm.classifier import execution_profile",
                "config = yaml.safe_load(Path('configs/models.yaml').read_text())['llm']",
                "device, profile = execution_profile(config)",
                "runtime = verify_followup_runtime(torch, use_cuda=device == 'cuda')",
                "print(json.dumps({'profile': profile, **runtime}))",
            ])
            runtime = json.loads(subprocess.check_output(
                [sys.executable, "-c", runtime_command],
                cwd=ROOT,
                text=True,
            ))
            profile = runtime['profile']
            validation_identity = {
                "bundle_sha256": VALIDATION_BUNDLE_SHA256,
                "runtime": runtime["actual"],
            }
            validation_key = hashlib.sha256(json.dumps(validation_identity, sort_keys=True).encode("utf-8")).hexdigest()
            OUTPUT = DRIVE_ROOT / "followup" / f"{profile}-{validation_key[:12]}"
            OUTPUT.mkdir(parents=True, exist_ok=True)
            print(f"Профиль: {profile}")
            print(f"Фактическая среда: {runtime['actual']}")
            if runtime['expected']:
                print(f"Среда исходного CUDA-прогона: {runtime['expected']}")
            if runtime['mismatches']:
                print(f"Различия со средой исходного прогона: {runtime['mismatches']}")
            print(f"SHA-256 архива исходного ноутбука: {runtime['historical_notebook_archive_sha256']}")
            print(f"Результаты: {OUTPUT}")
        """),
        cell("run-experiment", """
            results = OUTPUT / "results"
            test_in_bundle = all((ROOT / path).is_file() for path in (
                "data/followup/manifest.json", "data/followup/test.csv",
            ))
            selection_path = results / "validation_selection.json"
            test_ledger = results / "test_runs.json"

            def run_phase(phase):
                subprocess.run(
                    [sys.executable, "-m", "src.evaluation.run", "--root", str(ROOT),
                     "--output", str(OUTPUT), "--phase", phase, "--device", "auto", "--protocol", "followup"],
                    cwd=ROOT,
                    check=True,
                )

            if not selection_path.is_file():
                run_phase("validation")
            if test_in_bundle and not test_ledger.is_file():
                run_phase("test")
            if test_in_bundle and test_ledger.is_file():
                frozen = json.loads((results / "test_freeze.json").read_text(encoding="utf-8"))
                manifest_hash = hashlib.sha256((ROOT / "data/followup/manifest.json").read_bytes()).hexdigest()
                if frozen["data_manifest_sha256"] != manifest_hash:
                    raise ValueError("Сохранённая оценка относится к другой версии манифеста test.")
            if not test_in_bundle:
                print("В этой сборке доступна validation. Для test нужна новая проверенная и зафиксированная выборка.")
        """),
        cell("validation-summary", """
            import csv
            import math
            from IPython.display import Image, Markdown, display

            def read_results(name):
                with (results / name).open(encoding="utf-8", newline="") as source:
                    return list(csv.DictReader(source))

            def table(title, columns, rows):
                lines = [f"### {title}", "", "| " + " | ".join(columns) + " |"]
                lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
                lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
                display(Markdown("\\n".join(lines)))

            def number(value, format_spec=".4f"):
                return "—" if value in (None, "") or not math.isfinite(float(value)) else format(float(value), format_spec)

            def count(row, key):
                return int(float(row[key]))

            def show_figure(filename):
                path = results / "figures" / filename
                if path.is_file():
                    display(Image(filename=str(path)))

            policy_names = {"legacy": "Исходная", "preserve_rules": "С сохранением эскалаций"}
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            thresholds = [row for row in read_results("threshold_validation.csv") if row["threshold"]]
            table("Подбор порога на validation", (
                "Политика", "Порог", "Выбран", "Условная стоимость на заявку", "Macro-F1 категории",
                "Recall критичных", "Критичных без эскалации", "Снято эскалаций правил для критичных",
            ), [(
                policy_names.get(row.get("policy"), row.get("policy", "—")), number(row["threshold"], ".2f"),
                "Да" if row["selected"].lower() == "true" else "—", number(row.get("expected_cost")),
                number(row["category_macro_f1"]), number(row["critical_recall"], ".1%"),
                count(row, "critical_without_escalation_count"), number(row.get("critical_rule_escalations_lost"), ".0f"),
            ) for row in thresholds])
            print(f"Выбранный порог: {selection['threshold']:.2f}")
            print(f"Зафиксированный порог исходной политики: {selection['legacy_threshold']:.2f}")
            print(f"Запуск MLflow для validation: {selection['run_id']}")
            if (results / "cost_sensitivity.csv").is_file():
                sensitivity = read_results("cost_sensitivity.csv")
                table("Чувствительность порога к стоимости пропущенной эскалации", (
                    "Штраф за критичный случай без эскалации", "Выбранный порог", "Стоимость на заявку",
                    "Критичных без эскалации", "Всего эскалаций",
                ), [(
                    count(row, "critical_without_escalation_weight"), number(row["threshold"], ".2f"),
                    number(row["expected_cost"]), count(row, "critical_without_escalation_count"),
                    count(row, "escalation_count"),
                ) for row in sensitivity if row["selected"].lower() == "true"])
            show_figure("hybrid_threshold_validation.png")
            print(f"Журнал MLflow: {OUTPUT / 'mlruns'}")
        """),
        cell("test-summary", """
            if not test_in_bundle or not test_ledger.is_file():
                display(Markdown("Итоговые показатели появятся после оценки на новой проверенной выборке test."))
            else:
                system_names = {
                    "majority": "Majority", "tfidf_logreg": "TF-IDF + LogReg", "rules": "Правила",
                    "small_llm": "Qwen", "hybrid": "Гибрид с сохранением эскалаций",
                    "hybrid_legacy": "Исходный гибрид", "hybrid_legacy_matched": "Исходная политика при новом пороге",
                    "tfidf_logreg_en_train": "TF-IDF с обучением на EN",
                }

                def system_name(value):
                    return system_names.get(value, value)

                comparison = [row for row in read_results("comparison.csv") if row["slice"] == "pooled"]
                for target, label in (("category", "Категория"), ("priority", "Приоритет"),
                                      ("responsible_team", "Ответственная группа")):
                    metrics = ("macro_f1", "accuracy", "macro_precision", "macro_recall", "weighted_f1")
                    table(label, ("Система", "Macro-F1", "Accuracy", "Macro-Precision", "Macro-Recall", "Weighted-F1"), [
                        (system_name(row["system"]), *(number(row[key]) for key in metrics))
                        for row in comparison if row["target"] == target
                    ])
                display(Markdown("Ответственная группа однозначно определяется по категории. Равные метрики отражают эту зависимость."))

                def interval(row):
                    return f"[{number(row['lower'])}, {number(row['upper'])}]" if row else "—"

                paired = [row for row in read_results("paired_comparisons.csv") if row["slice"] == "pooled"]
                adjusted = {(row["system"], row["comparator"], row["metric"]) for row in paired if row["adjustment"] != "none"}
                table("Парные разности на test", ("Система", "Сравнение с", "Метрика", "Разность", "Интервал", "Уровень", "Поправка"), [
                    (system_name(row["system"]), system_name(row["comparator"]), row["metric"],
                     number(row["estimate"]), interval(row), number(row["confidence"], ".1%"), row["adjustment"])
                    for row in paired if row["adjustment"] != "none"
                    or (row["system"], row["comparator"], row["metric"]) not in adjusted
                ])

                operations = [row for row in read_results("operations.csv") if row["slice"] == "pooled"]
                recall_intervals = {row["system"]: row for row in read_results("bootstrap_intervals.csv")
                                    if row["slice"] == "pooled" and row["metric"] == "critical_recall"}
                table("Критичность, эскалация и время на test", (
                    "Система", "Распознано критичных", "Recall критичных", "95% ДИ recall", "Эскалировано критичных",
                    "Критичных без эскалации", "Все эскалации", "Отказы", "Среднее, с",
                ), [(
                    system_name(row["system"]), f"{count(row, 'critical_detected_count')} / {count(row, 'critical_count')}",
                    number(row["critical_recall"], ".1%"), interval(recall_intervals.get(row["system"])),
                    f"{count(row, 'critical_count') - count(row, 'critical_without_escalation_count')} / {count(row, 'critical_count')}",
                    count(row, "critical_without_escalation_count"),
                    f"{count(row, 'escalation_count')} ({number(row['escalation_rate'], '.1%')})",
                    number(row["abstention_rate"], ".1%"), number(row["latency_s_mean"], ".3f"),
                ) for row in operations])

                for filename in ("quality_category.png", "quality_priority.png", "quality_responsible_team.png",
                                 "operations.png", "confusion_hybrid.png"):
                    show_figure(filename)
                print(f"Таблицы и графики test: {results}")
        """),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "notebooks/main_experiment.ipynb")
    args = parser.parse_args()
    archive = package(ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook(archive), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{args.output}: {len(archive):,} bytes; archive SHA-256 {hashlib.sha256(archive).hexdigest()}")


if __name__ == "__main__":
    main()
