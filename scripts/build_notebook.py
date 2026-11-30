"""Build a standalone Colab notebook from the sealed experiment inputs."""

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
DATA_FILES = tuple(Path(f"data/processed/{split}.csv") for split in ("train", "validation", "test"))


def package(root: Path) -> bytes:
    """Archive the code, configuration, dependencies, and sealed data as opaque bytes."""
    manifest_bytes = (root / MANIFEST).read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["state"] != "test_data_sealed" or manifest["manual_review"]["status"] != "confirmed":
        raise ValueError("The held-out dataset needs confirmed manual review and a data seal")

    files = {MANIFEST: manifest_bytes, Path("requirements.txt"): (root / "requirements.txt").read_bytes()}
    license_path = Path("data/LICENSE-IT-TICKET-TRIAGE.txt")
    files[license_path] = (root / license_path).read_bytes()
    for relative in DATA_FILES:
        payload = (root / relative).read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest["file_sha256"][relative.as_posix()]:
            raise ValueError(f"Dataset differs from its sealed SHA-256: {relative}")
        files[relative] = payload

    for directory, pattern in (("src", "*.py"), ("configs", "*.yaml")):
        for path in (root / directory).rglob(pattern):
            relative = path.relative_to(root)
            if path.is_file() and not path.is_symlink() and not any(part.startswith(".") for part in relative.parts):
                files[relative] = path.read_bytes()

    required = {Path(f"configs/{name}.yaml") for name in ("data", "models", "rules", "experiment")}
    required.add(Path("src/evaluation/run.py"))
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
    embedded = "\n".join(wrap(base64.b64encode(archive).decode("ascii"), width=96))
    install_payload = f'# @title Распаковка зафиксированного проекта {{ display-mode: "form" }}\nARCHIVE_SHA256 = "{digest}"\nPAYLOAD = """\n{embedded}\n"""\n'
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

            Вариант № 5. Сравниваются majority, TF-IDF с логистической регрессией, продукционные правила, Qwen2.5-1.5B-Instruct и гибрид. Порог гибрида определяется на validation, затем журналируется оценка на зафиксированной тестовой выборке.

            Откройте ноутбук в Google Colab и выполните **Среда выполнения → Выполнить все**. Для полного запуска выберите GPU T4, если он доступен. Подтвердите доступ к Google Диску по стандартному запросу Colab. При отсутствии CUDA используется отдельный CPU-профиль с динамическим int8 при поддержке FBGEMM или с FP32. Оценка на CPU может занять существенно больше времени.

            Обработанные данные, контрольные суммы и код встроены в ноутбук. Веса загружаются с Hugging Face по указанной в конфигурации ревизии. API-ключи не требуются. Таблицы и MLflow сохраняются в `Мой диск/SupportRequestsAI/<профиль>-<SHA архива>/`.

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
            import subprocess
            import sys

            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-r", str(ROOT / "requirements.txt")],
                check=True,
            )

            profile = subprocess.check_output(
                [sys.executable, "-c", "import yaml; from pathlib import Path; from src.llm.classifier import execution_profile; print(execution_profile(yaml.safe_load(Path('configs/models.yaml').read_text())['llm'])[1])"],
                cwd=ROOT,
                text=True,
            ).strip()
            OUTPUT = DRIVE_ROOT / f"{profile}-{ARCHIVE_SHA256[:12]}"
            OUTPUT.mkdir(parents=True, exist_ok=True)
            print(f"Профиль: {profile}")
            print(f"Результаты: {OUTPUT}")
        """),
        cell("run-experiment", """
            results = OUTPUT / "results"
            if (results / "test_runs.json").is_file():
                print("Для этого архива и профиля уже есть завершённая оценка.")
            else:
                phase = "test" if (results / "validation_selection.json").is_file() else "all"
                subprocess.run(
                    [sys.executable, "-m", "src.evaluation.run", "--root", str(ROOT),
                     "--output", str(OUTPUT), "--phase", phase, "--device", "auto"],
                    cwd=ROOT,
                    check=True,
                )
        """),
        cell("results", """
            import csv
            from IPython.display import Markdown, display

            overview = ["| Система | Macro-F1 категории |", "| --- | ---: |"]
            with (results / "comparison.csv").open(encoding="utf-8", newline="") as table:
                for row in csv.DictReader(table):
                    if row["slice"] == "pooled" and row["target"] == "category":
                        overview.append(f"| `{row['system']}` | {float(row['macro_f1']):.4f} |")
            display(Markdown("\\n".join(overview)))
            print(f"Таблицы и графики: {results}")
            print(f"Журнал MLflow: {OUTPUT / 'mlruns'}")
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
