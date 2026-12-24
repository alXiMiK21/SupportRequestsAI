"""Capture the follow-up runtime and verify the historical CUDA build."""

from __future__ import annotations

import platform


GPU_REFERENCE = {
    "python": "3.13.16",
    "torch": "2.14.1+cu130",
    "cuda": "13.0",
    "device": "Tesla T4",
}
HISTORICAL_NOTEBOOK_ARCHIVE_SHA256 = "c80fff21a5f5eb80fe2388b2a3e683737fd74c69f69ef5def2f7dab181343821"


def verify_followup_runtime(torch_module, *, use_cuda: bool) -> dict:
    """Return the runtime fingerprints and reject a different CUDA build."""
    actual = {
        "python": platform.python_version(),
        "torch": str(torch_module.__version__),
        "cuda": torch_module.version.cuda,
        "device": torch_module.cuda.get_device_name() if use_cuda else "CPU",
    }
    expected = GPU_REFERENCE.copy() if use_cuda else {}
    mismatches = {
        name: {"expected": version, "actual": actual[name]}
        for name, version in expected.items() if actual[name] != version
    }
    incompatible = [name for name in ("torch", "cuda") if name in mismatches]
    if incompatible:
        versions = ", ".join(
            f"{name}={actual[name]} (ожидается {expected[name]})" for name in incompatible
        )
        raise RuntimeError(f"Несовместимая сборка для повторного эксперимента на CUDA: {versions}.")
    return {
        "actual": actual,
        "expected": expected,
        "mismatches": mismatches,
        "historical_notebook_archive_sha256": HISTORICAL_NOTEBOOK_ARCHIVE_SHA256,
    }
