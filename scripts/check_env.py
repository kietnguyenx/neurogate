"""Environment readiness check for NeuroGate.

Verifies:
1. Python runtime (>= 3.11)
2. Required CPU-first Gateway, Control Plane & ONNX Runtime dependencies
3. Optional GPU / ML training / MCP / SpecServe CLI capabilities
4. Presence of calibrated control-plane artifacts and benchmark reports
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("fastapi", "FastAPI"),
    ("uvicorn", "Uvicorn"),
    ("httpx", "HTTPX"),
    ("pydantic", "Pydantic"),
    ("yaml", "PyYAML"),
    ("numpy", "NumPy"),
    ("sklearn", "scikit-learn"),
    ("joblib", "joblib"),
    ("onnxruntime", "ONNX Runtime"),
    ("pytest", "PyTest"),
]

OPTIONAL_PACKAGES: list[tuple[str, str, str, str]] = [
    ("pydantic_settings", "pydantic-settings", "pydantic-settings", "typed env settings loader"),
    ("tiktoken", "tiktoken", "tiktoken", "exact OpenAI BPE token counting"),
    ("mcp", "mcp", "mcp (FastMCP)", "standalone stdio MCP server"),
    ("lightgbm", "lightgbm", "LightGBM", "GBDT router training"),
    ("mlflow", "mlflow", "MLflow", "experiment tracking"),
    ("locust", "locust", "Locust", "HTTP load testing"),
]

KEY_ARTIFACTS: list[tuple[str, str]] = [
    ("artifacts/calibration/conformal_router.json", "Router conformal calibration"),
    ("artifacts/calibration/conformal_guardrail.json", "Guardrail conformal calibration"),
    ("artifacts/reports/spike_a_report.json", "Spike A token optimization report"),
    ("artifacts/reports/ml_control_plane_benchmark.json", "ML control plane benchmark report"),
]


def check_package(import_name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(import_name)
        version = getattr(mod, "__version__", "installed")
        return True, str(version)
    except Exception as exc:
        return False, str(exc)


def check_optional_package(import_name: str, dist_name: str) -> tuple[bool, str]:
    """Check optional package without triggering slow/noisy side-effect imports."""
    if importlib.util.find_spec(import_name) is None:
        return False, "not installed"
    try:
        return True, importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return True, "installed"


def inspect_environment() -> dict[str, Any]:
    py_ok = sys.version_info >= (3, 11)
    result: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "python_ok": py_ok,
        "python_executable": sys.executable,
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "required": {},
        "optional": {},
        "gpu": {"torch_installed": False, "cuda_available": False, "device": None, "vram_gb": None},
        "onnx_providers": [],
        "llama_server_path": shutil.which("llama-server"),
        "artifacts": {},
    }

    all_required_ok = py_ok
    for mod_name, label in REQUIRED_PACKAGES:
        ok, detail = check_package(mod_name)
        result["required"][label] = {"ok": ok, "detail": detail}
        all_required_ok = all_required_ok and ok

    if result["required"]["ONNX Runtime"]["ok"]:
        import onnxruntime as ort

        result["onnx_providers"] = list(ort.get_available_providers())

    for mod_name, dist_name, label, purpose in OPTIONAL_PACKAGES:
        ok, detail = check_optional_package(mod_name, dist_name)
        result["optional"][label] = {"ok": ok, "detail": detail, "purpose": purpose}

    torch_ok, torch_detail = check_package("torch")
    result["gpu"]["torch_installed"] = torch_ok
    result["gpu"]["torch_version"] = torch_detail if torch_ok else None
    if torch_ok:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        result["gpu"]["cuda_available"] = cuda_ok
        if cuda_ok:
            result["gpu"]["device"] = torch.cuda.get_device_name(0)
            result["gpu"]["vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
            )

    for rel_path, label in KEY_ARTIFACTS:
        exists = (REPO_ROOT / rel_path).is_file()
        result["artifacts"][rel_path] = {"exists": exists, "label": label}

    result["ready"] = all_required_ok
    result["profile"] = (
        "hybrid_gpu"
        if (result["gpu"]["cuda_available"] and result["llama_server_path"])
        else "cpu_only"
    )
    return result


def print_report(info: dict[str, Any]) -> None:
    sep = "=" * 72
    sub = "-" * 72
    print(sep)
    print("NeuroGate — Environment Readiness Check")
    print(sep)
    py_tag = "[OK]  " if info["python_ok"] else "[FAIL]"
    print(f"{py_tag} Python            : {info['python_version']} (requires >= 3.11)")
    print(f"       Executable        : {info['python_executable']}")
    print(f"       Platform          : {info['platform']}")
    print(sub)
    print("Core CPU Runtime Dependencies (Required):")
    for label, entry in info["required"].items():
        tag = "[OK]  " if entry["ok"] else "[MISS]"
        print(f"  {tag} {label:<18}: {entry['detail']}")
    if info["onnx_providers"]:
        print(f"  [INFO] ONNX Providers    : {', '.join(info['onnx_providers'])}")

    print(sub)
    print("Optional GPU, Training & Ecosystem Capabilities:")
    gpu = info["gpu"]
    if gpu["torch_installed"]:
        if gpu["cuda_available"]:
            print(
                f"  [OK]   {'PyTorch + CUDA':<18}: {gpu['torch_version']} "
                f"({gpu['device']}, {gpu['vram_gb']} GB VRAM)"
            )
        else:
            print(f"  [OPT]  {'PyTorch (CPU)':<18}: {gpu['torch_version']} (CUDA not available)")
    else:
        print(f"  [OPT]  {'PyTorch / CUDA':<18}: not installed (optional for CPU gateway)")

    llama_path = info["llama_server_path"]
    if llama_path:
        print(f"  [OK]   {'llama-server':<18}: {llama_path}")
    else:
        print(f"  [OPT]  {'llama-server':<18}: not found in PATH (optional local SpecServe)")

    for label, entry in info["optional"].items():
        if entry["ok"]:
            print(f"  [OK]   {label:<18}: {entry['detail']} ({entry['purpose']})")
        else:
            print(f"  [OPT]  {label:<18}: not installed ({entry['purpose']})")

    print(sub)
    print("Calibrated Artifacts & Benchmark Reports:")
    for rel_path, entry in info["artifacts"].items():
        tag = "[OK]  " if entry["exists"] else "[INFO]"
        state = "present" if entry["exists"] else "not generated yet"
        print(f"  {tag} {rel_path:<48} ({state})")

    print(sep)
    if info["ready"]:
        note = ""
        if info["profile"] == "cpu_only" and info["gpu"]["cuda_available"]:
            note = " — CUDA GPU detected for optional SpecServe/training"
        print(f"STATUS: READY FOR NEUROGATE (profile: {info['profile']}{note})")
    else:
        print("STATUS: MISSING REQUIRED CORE DEPENDENCIES (run: pip install -r requirements.txt)")
    print(sep)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify NeuroGate runtime environment readiness.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON instead of a formatted table.",
    )
    args = parser.parse_args(argv)

    info = inspect_environment()
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print_report(info)
    return 0 if info["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
