"""Environment verification script for NeuroGate.

Checks:
1. Python executable & version
2. PyTorch + CUDA + RTX GPU availability (for local SpecServe / training checks)
3. Core Gateway, ONNX Runtime INT8, ML & Experiment Tracking dependencies
"""

from __future__ import annotations

import importlib
import sys


def check_package(import_name: str, display_name: str | None = None) -> tuple[bool, str]:
    label = display_name or import_name
    try:
        mod = importlib.import_module(import_name)
        version = getattr(mod, "__version__", "installed")
        return True, f"[OK]   {label:<16} : {version}"
    except Exception as exc:
        return False, f"[MISS] {label:<16} : {exc}"


def main() -> None:
    print("=" * 64)
    print("NeuroGate — Environment Health Check")
    print("=" * 64)
    print(f"Python Version     : {sys.version.split()[0]}")
    print(f"Python Executable  : {sys.executable}")
    print("-" * 64)

    ok_torch, msg_torch = check_package("torch", "PyTorch")
    print(msg_torch)
    if ok_torch:
        import torch

        cuda_ok = torch.cuda.is_available()
        print(f"CUDA Available     : {cuda_ok}")
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"GPU Device         : {gpu_name} ({vram_gb:.2f} GB VRAM)")

    print("-" * 64)
    packages = [
        ("fastapi", "FastAPI"),
        ("uvicorn", "Uvicorn"),
        ("httpx", "HTTPX"),
        ("pydantic", "Pydantic"),
        ("numpy", "NumPy"),
        ("sklearn", "scikit-learn"),
        ("onnxruntime", "ONNX Runtime"),
        ("mlflow", "MLflow"),
        ("pytest", "PyTest"),
    ]

    all_ok = True
    for mod_name, label in packages:
        ok, msg = check_package(mod_name, label)
        print(msg)
        all_ok = all_ok and ok

    print("=" * 64)
    print("STATUS:", "READY FOR NEUROGATE" if all_ok else "MISSING DEPENDENCIES")
    print("=" * 64)


if __name__ == "__main__":
    main()
