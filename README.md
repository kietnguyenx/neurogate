# NeuroGate

[![CI](https://github.com/kietnguyenx/neurogate/actions/workflows/ci.yml/badge.svg)](https://github.com/kietnguyenx/neurogate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Gateway-009688.svg)](https://fastapi.tiangolo.com/)
[![ONNX Runtime INT8](https://img.shields.io/badge/ONNX%20Runtime-CPU%20INT8-005CED.svg)](https://onnxruntime.ai/)

**NeuroGate** is a self-hosted, OpenAI/Anthropic-compatible **AI Gateway & MCP Context Optimizer** combining cost-aware ML routing, deterministic & ML token compression, dual-surface prompt guardrails with split-conformal risk control, and speculative local inference.

> **Previous Generation Archive:** The completed industrial vision project (*EdgeLogic-AOI v1.0*) is preserved intact on branch [`archive/aoi-v1`](../../tree/archive/aoi-v1) and tag [`v1.0-component-aoi`](../../releases/tag/v1.0-component-aoi). NeuroGate carries forward its **Split-Conformal 3-Way Triage** core, **CPU INT8 quantization discipline**, **Control Plane Dashboard UI**, and **CI/Docker engineering standards**.

---

## Architecture (6-Station Control Plane + Local SpecServe)

See [NEUROGATE_ARCHITECTURE_SPEC.md](NEUROGATE_ARCHITECTURE_SPEC.md) for the full design specification, datasets, anti-leakage rules, and pass/fail gates.

```text
Clients: [SecureDoc-AI] [QueryLens] [Codex CLI] [Claude Code] [Open WebUI / Cline / MCP]
                                      │
                                      ▼  (OPENAI_BASE_URL / ANTHROPIC_BASE_URL / FastMCP)
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ LAYER 1 — CPU / ONNX INT8 CONTROL PLANE (Target SLA: p95 < 30 ms)                      │
│  [1] Dual-Surface Guardrail (Direct + Indirect RAG Injection) & OOD Anomaly Detector   │
│  [2] CacheAligner (Provider KV Prefix Cache) + Semantic Cache + Token Waste Auditor    │
│  [3] Context & Output Optimizer (SmartCrusher, BM25 Tool Pruning, LLMLingua-2 INT8)    │
│  [4] Cost-Aware ML Router + Split-Conformal 3-Way Triage + Thompson Sampling Bandit    │
└───────────────────────────────┬────────────────────────────────┬───────────────────────┘
                                │ Hard / Uncertain               │ Easy / Local-Safe
                                ▼                                ▼
                     [ Cloud Frontier LLM ]          [ LAYER 2 — Local SpecServe ($0) ]
                     (Gemini / OpenRouter)           llama.cpp / vLLM + Qwen3-0.6B -> 4B/8B
                                │                                │
                                └───────────────┬────────────────┘
                                                ▼
                     [6] Async Shadow Traffic Evaluator (5-10% shadow traffic)
```

---

## Repository Structure

```text
NeuroGate/
├── .github/workflows/ci.yml           # Automated syntax & PyTest CI
├── NEUROGATE_ARCHITECTURE_SPEC.md     # Full 6-station architecture spec & roadmap
├── docker/
│   ├── Dockerfile.gateway             # Production Python 3.11 Gateway container
│   └── docker-compose.yml             # Local gateway orchestration (port 8000)
├── scripts/
│   └── check_env.py                   # Runtime, GPU & dependency verifier
├── spikes/                            # Step 0 validation spikes (Token Trimmer & SpecServe)
├── src/
│   ├── calibration/
│   │   └── conformal_triage.py        # Split-Conformal 3-Way Triage (finite-sample risk control)
│   ├── control_plane/                 # Stations 1-4 (Guardrail, CacheAligner, Optimizer, Router)
│   ├── gateway/
│   │   ├── main.py                    # FastAPI Gateway entrypoint & dashboard server
│   │   └── static/                    # Control Plane Dashboard UI
│   └── serving/                       # Station 5-6 (Local SpecServe & Shadow Evaluator)
└── tests/
    ├── test_conformal.py              # Split-Conformal boundary & risk-control tests
    └── test_gateway_health.py         # Gateway API & dashboard smoke tests
```

---

## Quick Start

```bash
python -m venv --system-site-packages .venv
.venv/Scripts/activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/check_env.py
pytest -v
uvicorn src.gateway.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` for the Control Plane Dashboard or `http://127.0.0.1:8000/health` for service readiness.

---

## License

MIT License.
