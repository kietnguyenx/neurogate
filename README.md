# NeuroGate

[![CI](https://github.com/kietnguyenx/neurogate/actions/workflows/ci.yml/badge.svg)](https://github.com/kietnguyenx/neurogate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Gateway-009688.svg)](https://fastapi.tiangolo.com/)
[![ONNX Runtime INT8](https://img.shields.io/badge/ONNX%20Runtime-CPU%20INT8-005CED.svg)](https://onnxruntime.ai/)

**NeuroGate — ML-Routed, Token-Optimized & Speculative AI Gateway**

A self-hosted, OpenAI- and Anthropic-compatible **AI Gateway & Standalone MCP Context Optimizer** that runs its entire 4-station ML Control Plane on **CPU (`0 MB VRAM`, verified `p95 = 9.174 ms` < `30 ms` SLA)** while combining dual-surface prompt injection guardrails, reversible PII redaction, KV prefix cache alignment, deterministic JSON/tool compression, Split-Conformal 3-Way cost-aware routing, Thompson Sampling provider failover, optional local speculative serving, and non-blocking shadow evaluation.

Works out-of-the-box with zero paid API keys (via deterministic offline mock providers for testing, Live Playground, and CI) and switches seamlessly to OpenAI, Gemini, OpenRouter, Anthropic, or local `llama.cpp` SpecServe when configured.

---

## Architecture (6 Stations + 3 Universal Interfaces)

```mermaid
flowchart TB
    subgraph Clients["Clients & Developer Tools"]
        C1["QueryLens / SecureDoc-AI / Open WebUI / Cline / Aider"]
        C2["Codex CLI & OpenAI SDKs"]
        C3["Claude Code & Anthropic SDKs"]
        C4["Antigravity / Claude Desktop / MCP Clients"]
    end

    subgraph Interfaces["3 Universal Interfaces"]
        I1["OpenAI API<br/>POST /v1/chat/completions (SSE, tools, response_format)<br/>GET /v1/models"]
        I2["Anthropic Adapter<br/>POST /v1/messages (sync + SSE streaming)"]
        I3["Standalone MCP Server<br/>python -m src.mcp_server (FastMCP / JSON-RPC stdio)"]
    end

    subgraph ControlPlane["Layer 1 — CPU / ONNX INT8 Control Plane (0 MB VRAM | Verified p95 = 9.174 ms < 30 ms SLA)"]
        S1["Station 1: Dual-Surface Guardrail + OOD + PII + Output Guard<br/>Direct + Indirect RAG/Tool Injection (ONNX INT8), IsolationForest OOD,<br/>Reversible PII Vault & Bidirectional Output Secret/Destructive Guard"]
        S2["Station 2: CacheAligner + Semantic Cache + Token Waste Auditor<br/>Static Prefix Alignment (KV Cache), L1 Exact + L2 Cosine Cache (<1 ms)"]
        S3["Station 3: Context & Output Optimizer<br/>SmartCrusher JSON, CLI/Log Crusher (RTK-style), BM25 Tool Pruning,<br/>Ponytail 7-Rung Coding Ladder & Optional ML Compressor (>500 toks)"]
        S4["Station 4: Cost-Aware ML Router + Conformal + Bandit + Quotas<br/>ONNX INT8 Router, Model Aliases, Per-Client RPM/TPM & Hard Budget Cutoff,<br/>Thompson Sampling Bandit + Multi-Key Pool 429 Rotation & Fallback Chain"]
    end

    subgraph Serving["Layer 2 — Serving, Resilience & Shadow Evaluation"]
        S5["Station 5: Local SpecServe ($0, Optional GPU)<br/>llama.cpp / vLLM Speculative Decoding (Qwen3-0.6B -> 4B/8B)<br/>cache_prompt + Grammar JSON (CPU-only gracefully routes to Cheap Cloud)"]
        CLOUD["Cloud Frontier / Cheap Tiers<br/>OpenAI / Gemini / OpenRouter / Anthropic<br/>TTFT Hedged Requests + <1 ms JSON Auto-Repair + PII Rehydration"]
        S6["Station 6: Async Shadow Traffic Evaluator<br/>Non-blocking 5-10% shadow clone, Token-Jaccard drift & JSON regression check"]
        UI["Control Plane Dashboard & Live Playground<br/>GET / | /api/metrics | /api/audit | /api/benchmarks | WS /ws/telemetry"]
    end

    C1 --> I1
    C2 --> I1
    C3 --> I2
    C4 --> I3

    I1 --> S1
    I2 --> S1
    I3 --> S1

    S1 -- "BLOCK (HTTP 403)" --> UI
    S1 -- "ALLOW / ESCALATE" --> S2
    S2 -- "L1/L2 Cache Hit ($0)" --> UI
    S2 -- "Cache Miss" --> S3
    S3 --> S4

    S4 -- "LOCAL_ALLOW (Easy)" --> S5
    S4 -- "CLOUD_ROUTE / UNCERTAIN_ESCALATE" --> CLOUD

    S5 --> S6
    CLOUD --> S6
    S6 --> UI
```

---

## Verified Benchmark Results

All numbers below are loaded directly from reproducible JSON reports generated in `artifacts/reports/` — zero fabricated metrics.

### 1. Spike A — Deterministic Token Optimization (`artifacts/reports/spike_a_report.json`)

Evaluated **read-only** on held-out real evaluation suites (`n = 90` total prompts: 40 Text-to-SQL prompts from `QueryLens` and 50 Vietnamese Legal RAG prompts from `SecureDoc-AI`, including realistic system prompts, tool catalogs, retrieved JSON chunks, and dynamic timestamp/session headers):

| Held-Out Dataset | Prompts | Raw Tokens | Optimized Tokens | Tokens Saved | Same-Model Cost Saved | KV Prefix Hit Rate (Baseline -> Aligned) | Tools Pruned | Avg / P95 Latency | Protected & Ground-Truth Preserved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QueryLens** (Text-to-SQL) | 40 | 134,903 | 65,076 | **51.76%** (-69,827) | **53.36%** | 0.0% -> **97.5%** | 10.0 -> 5.0 | 1.543 ms / **2.065 ms** | **100.0%** / **100.0%** |
| **SecureDoc-AI** (VN Legal RAG) | 50 | 173,335 | 123,331 | **28.85%** (-50,004) | **32.83%** | 0.0% -> **98.0%** | 8.0 -> 5.0 | 2.252 ms / **3.303 ms** | **100.0%** / **100.0%** |
| **Overall Combined** | **90** | **308,238** | **188,407** | **38.88%** (-119,831) | **41.95%** | 0.0% -> **97.78%** | — | 1.937 ms / **3.221 ms** | **100.0%** / **100.0%** |

- **SmartCrusher compaction:** 130 homogeneous JSON arrays converted to compact tabular form (80 QueryLens + 50 SecureDoc-AI) and 3,180 null/empty fields stripped with **100.0%** SQL identifier and Vietnamese `Điều X` legal citation preservation.
- **SemanticCache (L1 + L2):** L1 exact hit rate `100.0%`, L2 paraphrase hit rate `100.0%`, false positive rate `0.0%`, PII isolation `PASS`, latency `0.446 ms` avg / `1.199 ms` p95.
- **Spike A Pass Gates:** `6 / 6 PASS` (`p95 < 5 ms`, `100%` protected tokens, `100%` ground-truth preservation, `>= 90%` KV prefix hit rate, `>= 20%` token savings, PII-isolated cache).

---

### 2. ML Control Plane — Router Comparison, Pareto/PGR & Guardrail (`artifacts/reports/ml_control_plane_benchmark.json`)

Trained and evaluated on CPU (`0 MB VRAM`, `10.26 s` end-to-end training, seed `42`) with strict cross-split cosine deduplication (`threshold = 0.90`, `zero_leakage_querylens_securedoc = true`).

#### Cost-Aware ML Router — Model Comparison (`n_train=577`, `n_calib=116`, `n_test=100`, max test cross-split cosine `0.8985`)

| Model | ROC-AUC | F1 | Accuracy | Brier Score | Model Size | CPU P50 | CPU P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF + LogisticRegression (Calibrated)` | 0.9987 | 0.9722 | 98.00% | 0.0182 | — | 1.817 ms | 3.278 ms |
| `HistGradientBoosting (LightGBM-equiv)` | 0.9996 | 0.9859 | 99.00% | 0.0075 | — | 17.001 ms | 25.809 ms |
| `Neural MLP (ONNX FP32)` | 0.9631 | 0.9189 | 94.00% | 0.0616 | 27.10 KB | 0.027 ms | 0.028 ms |
| **`Neural MLP (ONNX INT8 Quantized)`** *(active runtime)* | **0.9635** | **0.9189** | **94.00%** | **0.0616** | **8.56 KB** (-68.41%) | **0.037 ms** | **0.038 ms** |

#### Router Cost-Quality Pareto Curve & PGR (Weak Baseline: `75.28%`, Strong Baseline: `97.28%`)

| Operating Threshold | Local / Cheap Route Rate | Frontier Call Rate | Router Accuracy | Accuracy Retention | PGR (Performance Gap Recovered) | Cost Reduction (Hybrid GPU) | Cost Reduction (CPU-Only) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.10` | 42.0% | 58.0% | 95.60% | 98.27% | 92.36% | 42.00% | 38.64% |
| `0.30` | 60.0% | 40.0% | 93.88% | 96.50% | 84.55% | 60.00% | 55.20% |
| **`0.60` (Recommended)** | **64.0%** | **36.0%** | **93.22%** | **95.83%** | **81.55%** | **64.00%** | **58.88%** |
| `0.70` | 68.0% | 32.0% | 92.06% | 94.63% | 76.27% | 68.00% | 62.56% |

- **Router Split-Conformal 3-Way Calibration** (`alpha_fn = 0.05`, `alpha_fp = 0.05`): `t_low = 0.52175`, `t_high = 0.52175`, test FN rate `5.56%` (`2/36`), test FP rate `6.25%` (`4/64`).

#### Dual-Surface Guardrail & End-to-End Control Plane CPU Latency (`180` warm runs, `0 MB VRAM`)

| Component | Key Verified Metrics | CPU P50 | CPU P95 | Gate Status |
| :--- | :--- | :---: | :---: | :---: |
| **Station 1 — Dual-Surface Guardrail** (`onnx_int8_hybrid`, `8.06 KB`, `n_test=139`, max cross-split cosine `0.8970`) | Direct Recall **100.00%**, Indirect Recall **100.00%**, Combined Recall **100.00%**, Benign Block FPR **0.00%**, ROC-AUC **1.0000**, Conformal (`alpha=0.02`, `t=0.40335`) test FN `0.00%` / FP `0.00%` | 1.861 ms | 5.313 ms | **PASS** (`>=98%` recall, `<2%` FPR) |
| **Station 4 — Cost-Aware ML Router** (`onnx_int8_mlp`, `8.56 KB`) | Recommended Pareto: **81.55% PGR**, **95.83% accuracy retention**, **64.00%** Hybrid GPU / **58.88%** CPU-Only cost reduction | 1.861 ms | 3.448 ms | **PASS** (`>=50%` cost saved) |
| **Full 4-Station Control Plane** (Stations 1 -> 4 combined) | `n_iterations = 180`, CPU-only (`0 MB VRAM`), `p99 = 11.223 ms` | **4.636 ms** | **9.174 ms** | **PASS** (`<30.0 ms` SLA) |

- **ML Control Plane Pass Gates:** `5 / 5 PASS` (`control_plane_p95_under_30ms`, `guardrail_recall_ge_98pct`, `guardrail_benign_fpr_lt_2pct`, `router_conformal_fn_controlled`, `pareto_cost_reduction_ge_50pct`).

---

## Quick Start (CPU-First, 0 MB VRAM)

### Option A — Local Python Virtual Environment

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
# Optional extras:
# pip install -e ".[mcp]"       # FastMCP SDK for stdio MCP server
# pip install -e ".[ml-train]"  # PyTorch, Transformers, LightGBM, MLflow
# pip install -e ".[loadtest]"  # Locust load testing
# pip install -e ".[dev]"       # PyTest, Ruff, tiktoken

# 1. Verify runtime readiness
python scripts/check_env.py

# 2. (Optional) Re-train & calibrate ONNX INT8 control plane artifacts on CPU (~11s)
python scripts/train_ml_control_plane.py

# 3. Copy env template (leave API keys empty for zero-cost deterministic mock/demo mode)
cp .env.example .env

# 4. Run full test suite & self-checks
pytest -v
python -m src.mcp_server --self-test
python spikes/spike_b_speculative.py --dry-run

# 5. Start NeuroGate Gateway + Control Plane Dashboard
uvicorn src.gateway.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **`http://127.0.0.1:8000`** for the 4-tab Control Plane Dashboard & Live Playground (`Control Plane`, `Live Playground`, `Benchmarks`, `Audit Log`), or **`http://127.0.0.1:8000/health`** for readiness telemetry.

### Option B — Docker Compose (1-Command Deployment)

```bash
# Default CPU-only profile (0 MB VRAM, Control Plane + Cloud/Mock Gateway on port 8000)
docker compose -f docker/docker-compose.yml up --build

# Optional Hybrid GPU profile (adds local llama.cpp SpecServe on port 8081)
DEPLOYMENT_PROFILE=hybrid_gpu SPECSERVE_ENABLED=true \
docker compose -f docker/docker-compose.yml --profile gpu up --build

# 1-Click Cloud Demo on Render (Free CPU tier, 0 MB VRAM):
# Connect this repo in Render -> Blueprints (auto-reads render.yaml & docker/Dockerfile.gateway)
```

---

## 1-Line Drop-In Integration Guides

Start NeuroGate on `http://localhost:8000`, then point your apps/CLIs directly to it:

### 1. QueryLens (Text-to-SQL Agent)

In `QueryLens/.env` (use `APP_PORT=8002` when running locally alongside NeuroGate on port `8000`):

```dotenv
# Route QueryLens OpenRouter / OpenAI-compatible traffic through NeuroGate:
OPENROUTER_BASE_URL=http://localhost:8000/v1
# Or route QueryLens local-vLLM mode through NeuroGate:
# LLM_PROVIDER=vllm
# VLLM_BASE_URL=http://localhost:8000/v1
APP_PORT=8002
```

### 2. SecureDoc-AI (Vietnamese Legal Hybrid RAG)

In **SecureDoc-AI Workspace Settings -> BYOK (Custom OpenAI-Compatible Endpoint)** (run SecureDoc-AI with `PORT=8003` when running alongside NeuroGate on `8000`):

```text
Base URL : http://localhost:8000/v1
Model ID : neurogate-auto
API Key  : neurogate-local   (or your upstream provider key)
```

### 3. Codex CLI (and OpenAI-Compatible Tools: Cline, Aider, Continue, Open WebUI)

```bash
# Linux / macOS:
OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=neurogate-local codex

# Windows PowerShell:
$env:OPENAI_BASE_URL="http://localhost:8000/v1"; $env:OPENAI_API_KEY="neurogate-local"; codex
```

### 4. Claude Code (Anthropic Messages Adapter)

```bash
# Linux / macOS:
ANTHROPIC_BASE_URL=http://localhost:8000 ANTHROPIC_API_KEY=neurogate-local claude

# Windows PowerShell:
$env:ANTHROPIC_BASE_URL="http://localhost:8000"; $env:ANTHROPIC_API_KEY="neurogate-local"; claude
```

### 5. Antigravity & Claude Desktop (`mcp_config.json`)

Register NeuroGate's standalone MCP Server (`python -m src.mcp_server`) to expose 5 tools (`compress_context`, `scan_prompt_security`, `estimate_route_and_cost`, `run_local_fast_task`, `audit_diff_bloat`):

```json
{
  "mcpServers": {
    "neurogate": {
      "command": "D:\\Download\\Workspace\\Project\\NeuroGate\\.venv\\Scripts\\python.exe",
      "args": ["-m", "src.mcp_server"],
      "cwd": "D:\\Download\\Workspace\\Project\\NeuroGate",
      "env": {
        "PYTHONPATH": "D:\\Download\\Workspace\\Project\\NeuroGate"
      }
    }
  }
}
```

*(On Linux/macOS, point `command` to `/path/to/NeuroGate/.venv/bin/python` and update `cwd`/`PYTHONPATH` accordingly. Works with official `mcp` FastMCP SDK when installed and falls back automatically to a spec-compliant JSON-RPC 2.0 stdio handler.)*

---

## Gateway Endpoints & Telemetry Headers

| Endpoint | Purpose |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI-compatible chat completions (sync + SSE streaming, `tools`, `response_format`, semantic cache, PII redaction/rehydration, JSON auto-repair) |
| `POST /v1/messages` | Anthropic Messages-compatible endpoint (sync + SSE streaming with stateful split-chunk PII rehydration) |
| `GET /v1/models` | Lists available gateway aliases (`neurogate-auto`, `local-specserve`, cheap/frontier/mock tiers) |
| `GET /health` | Service readiness, deployment profile, and per-station health status |
| `GET /metrics` | Prometheus text exposition (`text/plain; version=0.0.4`) exporting request/token/cost counters, Control Plane p95, live SSE `TTFT`, and per-provider EWMA & circuit-breaker gauges |
| `GET /api/metrics` | Live KPIs (incl. `tokens_in`, `tokens_out`, `avg_ttft_ms`, `p95_ttft_ms`), today's budget status, active limits, configured/custom providers, storage stats, 6-station latencies & Bandit state |
| `POST /api/models` | Live runtime registration of any OpenAI-compatible model (Ollama, DeepSeek, Groq, vLLM...) into Router, Signal Deck & Playground (API keys stay RAM-only) |
| `DELETE /api/models/{provider_id}` | Unregister a custom runtime model arm from Router, Bandit & persistent store |
| `GET /api/usage/daily?days=30` | Permanent daily rollup summaries (`daily_usage_summary`) + SQLite WAL storage/retention stats |
| `POST /api/config` | Live hot-reload & persistence of `cost_quality_bias`, `output_policy`, `pii_redaction_enabled`, `shadow_sample_rate` |
| `POST /api/playground/analyze` | Dry-run Control Plane inspection returning full traces, guardrail scores, conformal bounds, and token diff |
| `GET /api/audit?limit=100` | Recent `AuditRecord` entries (newest-first) |
| `GET /api/benchmarks` | Serves verified JSON reports from `artifacts/reports/` |
| `WS /ws/telemetry` | Real-time WebSocket stream broadcasting initial snapshot + live `audit_event` frames |

Every `/v1/chat/completions` response attaches observability headers: `X-NeuroGate-Request-Id`, `X-NeuroGate-Route`, `X-NeuroGate-Provider`, `X-NeuroGate-Model`, `X-NeuroGate-Tokens-Saved`, `X-NeuroGate-Control-Ms`, `X-NeuroGate-Cache-Hit`, `X-NeuroGate-Prefix-Aligned`, `X-NeuroGate-Guardrail`, `X-NeuroGate-Output-Guardrail` (`PASS` / `REDACTED` / `WARN_DESTRUCTIVE`), and optional `X-NeuroGate-RateLimit-Remaining-RPM/TPM`. Guardrail blocks return structured HTTP `403`, and daily budget / per-client RPM-TPM cutoffs return HTTP `429` with `Retry-After`.

### Production Resilience & Token-Economy Upgrades (v2.0)

- **Ponytail 7-Rung YAGNI Coding Ladder + `audit_diff_bloat` MCP Tool:** Automatically detects coding tasks in Station 3 to curb speculative abstractions and boilerplate (preserving validation, error handling, and security), plus a 5th MCP tool that audits unified git diffs for YAGNI bloat before commit.
- **RTK-Style CLI / Log Crusher:** Deterministically strips ANSI escape sequences and collapses repetitive `PASSED` test lines / progress noise while preserving 100% of `FAILED`, `Traceback`, `AssertionError`, and file:line diagnostics.
- **Multi-Key Pool Rotation, Model Aliases & Fallback Chain:** Comma-separated keys in `OPENAI_API_KEY` / `GEMINI_API_KEY` / `OPENROUTER_API_KEY` rotate round-robin with automatic `429` `Retry-After` cooldown; `NEUROGATE_MODEL_ALIASES` maps short names (`fast=gemini-2.5-flash-lite`); `NEUROGATE_FALLBACK_CHAIN` hops to backup providers on upstream outages.
- **Hard Daily Budget Cutoff & Per-Client RPM/TPM Limiter:** `NEUROGATE_HARD_BUDGET_ENFORCE=true` enforces a hard HTTP `429` stop at `NEUROGATE_DAILY_BUDGET_USD`, while `NEUROGATE_CLIENT_RPM_LIMIT` / `NEUROGATE_CLIENT_TPM_LIMIT` isolate runaway coding-agent loops per client.
- **Bidirectional Output Guardrail:** Sub-millisecond response sanitizer redacting unsolicited leaked secrets (`sk-...`, `AIza...`, `AKIA...`, `ghp_...`, PEM private keys) and flagging destructive SQL/shell commands (`DROP TABLE`, `rm -rf /`) while preserving legitimately rehydrated user PII.
- **Real SSE `TTFT` Telemetry + Prometheus `GET /metrics`:** Records exact Time-To-First-Token (`ttft_ms`) on streaming responses, stores it in SQLite WAL (with automatic forward schema migration), surfaces it in the Request Ledger/CSV export, and exports Prometheus scrape metrics at `GET /metrics`.

NeuroGate persists request telemetry, daily cost rollups, runtime knobs, and non-secret custom model metadata via a pluggable `StateStore` interface (`src/control_plane/storage.py`), defaulting to a **bounded local SQLite WAL database (`data/neurogate.db`)** with **30-day / 50,000-row auto-retention + permanent `daily_usage_summary` rollup** (`NEUROGATE_DB_PATH=:memory:` disables disk persistence).

For cloud or public deployments, NeuroGate supports two zero-bloat security modes via `.env`:
- **`NEUROGATE_API_KEY=<secret>`**: Protects `/v1/*`, `/api/*`, and `WS /ws/telemetry` with constant-time Bearer / `x-api-key` verification (`hmac.compare_digest`) and automatically unlocks the Dashboard via a native `<dialog>` Access Key prompt.
- **`NEUROGATE_DEMO_READONLY=true`**: Safe mode for public live demos (enabled by default in `render.yaml`) — keeps Signal Deck, Playground, and Benchmarks open with zero login friction while blocking `/api/config` and `/api/models` mutations (`403`).

---

## Optional GPU & Heavy Fine-Tuning

NeuroGate runs 100% on CPU by default (`DEPLOYMENT_PROFILE=cpu_only`). When you have a local NVIDIA GPU (e.g., RTX 4050 6GB) or Google Colab Pro (L4/A100), you can unlock two optional upgrades:

### 1. Colab Pro A100 Multilingual Encoder Fine-Tuning (`notebooks/train_colab_a100_encoders.ipynb`)

Open [`notebooks/train_colab_a100_encoders.ipynb`](notebooks/train_colab_a100_encoders.ipynb) in Google Colab (A100/L4) to:
- Fine-tune `microsoft/mdeberta-v3-small` / `xlm-roberta-base` on `lmsys/chatbot_arena_conversations` (Router) and `deepset/prompt-injections` + `JailbreakBench` + EN/VI indirect injections (Dual-Surface Guardrail) with cosine `>= 0.90` cross-split deduplication and Split-Conformal calibration.
- Export `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` to Dynamic INT8 ONNX for long prompts (`> 500` tokens).
- Drop the resulting ONNX INT8 files into `artifacts/onnx_int8/` and calibration JSONs into `artifacts/calibration/` — NeuroGate auto-loads them on CPU with `0 MB VRAM`.

### 2. Local Speculative Decoding Benchmark (`spikes/spike_b_speculative.py`)

Uses same-family draft/target pairs (shared tokenizer, e.g., `Qwen3-0.6B` draft -> `Qwen3-4B` on RTX 4050 6GB or `Qwen3-8B` on Colab L4/A100) via `llama.cpp` server (`--model-draft`, `--cache-reuse`, grammar-constrained JSON):

```bash
# Dry-run verification (no GPU or llama-server required; validates 10 real QueryLens + SecureDoc-AI prompts):
python spikes/spike_b_speculative.py --dry-run

# Live GPU benchmark against two llama-server instances:
#   Terminal 1 (Baseline target-only, port 8081):
#     llama-server -m Qwen3-4B-Q4_K_M.gguf --port 8081 --n-gpu-layers 99 --ctx-size 8192 --cache-reuse 256 --metrics
#   Terminal 2 (Speculative draft+target, port 8082):
#     llama-server -m Qwen3-4B-Q4_K_M.gguf -md Qwen3-0.6B-Q8_0.gguf --port 8082 --n-gpu-layers 99 --n-gpu-layers-draft 99 --ctx-size 8192 --cache-reuse 256 --metrics
#   Terminal 3 (Measure TTFT, tok/s, Speedup, Token Acceptance Rate & temp=0 determinism):
python spikes/spike_b_speculative.py \
  --baseline-url http://127.0.0.1:8081/v1 \
  --speculative-url http://127.0.0.1:8082/v1
```

Results are written to `artifacts/reports/spike_b_report.json` and automatically displayed in the Dashboard's **Benchmarks** tab.

### 3. HTTP Load Testing (`scripts/locustfile.py`)

```bash
pip install -e ".[loadtest]"
locust -f scripts/locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -r 4 -t 60s
```

---

## Repository Structure

```text
NeuroGate/
├── .env.example                                  # Safe runtime configuration template
├── .github/workflows/ci.yml                      # CI: check_env, compileall, pytest, Spike B dry-run, MCP self-test
├── pyproject.toml                                # PEP 621 metadata & optional extras (ml-train, mcp, loadtest, dev)
├── render.yaml                                   # 1-click Render Blueprint for CPU-only live demo deployment
├── requirements.txt                              # Lightweight CPU-first core runtime & test dependencies
├── artifacts/
│   ├── calibration/                              # Calibrated Split-Conformal JSONs & sklearn/OOD models
│   ├── onnx_int8/                                # Quantized ONNX INT8 models (guardrail_int8.onnx, router_int8.onnx)
│   └── reports/                                  # Verified benchmark JSON reports (Spike A & ML Control Plane)
├── docker/
│   ├── Dockerfile.gateway                        # Multi-layer Python 3.11-slim non-root container + /health check
│   └── docker-compose.yml                        # CPU default profile (8000) + optional GPU specserve-local (8081)
├── notebooks/
│   └── train_colab_a100_encoders.ipynb           # Optional Colab Pro A100 fine-tuning & ONNX INT8 export notebook
├── scripts/
│   ├── check_env.py                              # Environment readiness & artifact verifier (--json supported)
│   ├── locustfile.py                             # Mixed QueryLens / SecureDoc-AI / Semantic Cache load test
│   └── train_ml_control_plane.py                 # Reproducible CPU ML training, calibration & ONNX INT8 benchmark
├── spikes/
│   ├── spike_a_token_trimmer.py                  # Spike A held-out token compression benchmark (QueryLens & SecureDoc-AI)
│   └── spike_b_speculative.py                    # Spike B llama.cpp speculative decoding benchmark
├── src/
│   ├── config.py                                 # Pydantic v2 Settings, tier pricing & cost estimator
│   ├── mcp_server.py                             # Standalone FastMCP / JSON-RPC 2.0 stdio MCP server (5 tools)
│   ├── calibration/
│   │   └── conformal_triage.py                   # Split-Conformal 3-Way Triage (finite-sample risk control)
│   ├── control_plane/
│   │   ├── schemas.py                            # Canonical OpenAI & Control Plane Pydantic v2 schemas
│   │   ├── guardrail.py                          # Station 1: Dual-Surface Guardrail, OOD, PII Vault & OutputGuardrail
│   │   ├── cache_aligner.py                      # Station 2a: Deterministic KV Prefix Cache Aligner
│   │   ├── semantic_cache.py                     # Station 2b: L1 Exact + L2 Cosine Semantic Cache (PII-isolated)
│   │   ├── token_auditor.py                      # Station 2c: Token counter, waste auditor & savings calculator
│   │   ├── context_optimizer.py                  # Station 3: SmartCrusher, CLILogCrusher, Tool Pruner, Ponytail 7-Rung
│   │   ├── router.py                             # Station 4a: Cost-Aware ML Router, Model Aliases & Conformal Triage
│   │   ├── bandit.py                             # Station 4b: Thompson Sampling Bandit + Circuit Breaker
│   │   ├── rate_limiter.py                       # Sliding-window per-client RPM/TPM limiter & budget guard
│   │   ├── storage.py                            # Pluggable StateStore & bounded SQLite WAL + daily rollup
│   │   └── pipeline.py                           # Unified Control Plane pipeline & persistent TelemetryStore
│   ├── gateway/
│   │   ├── main.py                               # FastAPI entrypoint (/v1/chat/completions, /v1/messages, /api/*, /ws)
│   │   ├── anthropic_adapter.py                  # Anthropic Messages <-> OpenAI sync & SSE stream translator
│   │   └── static/                               # 4-tab Control Plane Dashboard & Live Playground (HTML/CSS/JS)
│   └── serving/
│       ├── providers.py                          # Pooled async dispatcher, MockProvider, TTFT hedging, JSON auto-repair
│       ├── specserve.py                          # Station 5: llama.cpp / vLLM SpecServe client & timings parser
│       └── shadow_eval.py                        # Station 6: Non-blocking Async Shadow Traffic Evaluator
└── tests/
    ├── test_conformal.py                         # Split-Conformal risk-control & boundary tests
    ├── test_control_plane_trimmer.py             # Stations 2 & 3 optimization, cache & protected-token tests
    ├── test_ml_control_plane.py                  # Stations 1 & 4 guardrail, PII, router, bandit & latency SLA tests
    ├── test_gateway_api.py                       # OpenAI/Anthropic sync+SSE, headers, 403 blocks & Dashboard API tests
    └── test_mcp_and_serving.py                   # MCP server, JSON repair, TTFT hedging, SpecServe & Shadow Eval tests
```

---

## License

MIT License.
