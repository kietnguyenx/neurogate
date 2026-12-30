"""FastAPI Entrypoint for NeuroGate — ML-Routed, Token-Optimized & Speculative AI Gateway."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src import __version__

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="NeuroGate AI Gateway",
    description=(
        "Self-hosted OpenAI/Anthropic-compatible AI Gateway & MCP Context Optimizer combining "
        "ML cost routing, prompt/output token compression, dual-surface guardrails, "
        "split-conformal triage, and speculative local inference."
    ),
    version=__version__,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="NeuroGate Control Plane UI not found.")
    return FileResponse(str(index_path))


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready",
        "service": "neurogate-gateway",
        "version": __version__,
        "stations": {
            "guardrail": "pending_phase_2",
            "cache_aligner": "pending_phase_1",
            "context_optimizer": "pending_phase_1",
            "ml_router_conformal": "calibrated_core_ready",
            "specserve_local": "pending_phase_3",
            "shadow_eval": "pending_phase_3",
        },
    }
