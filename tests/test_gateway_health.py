"""Smoke tests for NeuroGate FastAPI Gateway & Control Plane Dashboard."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.gateway.main import app


def test_gateway_health_and_dashboard() -> None:
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ready"
    assert body["service"] == "neurogate-gateway"
    assert "stations" in body

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "NeuroGate" in r_ui.text
