"""Locust Load Test Suite for NeuroGate AI Gateway.

Simulates realistic mixed production traffic from:
  - QueryLens (Text-to-SQL requests with dynamic timestamps & Gold schema context)
  - SecureDoc-AI (Vietnamese Legal RAG requests with retrieved JSON chunks)
  - Semantic Cache repeat queries (testing <10ms L1/L2 cache hit path)
  - Health & Control Plane telemetry polling

Usage:
  locust -f scripts/locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -r 4 -t 60s
"""

from __future__ import annotations

import json
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from locust import HttpUser, between, task


QUERYLENS_EVAL = Path(r"D:\Download\Workspace\Project\QueryLens\data\eval\golden_queries.json")
SECUREDOC_EVAL = Path(r"D:\Download\Workspace\Project\SecureDoc-AI\data\eval\legal_qa_eval_v1.json")

_FALLBACK_SQL_QUERIES = [
    "Tính tổng doanh thu thuần của toàn bộ đơn hàng đã giao từ gold_daily_sales",
    "Top 5 danh mục sản phẩm có doanh thu thuần cao nhất từ gold_category_performance",
    "Tỷ lệ giao hàng trễ trung bình trên toàn bộ đơn đã giao là bao nhiêu phần trăm?",
    "Thống kê doanh thu thuần theo từng tháng trong năm 2018 từ gold_daily_sales",
]

_FALLBACK_LEGAL_QUERIES = [
    "Hợp đồng ký kết giữa hai bên bị ép buộc hoặc có nội dung trái pháp luật có hiệu lực không?",
    "Đến hạn trả tiền theo hợp đồng dân sự mà bên nợ chậm trả thì có phải chịu lãi không?",
    "Phó phòng ký phụ lục hợp đồng vượt thẩm quyền ủy quyền thì công ty có chịu ràng buộc không?",
]

_TOOL_CATALOG = [
    {
        "type": "function",
        "function": {
            "name": "run_duckdb_sql",
            "description": "Execute read-only DuckDB analytical SQL over gold_daily_sales and gold_category_performance.",
            "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_vietnam_laws",
            "description": "Hybrid BM25 + dense vector search over MOJ-verified Vietnamese legal articles.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather_forecast",
            "description": "Fetch 7-day weather forecast for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_slack_alert",
            "description": "Send notification message to a Slack channel.",
            "parameters": {"type": "object", "properties": {"channel": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_jira_ticket",
            "description": "Create an engineering ticket in Jira.",
            "parameters": {"type": "object", "properties": {"title": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "translate_document",
            "description": "Translate text between English and Vietnamese.",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
        },
    },
]


def _load_prompts() -> tuple[list[str], list[str]]:
    sql_prompts = list(_FALLBACK_SQL_QUERIES)
    legal_prompts = list(_FALLBACK_LEGAL_QUERIES)
    if QUERYLENS_EVAL.exists():
        try:
            data = json.loads(QUERYLENS_EVAL.read_text(encoding="utf-8"))
            loaded = [str(item["query"]) for item in data if isinstance(item, dict) and item.get("query")]
            if loaded:
                sql_prompts = loaded
        except Exception:
            pass
    if SECUREDOC_EVAL.exists():
        try:
            raw = json.loads(SECUREDOC_EVAL.read_text(encoding="utf-8"))
            qs = raw.get("questions", []) if isinstance(raw, dict) else raw
            loaded = [str(item["question"]) for item in qs if isinstance(item, dict) and item.get("question")]
            if loaded:
                legal_prompts = loaded
        except Exception:
            pass
    return sql_prompts, legal_prompts


SQL_PROMPTS, LEGAL_PROMPTS = _load_prompts()


def _sample_rag_rows() -> str:
    rows = [
        {"article": "Điều 117", "law": "Bộ luật Dân sự 2015", "score": 0.94, "note": None},
        {"article": "Điều 124", "law": "Bộ luật Dân sự 2015", "score": 0.89, "note": None},
        {"article": "Điều 129", "law": "Bộ luật Dân sự 2015", "score": 0.85, "note": None},
        {"article": "Điều 357", "law": "Bộ luật Dân sự 2015", "score": 0.82, "note": None},
    ]
    return json.dumps(rows, ensure_ascii=False)


class NeuroGateLoadUser(HttpUser):
    """Mixed QueryLens + SecureDoc-AI workload exercising all 6 NeuroGate stations."""

    wait_time = between(0.2, 1.0)

    @task(4)
    def querylens_sql_completion(self) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        query = random.choice(SQL_PROMPTS)
        payload: dict[str, Any] = {
            "model": "neurogate-auto",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"timestamp: {now_iso}\n"
                        f"session_id: {uuid.uuid4()}\n"
                        "You are QueryLens Text-to-SQL engine over Olist DuckDB Gold tables "
                        "(gold_daily_sales, gold_category_performance, gold_seller_metrics)."
                    ),
                },
                {"role": "user", "content": query},
            ],
            "tools": _TOOL_CATALOG,
            "temperature": 0.0,
            "max_tokens": 256,
        }
        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            name="POST /v1/chat/completions [QueryLens SQL]",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:160]}")
            elif "X-NeuroGate-Route" not in resp.headers:
                resp.failure("Missing X-NeuroGate-Route telemetry header")

    @task(3)
    def securedoc_legal_rag_completion(self) -> None:
        query = random.choice(LEGAL_PROMPTS)
        payload: dict[str, Any] = {
            "model": "neurogate-auto",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are SecureDoc-AI Legal RAG Assistant. Cite exact Vietnamese law articles "
                        "and return JSON."
                    ),
                },
                {
                    "role": "tool",
                    "tool_call_id": "rag_chunk_01",
                    "content": _sample_rag_rows(),
                },
                {"role": "user", "content": query},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": 256,
        }
        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            name="POST /v1/chat/completions [SecureDoc RAG JSON]",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:160]}")

    @task(2)
    def semantic_cache_repeat_hit(self) -> None:
        payload = {
            "model": "neurogate-auto",
            "messages": [
                {"role": "system", "content": "You are QueryLens SQL assistant."},
                {"role": "user", "content": _FALLBACK_SQL_QUERIES[0]},
            ],
            "temperature": 0.0,
        }
        self.client.post(
            "/v1/chat/completions",
            json=payload,
            name="POST /v1/chat/completions [Cache Repeat]",
        )

    @task(1)
    def health_check(self) -> None:
        self.client.get("/health", name="GET /health")
