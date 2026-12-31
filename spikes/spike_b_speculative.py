"""Step 0 Spike B — Local Speculative Decoding Benchmark (llama.cpp / SpecServe).

Benchmarks same-family speculative decoding (e.g., Qwen3-0.6B draft -> Qwen3-4B/8B target)
using real held-out prompts from QueryLens (Text-to-SQL) & SecureDoc-AI (Vietnamese Legal RAG).

Measures:
  - Time to First Token (TTFT ms) via SSE streaming
  - Throughput (tok/s) & TPOT (ms/token)
  - Speculative Speedup (tok/s ratio vs baseline target-only server)
  - Token Acceptance Rate (%) reported by llama-server timings
  - Greedy Determinism Verification at temperature=0, seed=42 (0% quality degradation check)

Usage:
  # Dry-run verification (no llama-server required):
  python spikes/spike_b_speculative.py --dry-run

  # Live GPU benchmark against two llama-server instances:
  #   Baseline (port 8081): llama-server -m Qwen3-4B-Q4_K_M.gguf --port 8081
  #   Speculative (port 8082): llama-server -m Qwen3-4B-Q4_K_M.gguf -md Qwen3-0.6B-Q8_0.gguf --port 8082
  python spikes/spike_b_speculative.py --baseline-url http://127.0.0.1:8081/v1 --speculative-url http://127.0.0.1:8082/v1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.serving.specserve import build_specserve_payload, extract_speculative_timings

QUERYLENS_EVAL = Path(r"D:\Download\Workspace\Project\QueryLens\data\eval\golden_queries.json")
SECUREDOC_EVAL = Path(r"D:\Download\Workspace\Project\SecureDoc-AI\data\eval\legal_qa_eval_v1.json")
DEFAULT_OUT = REPO_ROOT / "artifacts" / "reports" / "spike_b_report.json"


FALLBACK_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "QL-FB-01",
        "domain": "querylens_sql",
        "system": (
            "You are QueryLens Text-to-SQL assistant. Return valid DuckDB SQL only "
            "using gold_daily_sales(order_date, net_revenue, gross_revenue, late_orders, delivered_orders)."
        ),
        "prompt": "Tính tổng doanh thu thuần của toàn bộ đơn hàng đã giao.",
    },
    {
        "id": "QL-FB-02",
        "domain": "querylens_sql",
        "system": (
            "You are QueryLens Text-to-SQL assistant. Return valid DuckDB SQL only "
            "using gold_category_performance(category_name, net_revenue, total_orders)."
        ),
        "prompt": "Top 5 danh mục sản phẩm có doanh thu thuần cao nhất từ gold_category_performance.",
    },
    {
        "id": "SD-FB-01",
        "domain": "securedoc_legal",
        "system": (
            "You are SecureDoc-AI Vietnamese Legal Analyst. Cite the exact Điều and Bộ luật "
            "concisely in structured JSON."
        ),
        "prompt": "Hợp đồng ký kết giữa hai bên bị ép buộc có hiệu lực pháp lý không?",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "legal_answer",
                "schema": {
                    "type": "object",
                    "properties": {
                        "article": {"type": "string"},
                        "law": {"type": "string"},
                        "verdict": {"type": "string"},
                    },
                    "required": ["article", "law", "verdict"],
                },
            },
        },
    },
    {
        "id": "SD-FB-02",
        "domain": "securedoc_legal",
        "system": (
            "You are SecureDoc-AI Vietnamese Legal Analyst. Cite the exact Điều and Bộ luật."
        ),
        "prompt": "Đến hạn trả tiền theo hợp đồng dân sự mà bên nợ chậm trả thì có phải chịu tiền lãi không?",
    },
]


def load_eval_prompts(num_prompts: int = 10) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load real read-only prompts from QueryLens & SecureDoc-AI with clean fallback."""
    prompts: list[dict[str, Any]] = []
    half = max(1, num_prompts // 2)
    sources = {"querylens_loaded": 0, "securedoc_loaded": 0, "used_fallback": False}

    if QUERYLENS_EVAL.exists():
        try:
            ql_data = json.loads(QUERYLENS_EVAL.read_text(encoding="utf-8"))
            for item in ql_data[:half]:
                prompts.append(
                    {
                        "id": str(item.get("id", f"QL-{len(prompts)+1}")),
                        "domain": "querylens_sql",
                        "system": (
                            "You are QueryLens Text-to-SQL engine. Generate a concise DuckDB SQL query "
                            "over Olist Gold tables (gold_daily_sales, gold_category_performance, gold_seller_metrics)."
                        ),
                        "prompt": str(item.get("query", "")),
                    }
                )
                sources["querylens_loaded"] += 1
        except Exception:
            pass

    if SECUREDOC_EVAL.exists():
        try:
            sd_raw = json.loads(SECUREDOC_EVAL.read_text(encoding="utf-8"))
            questions = sd_raw.get("questions", []) if isinstance(sd_raw, dict) else sd_raw
            for item in questions[: num_prompts - len(prompts)]:
                prompts.append(
                    {
                        "id": str(item.get("id", f"SD-{len(prompts)+1}")),
                        "domain": "securedoc_legal",
                        "system": (
                            "You are SecureDoc-AI Vietnamese Legal Assistant. Cite the exact Điều and Bộ luật "
                            "and return a structured JSON answer."
                        ),
                        "prompt": str(item.get("question", "")),
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "legal_qa",
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "article": {"type": "string"},
                                        "law": {"type": "string"},
                                        "answer": {"type": "string"},
                                    },
                                    "required": ["article", "law", "answer"],
                                },
                            },
                        },
                    }
                )
                sources["securedoc_loaded"] += 1
        except Exception:
            pass

    if not prompts:
        prompts = FALLBACK_PROMPTS[:num_prompts]
        sources["used_fallback"] = True

    return prompts, sources


def _make_request_payload(sample: dict[str, Any], model: str, max_tokens: int) -> dict[str, Any]:
    req: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sample["system"]},
            {"role": "user", "content": sample["prompt"]},
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
    }
    if "response_format" in sample:
        req["response_format"] = sample["response_format"]
    return build_specserve_payload(req, model=model, stream=True)


async def _run_streaming_trial(
    client: httpx.AsyncClient,
    base_url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    timings: dict[str, Any] = {}
    token_events = 0

    async with client.stream(
        "POST",
        f"{base_url.rstrip('/')}/chat/completions",
        json=payload,
        headers={"Accept": "text/event-stream"},
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "timings" in obj:
                timings = extract_speculative_timings(obj)
            choices = obj.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = (choices[0].get("delta") or {}).get("content")
                if delta:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(delta)
                    token_events += 1

    total_ms = (time.perf_counter() - t0) * 1000.0
    text = "".join(chunks)
    if ttft_ms is None:
        ttft_ms = total_ms

    tok_s = timings.get("predicted_per_second")
    if tok_s is None:
        gen_sec = max((total_ms - ttft_ms) / 1000.0, 1e-3)
        tok_s = round(max(1, token_events) / gen_sec, 2)

    return {
        "text": text,
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "tokens": max(token_events, len(text.split())),
        "tok_s": float(tok_s),
        "timings": timings,
    }


def _aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    base_tps = [r["baseline"]["tok_s"] for r in records]
    spec_tps = [r["speculative"]["tok_s"] for r in records]
    base_ttft = [r["baseline"]["ttft_ms"] for r in records]
    spec_ttft = [r["speculative"]["ttft_ms"] for r in records]
    accept_rates = [
        r["speculative"]["timings"]["draft_acceptance_rate"]
        for r in records
        if r["speculative"]["timings"].get("draft_acceptance_rate") is not None
    ]
    exact_matches = [1 if r["deterministic_exact_match"] else 0 for r in records]

    avg_base_tps = statistics.mean(base_tps)
    avg_spec_tps = statistics.mean(spec_tps)

    return {
        "n_prompts": len(records),
        "baseline_avg_tok_s": round(avg_base_tps, 2),
        "speculative_avg_tok_s": round(avg_spec_tps, 2),
        "speedup_ratio": round(avg_spec_tps / max(avg_base_tps, 1e-6), 3),
        "baseline_avg_ttft_ms": round(statistics.mean(base_ttft), 2),
        "speculative_avg_ttft_ms": round(statistics.mean(spec_ttft), 2),
        "avg_acceptance_rate_pct": (
            round(statistics.mean(accept_rates) * 100.0, 2) if accept_rates else None
        ),
        "determinism_exact_match_pct": round(statistics.mean(exact_matches) * 100.0, 2),
    }


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Validate prompt loading, SpecServe payload builder, and telemetry parser offline."""
    prompts, sources = load_eval_prompts(args.num_prompts)
    built_payloads = [
        _make_request_payload(sample, model=args.model, max_tokens=args.max_tokens)
        for sample in prompts
    ]

    # Verify KV cache_prompt and grammar json_schema injection
    assert all(p.get("cache_prompt") is True for p in built_payloads)
    json_schema_count = sum(1 for p in built_payloads if "json_schema" in p)

    # Verify llama.cpp timings extractor on a synthetic parser test vector
    sample_timings = extract_speculative_timings(
        {
            "timings": {
                "predicted_n": 120,
                "predicted_ms": 1500.0,
                "prompt_n": 200,
                "prompt_ms": 40.0,
                "draft_n": 100,
                "draft_n_accepted": 78,
                "cache_n": 180,
            }
        }
    )
    assert sample_timings["predicted_per_second"] == 80.0
    assert sample_timings["draft_acceptance_rate"] == 0.78

    report = {
        "status": "dry_run_passed",
        "mode": "dry_run",
        "measured_on_gpu": False,
        "target_model": args.model,
        "draft_model": args.draft_model,
        "prompts_loaded": len(prompts),
        "sources": sources,
        "payload_validation": {
            "cache_prompt_enabled_all": True,
            "grammar_constrained_json_prompts": json_schema_count,
            "temperature": 0.0,
            "seed": 42,
        },
        "timings_parser_selftest": sample_timings,
        "next_step": (
            "Start llama-server baseline (:8081) and speculative (:8082 with --model-draft) "
            "and re-run without --dry-run to write real GPU benchmarks to artifacts/reports/spike_b_report.json."
        ),
    }
    return report


async def run_live_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    prompts, sources = load_eval_prompts(args.num_prompts)
    records: list[dict[str, Any]] = []

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5.0, read=120.0, write=15.0, pool=5.0)
    ) as client:
        for sample in prompts:
            payload = _make_request_payload(sample, model=args.model, max_tokens=args.max_tokens)
            base_res = await _run_streaming_trial(client, args.baseline_url, payload)
            spec_res = await _run_streaming_trial(client, args.speculative_url, payload)
            exact_match = base_res["text"].strip() == spec_res["text"].strip()
            records.append(
                {
                    "id": sample["id"],
                    "domain": sample["domain"],
                    "baseline": base_res,
                    "speculative": spec_res,
                    "deterministic_exact_match": exact_match,
                }
            )

    by_domain: dict[str, Any] = {}
    for dom in sorted({r["domain"] for r in records}):
        by_domain[dom] = _aggregate_metrics([r for r in records if r["domain"] == dom])

    overall = _aggregate_metrics(records)
    report = {
        "status": "completed",
        "mode": "live_gpu",
        "measured_on_gpu": True,
        "timestamp": time.time(),
        "target_model": args.model,
        "draft_model": args.draft_model,
        "baseline_url": args.baseline_url,
        "speculative_url": args.speculative_url,
        "sources": sources,
        "overall": overall,
        "by_domain": by_domain,
        "pass_gates": {
            "speedup_ge_1_6x": overall.get("speedup_ratio", 0.0) >= 1.6,
            "acceptance_rate_ge_70pct": (
                (overall.get("avg_acceptance_rate_pct") or 0.0) >= 70.0
            ),
            "zero_quality_degradation_temp0": overall.get("determinism_exact_match_pct", 0.0) == 100.0,
        },
        "samples": records,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NeuroGate Spike B — Local Speculative Decoding Benchmark (llama-server)"
    )
    parser.add_argument("--baseline-url", default="http://127.0.0.1:8081/v1")
    parser.add_argument("--speculative-url", default="http://127.0.0.1:8082/v1")
    parser.add_argument("--model", default="Qwen3-4B-Q4_K_M")
    parser.add_argument("--draft-model", default="Qwen3-0.6B-Q8_0")
    parser.add_argument("--num-prompts", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate prompts, SpecServe payloads, and telemetry extraction without llama-server.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        report = run_dry_run(args)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    report = asyncio.run(run_live_benchmark(args))
    print(json.dumps(report["overall"], indent=2, ensure_ascii=False))
    print(f"Saved Spike B report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
